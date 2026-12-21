"""Real API/browser acceptance in a disposable data root, using default real weights."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import secrets
import socket
import subprocess
import sys
import time

import httpx
from playwright.sync_api import expect, sync_playwright

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/stages12_20261030/live'


def digest(path):
    if not path.is_file():
        return None
    result = hashlib.sha256()
    with path.open('rb') as source:
        for block in iter(lambda: source.read(1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def protected_state():
    files = [ROOT / 'local_data/tongue_health.db', ROOT / 'local_data/research_datasets.sqlite',
             ROOT / 'weights/segmentation/best_unet.pth', ROOT / 'weights/multitask/best_multitask.pth',
             ROOT / 'weights/detection/best_detect.pt']
    return {str(path.relative_to(ROOT)): digest(path) for path in files}


def available_port():
    with socket.socket() as listener:
        listener.bind(('127.0.0.1', 0))
        return listener.getsockname()[1]


def checked(response):
    response.raise_for_status()
    payload = response.json()
    assert payload.get('code') == 0, (response.status_code, payload.get('message'))
    return payload['data']


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--image', type=Path, required=True)
    args = parser.parse_args()
    image = args.image.resolve()
    assert image.is_file()
    OUT.mkdir(parents=True, exist_ok=True)
    # A fresh run never reuses previous accounts or uploaded data.
    runtime = OUT / ('runtime_' + time.strftime('%Y%m%d_%H%M%S'))
    runtime.mkdir()
    before = protected_state()
    (OUT / 'protected_before.json').write_text(json.dumps(before, indent=2), encoding='utf-8')
    port = available_port()
    base = 'http://127.0.0.1:' + str(port)
    env = dict(os.environ)
    env.update({
        'TONGUE_DATA_ROOT': str(runtime / 'data'), 'TONGUE_DB_PATH': str(runtime / 'data/tongue_health.db'),
        'TONGUE_DB_ENGINE': 'sqlite', 'TONGUE_DB_URL': '', 'TONGUE_STORAGE_BACKEND': 'local',
        'TONGUE_WEIGHTS_DIR': str(ROOT / 'weights'), 'TONGUE_REQUIRE_USER_CONSENT': 'true',
        'TONGUE_AUTH_ENABLED': 'true', 'TONGUE_ENABLE_RESULT_PERSISTENCE': 'true',
        'TONGUE_SECRET_KEY': secrets.token_urlsafe(40), 'TONGUE_BOOTSTRAP_USERNAME': 'stage12_bootstrap',
        'TONGUE_BOOTSTRAP_PASSWORD': 'V8' + secrets.token_hex(18), 'TONGUE_REGISTRATION_INVITE_HASH': '',
        'TONGUE_LLM_PROVIDER': 'ollama', 'TONGUE_LLM_BASE_URL': 'http://127.0.0.1:1',
        'TONGUE_MAAS_API_KEY': '', 'TONGUE_MAAS_BASE_URL': '', 'TONGUE_MAAS_MODEL': '',
        'TONGUE_REDIS_ENABLED': 'false', 'TONGUE_REDIS_URL': '', 'TONGUE_RATE_LIMIT_ENABLED': 'false',
        'TONGUE_FORCE_TLS': 'false', 'TONGUE_PORT': str(port), 'PYTHONIOENCODING': 'utf-8',
        'YOLO_CONFIG_DIR': str(runtime / 'yolo'), 'HF_HUB_OFFLINE': '1',
    })
    results = {'status': 'running', 'base_url': base, 'isolated_data_root': str(runtime / 'data'),
               'real_default_weights': True, 'external_llm': False, 'physical_phone': 'not_tested',
               'pages': [], 'protected_business_data_and_weights_unchanged': None}
    process = None
    try:
        with (runtime / 'server.log').open('w', encoding='utf-8') as server_log:
            process = subprocess.Popen([sys.executable, '-m', 'uvicorn', 'api.main:app', '--host', '127.0.0.1',
                                        '--port', str(port), '--no-access-log', '--log-level', 'warning'], cwd=ROOT, env=env,
                                       stdout=server_log, stderr=subprocess.STDOUT,
                                       creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
            with httpx.Client(base_url=base, timeout=150) as client:
                ready = False
                for _ in range(180):
                    if process.poll() is not None:
                        raise RuntimeError('Isolated API exited; inspect local server.log')
                    try:
                        response = client.get('/api/v1/ready', timeout=2)
                        if response.status_code == 200:
                            ready = True
                            break
                    except httpx.HTTPError:
                        pass
                    time.sleep(.5)
                assert ready, 'Real models/API did not become ready'
                health = checked(client.get('/api/v1/health'))
                results['health'] = {'ready': health.get('ready'), 'checks': health.get('checks')}
                with sync_playwright() as playwright:
                    browser = playwright.chromium.launch(headless=True)
                    prior_record = None
                    for variant, path, viewport in (
                            ('desktop', '/', {'width': 1366, 'height': 900}),
                            ('mobile', '/mobile', {'width': 390, 'height': 844})):
                        username = 'stage12_' + variant
                        password = 'S8' + secrets.token_hex(16)
                        checked(client.post('/api/v1/auth/register', json={
                            'username': username, 'password': password, 'confirm_password': password}))
                        actor = checked(client.post('/api/v1/auth/login', json={'username': username, 'password': password}))
                        token = actor['token']
                        headers = {'Authorization': 'Bearer ' + token}
                        members = checked(client.get('/api/v1/members', headers=headers))
                        member_id = members[0]['id']
                        second = checked(client.post('/api/v1/members', headers=headers, json={'name': '验收成员乙'}))['id']
                        if prior_record:
                            assert client.get('/api/v1/history/' + str(prior_record), headers=headers).status_code == 404
                        context = browser.new_context(viewport=viewport)
                        # Credentials only enter this local runtime browser; never the report.
                        context.add_init_script('localStorage.setItem("tongue_token",' + json.dumps(token) + ');'
                                                'sessionStorage.setItem("currentMemberId",' + json.dumps(str(member_id)) + ');'
                                                'sessionStorage.setItem("splashShown","1");')
                        page = context.new_page()
                        page.set_default_timeout(15000)
                        errors, analyze_requests, analyze_statuses, consent_requests = [], [], [], []
                        page.on('pageerror', lambda error: errors.append(str(error)))
                        def record_request(request):
                            if '/api/v1/tongue/analyze' in request.url:
                                analyze_requests.append(request.method)
                            if request.url.endswith('/api/v1/auth/consent') and request.method == 'POST':
                                consent_requests.append(True)
                        page.on('request', record_request)
                        page.on('response', lambda response: analyze_statuses.append(response.status)
                                if '/api/v1/tongue/analyze' in response.url else None)
                        page.goto(base + path, wait_until='networkidle')
                        expect(page.locator('#memberSelect')).to_have_value(str(member_id))
                        expect(page.locator('#consentOverlay')).to_be_visible()
                        page.evaluate('declineConsent();switchTab("diagnose")')
                        page.locator('#galleryInput').set_input_files(str(image))
                        page.locator('#btnAnalyze').click()
                        expect(page.locator('#consentOverlay')).to_be_visible()
                        page.evaluate('acceptConsent();acceptConsent()')
                        expect(page.locator('#resultState')).to_be_visible(timeout=150000)
                        expect(page.locator('#persistenceMessage')).to_contain_text('已保存')
                        assert len(consent_requests) == 1, 'Double consent acceptance must be deduplicated'
                        assert analyze_statuses.count(200) == 1, 'Consent must resume exactly one successful real analysis'
                        assert all(status in (200, 403) for status in analyze_statuses)
                        history = checked(client.get('/api/v1/history', params={'member_id': member_id}, headers=headers))
                        assert len(history) == 1 and history[0]['member_id'] == member_id
                        record_id = history[0]['id']
                        detail = checked(client.get('/api/v1/history/' + str(record_id), headers=headers))
                        assert detail['member_id'] == member_id
                        image_response = client.get(detail['image_url'], headers=headers)
                        assert image_response.status_code == 200 and image_response.headers['content-type'].startswith('image/')
                        assert client.get(detail['image_url']).status_code in (401, 403, 404)
                        page.screenshot(path=str(OUT / (variant + '_real_saved.png')), full_page=True, animations='disabled')

                        page.evaluate('switchTab("history")')
                        expect(page.locator('#historyList .history-item')).to_have_count(1)
                        def history_unavailable(route):
                            route.fulfill(status=503, json={'code': 503, 'message': '合成断网边界验收', 'data': None})
                        page.route('**/api/v1/history?*', history_unavailable)
                        page.evaluate('loadHistory()')
                        expect(page.locator('#historyListStatus')).to_contain_text('失败')
                        expect(page.locator('#historyList .history-item')).to_have_count(1)
                        page.unroute('**/api/v1/history?*', history_unavailable)
                        page.locator('#historyListStatus button').click()
                        expect(page.locator('#historyListStatus')).not_to_contain_text('失败')
                        expect(page.locator('#historyList .history-item')).to_have_count(1)
                        page.evaluate('showDetail(' + str(record_id) + ')')
                        page.locator('[data-history-consult="' + str(record_id) + '"]').click()
                        expect(page.locator('#chatReportBindingText')).to_contain_text(detail['created_at'])
                        page.wait_for_function('() => window.tongueReportChat.state.ready')
                        page.locator('#chatInput').fill('这份报告有什么使用限制？')
                        page.evaluate('sendMessage()')
                        page.wait_for_function('() => document.querySelector("#chatMessages .msg.bot") && currentBotMsg === null', timeout=60000)
                        assert '[错误]' not in page.locator('#chatMessages').inner_text()

                        checked(client.delete('/api/v1/members/' + str(member_id), headers=headers))
                        page.locator('#chatInput').fill('这份报告现在还能继续使用吗？')
                        page.evaluate('sendMessage()')
                        expect(page.locator('#chatReportBindingText')).to_contain_text('未绑定报告')
                        page.evaluate('loadAllMemberSelects()')
                        # Removing the active member requires a new explicit selection.
                        # Do not turn this acceptance test into implicit member reassignment.
                        page.evaluate('switchTab("diagnose")')
                        expect(page.locator('#memberSelect option[value="' + str(second) + '"]')).to_have_count(1)
                        page.locator('#memberSelect').select_option(str(second))
                        expect(page.locator('#memberSelect')).to_have_value(str(second))
                        page.evaluate('switchTab("history")')
                        expect(page.locator('#historyList')).to_contain_text('暂无')
                        page.locator('#archiveHistoryToggle').click()
                        expect(page.locator('#archiveHistorySelect')).to_have_value(str(member_id))
                        page.locator('#archiveHistoryList [data-history-id="' + str(record_id) + '"]').click()
                        expect(page.locator('#archiveHistoryDetail')).to_contain_text('已归档')
                        assert page.evaluate('currentMemberId') == second
                        page.screenshot(path=str(OUT / (variant + '_real_archive.png')), full_page=True, animations='disabled')
                        if variant == 'mobile':
                            viewport_meta = page.locator('meta[name="viewport"]').get_attribute('content')
                            assert 'user-scalable=no' not in viewport_meta and 'maximum-scale=1' not in viewport_meta
                            page.evaluate('switchTab("diagnose")')
                            page.evaluate('switchTab("history")')
                            page.go_back()
                            expect(page.locator('#page-diagnose')).to_have_class('page active')
                            assert page.evaluate('currentMemberId') == second
                        assert not errors, errors
                        results['pages'].append({'page': variant, 'history_id': record_id, 'analysis_http_requests': len(analyze_requests),
                                                  'analysis_http_statuses': analyze_statuses,
                                                  'consent_post_requests': len(consent_requests), 'rejected': bool(detail['rejected']),
                                                  'checks': ['real model analysis and persistence', 'consent resumes exactly once',
                                                             'protected original image', 'history failure retains and retry recovers',
                                                             'selected report real WebSocket', 'archiving invalidates report',
                                                             'archived history stays read only', 'no page script errors']})
                        prior_record = record_id
                        context.close()
                    browser.close()
                results['status'] = 'passed'
    except Exception as error:
        results.update(status='failed', error_type=type(error).__name__, error=str(error))
        raise
    finally:
        if process and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)
        results['server_stopped'] = process is None or process.poll() is not None
        after = protected_state()
        results['protected_business_data_and_weights_unchanged'] = before == after
        (OUT / 'protected_after.json').write_text(json.dumps(after, indent=2), encoding='utf-8')
        (OUT / 'summary.json').write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding='utf-8')
        print(json.dumps({key: value for key, value in results.items() if key not in ('base_url', 'isolated_data_root')}, ensure_ascii=True))


if __name__ == '__main__':
    main()
