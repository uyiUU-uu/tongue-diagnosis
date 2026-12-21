"""Replay the captured old source and current source against the same synthetic 503."""
import json
import mimetypes
from pathlib import Path
from urllib.parse import urlparse

from playwright.sync_api import expect, sync_playwright
from test_report_archive_browser import ORIGIN, ROOT, SyntheticApp

OUT = ROOT / 'outputs/stages12_20261030/browser'
BEFORE = ROOT / 'outputs/stages12_20261030/snapshot/source_before'


class HistoryFailureApp(SyntheticApp):
    def __init__(self, version):
        super().__init__()
        self.version, self.failed = version, False

    def http(self, route):
        path = urlparse(route.request.url).path
        if self.failed and path == '/api/v1/history':
            return route.fulfill(status=503, json={'code': 503, 'message': 'Synthetic unavailable history', 'data': None})
        name = {'/': 'web/desktop.html', '/mobile': 'web/app.html', '/history': 'web/history.html'}.get(path, 'web/' + path.lstrip('/'))
        old = BEFORE / name
        if self.version == 'before' and old.is_file():
            return route.fulfill(body=old.read_bytes(), content_type=mimetypes.guess_type(old.name)[0] or 'application/octet-stream')
        return super().http(route)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    results = []
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        for variant, path, width in [('desktop', '/', 1366), ('mobile', '/mobile', 390), ('standalone', '/history', 390)]:
            for version in ('before', 'after'):
                fixture = HistoryFailureApp(version)
                context = browser.new_context(viewport={'width': width, 'height': 844})
                context.add_init_script("localStorage.setItem('tongue_token','e30.eyJyb2xlIjoidXNlciJ9.fixture');sessionStorage.setItem('currentMemberId','1');sessionStorage.setItem('splashShown','1');")
                context.route('**/*', fixture.http)
                page = context.new_page()
                errors = []
                page.on('pageerror', lambda error: errors.append(str(error)))
                page.goto(ORIGIN + path, wait_until='networkidle')
                expect(page.locator('#memberSelect')).to_have_value('1')
                if variant != 'standalone':
                    page.evaluate("switchTab('history')")
                expect(page.locator('#historyList .history-item')).to_have_count(3)
                fixture.failed = True
                page.evaluate('loadHistory()')
                if version == 'before':
                    expect(page.locator('#historyList')).to_contain_text('暂无')
                    expect(page.locator('#historyList .history-item')).to_have_count(0)
                else:
                    expect(page.locator('#historyListStatus')).to_contain_text('加载失败')
                    expect(page.locator('#historyList .history-item')).to_have_count(3)
                page.screenshot(path=str(OUT / (variant + '_history_failure_' + version + '.png')), full_page=True, animations='disabled')
                if version == 'after':
                    fixture.failed = False
                    page.locator('#historyListStatus button').click()
                    expect(page.locator('#historyListStatus')).not_to_contain_text('失败')
                    expect(page.locator('#historyList .history-item')).to_have_count(3)
                assert not errors, errors
                results.append({'page': variant, 'version': version, 'http_status': 503,
                                'behavior': 'wrong empty state reproduced from saved source' if version == 'before' else 'previous records preserved, failure shown, retry recovered'})
                context.close()
        browser.close()
    (OUT / 'history_failure_summary.json').write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(results))


if __name__ == '__main__':
    main()
