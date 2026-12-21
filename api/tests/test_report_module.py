# -*- coding: utf-8 -*-
"""A4 报告模块回归：缺数据不留示例值、质控不伪装、拒诊不出判读、草稿可改可签。

对应 2026-12 报告模块审计的 P0（合规）/ P1（自适应）/ P2（可修改）三项。
"""
import itertools

import pytest
from fastapi.testclient import TestClient

from api.main import app
from api.services import auth, database
from api.services.health_report import generate_health_report, _infer_constitution
from api.services.report_composer import (
    MISSING, REPORT_FIELDS, compose_report,
)

# 模板里曾经出现过的示例数据，任何情况下都不允许出现在合成结果中
TEMPLATE_SAMPLE_VALUES = [
    '张某某', '42 岁', 'MR****2601', 'TJ-20261201-0001', 'EX****0086',
    '92.4%', '89.7%', '94.1%', '86.3%',
    '舌色淡红，苔薄白，未见明显裂纹，伴轻度齿痕。',
    '舌体颜色接近淡红色参考描述',
    '请由执业医师结合临床表现进行复核，不依据本报告自行用药。',
]

LABELS = list(itertools.product(
    ('red', 'white', 'crimson'),
    ('white', 'yellow', 'nocoated'),
    ('normal', 'crack'),
    ('normal', 'indentation'),
))


def _record(labels, history_id=1, rejected=False, **overrides):
    color, coated, crack, indent = labels
    report = generate_health_report(*labels, rejected=rejected)
    record = {
        'id': history_id,
        'member_id': 1,
        'created_at': '2026-12-02 09:05:44',
        'image_url': '/uploads/fixture.jpg',
        'segmented_url': '',
        'gradcam_url': '',
        'color_name': report['color_analysis']['title'],
        'color_raw': color,
        'color_conf': 0.871,
        'coated_name': report['coated_analysis']['title'],
        'coated_raw': coated,
        'coated_conf': 0.783,
        'crack_name': report['crack_analysis']['title'],
        'crack_raw': crack,
        'crack_conf': 0.902,
        'indent_name': report['indent_analysis']['title'],
        'indent_raw': indent,
        'indent_conf': 0.664,
        'suggestion': 'AI 建议',
        'constitution': report['constitution']['type'],
        'rejected': rejected,
        'health_report': report,
    }
    record.update(overrides)
    return record


MEMBER = {'id': 1, 'name': '李某某', 'age': 51, 'gender': '女'}


# ---------------------------------------------------------------- P0 合规

@pytest.mark.parametrize('labels', LABELS)
def test_template_sample_values_never_leak(labels):
    data = compose_report(_record(labels), MEMBER, None)
    blob = str(data)
    for sample in TEMPLATE_SAMPLE_VALUES:
        assert sample not in blob, f'模板示例值泄露: {sample}'


def test_missing_fields_render_as_marker_not_template_defaults():
    data = compose_report(_record(('red', 'white', 'normal', 'normal')), MEMBER, None)
    # 系统里没有数据源的文字字段必须是「—」
    for key in ('hospital.name', 'patient.medical_record_no', 'report.exam_no'):
        assert data['fields'][key] == MISSING
    # 无数据源的质控项置空并整块隐藏，不渲染成「合格」
    for key in ('quality.clarity', 'quality.roi', 'quality.exposure'):
        assert data['fields'][key] is None
    assert 'quality' in data['hidden']
    assert data['fields']['patient.name'] == '李某某'
    assert data['fields']['patient.sex'] == '女'
    assert data['fields']['patient.age'] == '51 岁'
    # 置信度不再输出模板示例百分比
    assert data['fields']['results.color']['confidence'] == pytest.approx(0.871)


def test_field_contract_is_exactly_26_and_ordered():
    data = compose_report(_record(('crimson', 'yellow', 'crack', 'indentation')), MEMBER, None)
    assert len(data['fields']) == 26
    assert list(data['fields'].keys()) == REPORT_FIELDS


def test_quality_block_is_hidden_instead_of_faked_pass():
    data = compose_report(_record(('red', 'white', 'normal', 'normal')), MEMBER, None)
    assert 'quality' in data['hidden']
    # 「本次未采集」不能渲染成「合格」
    assert data['fields']['quality.clarity'] is None
    assert data['fields']['quality.roi'] is None
    assert data['fields']['quality.exposure'] is None


def test_missing_images_hide_their_frames():
    data = compose_report(_record(('red', 'white', 'normal', 'normal')), MEMBER, None)
    assert 'images.unet' in data['hidden']
    assert 'images.g_ran' in data['hidden']
    assert 'images.original' not in data['hidden']

    filled = compose_report(
        _record(('red', 'white', 'normal', 'normal'),
                segmented_url='/uploads/seg.jpg', gradcam_url='/uploads/cam.jpg'),
        MEMBER, None)
    assert 'images.unet' not in filled['hidden']
    assert filled['fields']['images.unet'] == '/uploads/seg.jpg'


def test_conclusion_and_advice_are_generated_from_this_image():
    data = compose_report(_record(('crimson', 'yellow', 'crack', 'indentation')), MEMBER, None)
    summary = data['fields']['report.summary']
    assert '深红' in summary and '黄' in summary and '裂纹' in summary and '齿痕' in summary
    advice = data['fields']['report.advice']
    assert len(advice) >= 4
    assert any('饮食' in item for item in advice)
    assert any('作息' in item for item in advice)

    other = compose_report(_record(('red', 'white', 'normal', 'normal')), MEMBER, None)
    assert other['fields']['report.summary'] != summary


def test_rejected_record_has_no_medical_sections():
    data = compose_report(
        _record(('crimson', 'yellow', 'crack', 'indentation'), rejected=True), MEMBER, None)
    assert data['rejected'] is True
    assert data['render_medical_sections'] is False
    assert '重新拍摄' in data['recovery_note']
    for key in ('results.color', 'results.coated', 'results.crack', 'results.indent',
                'report.summary', 'quality'):
        assert key in data['hidden']


# ---------------------------------------------------------------- P1 自适应

def test_weighted_inference_covers_all_combinations_without_fallback():
    types = []
    summaries = set()
    for labels in LABELS:
        report = generate_health_report(*labels)
        constitution = report['constitution']
        assert constitution['type'] not in ('混合体质', '暂不能判断', '')
        assert constitution['primary']['type'] == constitution['type']
        types.append(constitution['type'])
        summaries.add(report['summary'])

    # 36 种组合必须给出 36 种不同结论
    assert len(summaries) == len(LABELS)
    # 主证不应退化成单一类型
    assert len(set(types)) >= 5


def test_secondary_constitution_keeps_signals_that_used_to_be_dropped():
    # 淡白舌 + 黄苔：旧规则判为血虚质并吞掉黄苔热象，现在必须作为兼证保留
    constitution = _infer_constitution('white', 'yellow', 'normal', 'normal')
    assert constitution['type'] == '血虚质'
    assert '偏热体质' in [item['type'] for item in constitution['secondary']]
    assert '苔色偏黄' in constitution['signs']

    # 淡红舌 + 无苔：旧规则落入「混合体质」兜底，现在应判为阴虚
    assert _infer_constitution('red', 'nocoated', 'normal', 'normal')['type'] == '阴虚质'

def test_healthy_tongue_still_reads_as_balanced():
    report = generate_health_report('red', 'white', 'normal', 'normal')
    assert report['constitution']['type'] == '平和质'
    assert report['constitution']['secondary'] == []


# ---------------------------------------------------------------- P2 可修改

@pytest.fixture
def client(monkeypatch):
    app.dependency_overrides[auth.get_current_user] = lambda: {'id': 1, 'username': 'tester'}
    monkeypatch.setattr(auth, 'verify_member_access', lambda *args, **kwargs: None)
    try:
        yield TestClient(app)
    finally:
        app.dependency_overrides.pop(auth.get_current_user, None)


@pytest.fixture
def history_id():
    record = _record(('crimson', 'yellow', 'crack', 'indentation'))
    record.pop('id')
    return database.save_history(record)


def test_get_report_endpoint_returns_composed_payload(client, history_id):
    resp = client.get(f'/api/v1/history/{history_id}/report')
    assert resp.status_code == 200
    body = resp.json()
    assert body['code'] == 0
    data = body['data']
    assert len(data['fields']) == 26
    assert data['fields']['report.report_no'].endswith(f'{history_id:04d}')
    assert data['meta']['signed'] is False
    assert 'report.summary' in data['editable_fields']


def test_put_creates_new_version_and_keeps_original_record_untouched(client, history_id):
    original = database.get_history_detail(history_id)

    resp = client.put(f'/api/v1/history/{history_id}/report', json={
        'fields': {
            'report.summary': '医师修改后的结论',
            'results.color.note': '医师修改后的提示',
            'patient.medical_record_no': 'MR-2026-0088',
        }
    })
    assert resp.status_code == 200
    body = resp.json()
    assert body['code'] == 0
    assert body['data']['version'] == 1
    report = body['data']['report']
    assert report['fields']['report.summary'] == '医师修改后的结论'
    assert report['fields']['results.color']['note'] == '医师修改后的提示'
    assert report['fields']['patient.medical_record_no'] == 'MR-2026-0088'
    assert report['meta']['draft_applied'] is True

    # 原始诊断记录不被改写
    assert database.get_history_detail(history_id)['health_report'] == original['health_report']

    # 再改一次 → 版本递增
    again = client.put(f'/api/v1/history/{history_id}/report', json={
        'fields': {'report.summary': '第二版结论'}
    }).json()
    assert again['data']['version'] == 2
    assert again['data']['report']['fields']['report.summary'] == '第二版结论'


def test_unknown_fields_are_rejected_by_whitelist(client, history_id):
    resp = client.put(f'/api/v1/history/{history_id}/report', json={
        'fields': {'report.report_no': 'FAKE-0001', 'patient.name': '改动'}
    })
    assert resp.status_code == 200
    saved = resp.json()['data']['saved_fields']
    assert saved == ['patient.name']


def test_sign_stores_reviewer_and_marks_report_signed(client, history_id):
    client.put(f'/api/v1/history/{history_id}/report',
               json={'fields': {'report.summary': '待签结论'}})
    resp = client.post(f'/api/v1/history/{history_id}/report/sign',
                       json={'reviewer_name': '王医师', 'reviewer_title': '主治中医师'})
    assert resp.status_code == 200
    body = resp.json()['data']
    assert body['reviewer_name'] == '王医师'
    assert body['signed_at']
    report = body['report']
    assert report['meta']['signed'] is True
    assert report['fields']['report.summary'] == '待签结论'

    versions = client.get(f'/api/v1/history/{history_id}/report/versions').json()['data']
    assert versions[0]['version'] == body['version']
    assert versions[0]['signed_at']


def test_sign_requires_reviewer_name(client, history_id):
    resp = client.post(f'/api/v1/history/{history_id}/report/sign',
                       json={'reviewer_name': ''})
    assert resp.status_code == 422


def test_missing_record_returns_404(client):
    resp = client.get('/api/v1/history/999999/report')
    assert resp.status_code == 404
