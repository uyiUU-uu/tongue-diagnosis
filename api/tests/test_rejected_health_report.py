"""Rejected classifications must not become a confident health report."""
import itertools

import pytest

from api.services import health_report


LABELS = list(itertools.product(
    ('red', 'white', 'crimson'),
    ('white', 'yellow', 'nocoated'),
    ('normal', 'crack'),
    ('normal', 'indentation'),
))


@pytest.mark.parametrize('labels', LABELS)
def test_rejected_report_does_not_depend_on_unreliable_labels(labels):
    rejected = health_report.generate_health_report(*labels, rejected=True)
    unknown = health_report.generate_health_report('', '', '', '', rejected=True)

    assert rejected == unknown
    assert rejected['constitution']['type'] == '暂不能判断'
    assert rejected['diet_advice'] == ''
    assert rejected['lifestyle_advice'] == ''
    assert '重新拍摄' in rejected['review_advice']
    for task in ('color', 'coated', 'crack', 'indent'):
        analysis = rejected[f'{task}_analysis']
        assert analysis['severity'] == 'unknown'
        assert '信息不足' in analysis['summary']


def test_rejected_report_skips_constitution_inference(monkeypatch):
    def unsupported_inference(*_):
        pytest.fail('Rejected classifications must never reach constitution inference')

    monkeypatch.setattr(health_report, '_infer_constitution', unsupported_inference)
    report = health_report.generate_health_report(
        'crimson', 'yellow', 'crack', 'indentation', rejected=True,
    )
    assert '信息不足' in report['constitution']['description']


def test_rejected_report_keeps_structure_and_independent_analysis_objects():
    args = ('red', 'white', 'normal', 'normal')
    report = health_report.generate_health_report(*args, rejected=True)
    normal = health_report.generate_health_report(*args)
    assert report.keys() == normal.keys()
    assert report['constitution'].keys() == normal['constitution'].keys()
    for task in ('color', 'coated', 'crack', 'indent'):
        assert report[f'{task}_analysis'].keys() == normal[f'{task}_analysis'].keys()

    report['color_analysis']['severity'] = 'changed'
    assert report['crack_analysis']['severity'] == 'unknown'
    assert health_report.generate_health_report(*args, rejected=True)['color_analysis']['severity'] == 'unknown'


@pytest.mark.parametrize('labels', LABELS)
def test_available_reports_retain_rule_based_content(labels):
    report = health_report.generate_health_report(*labels, rejected=False)
    expected = health_report._infer_constitution(*labels)
    assert report['constitution'] == expected
    assert report['diet_advice'] == health_report.DIET_ADVICE[expected['type']]
    assert report['lifestyle_advice'] == health_report.LIFESTYLE_ADVICE[expected['type']]
    assert report['color_analysis'] == health_report.COLOR_ANALYSIS[labels[0]]
    assert report['coated_analysis'] == health_report.COATED_ANALYSIS[labels[1]]
    assert report['crack_analysis'] == health_report.CRACK_ANALYSIS[labels[2]]
    assert report['indent_analysis'] == health_report.INDENT_ANALYSIS[labels[3]]
