# -*- coding: utf-8 -*-
"""A4 舌象报告合成器

把「一条历史记录 + 一个成员 + 最新草稿」合成为模板所需的 26 个字段。

设计原则（对应 2026-12 报告模块审计的 P0 项）：
    1. 缺数据一律输出 MISSING（「—」），**绝不回落到示例值**。
       模板里的「张某某 / 42 岁 / MR****2601 / TJ-20261201-0001」等示例数据不进产品。
    2. 结论与建议必须由本次舌象生成：
       report.summary  ← health_report['summary']（四维逐句拼装）
       report.advice   ← 复查/饮食/作息/兼证 + 合规声明
       results.*.note  ← health_report['*_analysis']['summary']
    3. 无数据源的区块整块隐藏而不是伪装成「合格」：
       quality.clarity / roi / exposure 目前后端不产出，故 hide_blocks 含 'quality'。
    4. 拒诊（rejected）不生成医学内容，只给复采指引。
"""
from __future__ import annotations

from datetime import datetime

from api.config import settings

MISSING = '—'

# 模板 26 个字段（顺序即报告顺序，不得增删改名）
REPORT_FIELDS = [
    'hospital.name',
    'report.report_no',
    'patient.name',
    'patient.sex',
    'patient.age',
    'patient.medical_record_no',
    'report.department',
    'report.exam_no',
    'report.collected_at',
    'report.reported_at',
    'images.original',
    'images.unet',
    'images.g_ran',
    'results.color',
    'results.coated',
    'results.crack',
    'results.indent',
    'report.summary',
    'quality.clarity',
    'quality.roi',
    'quality.exposure',
    'model.version',
    'report.advice',
    'model.name',
    'reviewer.name',
    'reviewer.date',
]

# 医生可在报告页直接修改的字段（改后写入草稿版本，不改原始诊断记录）
EDITABLE_FIELDS = [
    'hospital.name',
    'report.department',
    'patient.name',
    'patient.sex',
    'patient.age',
    'patient.medical_record_no',
    'report.exam_no',
    'results.color.note',
    'results.coated.note',
    'results.crack.note',
    'results.indent.note',
    'report.summary',
    'report.advice',
    'reviewer.name',
    'reviewer.date',
]

# 图像字段：无图时整块隐藏该图位，而不是留空框
IMAGE_FIELDS = ['images.original', 'images.unet', 'images.g_ran']

_SEX_MAP = {
    'male': '男', 'm': '男', '男': '男', '1': '男',
    'female': '女', 'f': '女', '女': '女', '2': '女',
}


def _text(value) -> str:
    """把任意值规整为非空字符串；空值统一返回 MISSING。"""
    if value is None:
        return MISSING
    if isinstance(value, str):
        value = value.strip()
        return value or MISSING
    return str(value)


def _format_sex(value) -> str:
    if not value:
        return MISSING
    raw = str(value).strip()
    return _SEX_MAP.get(raw.lower(), raw)


def _format_age(value) -> str:
    if value is None or value == '':
        return MISSING
    try:
        return f'{int(value)} 岁'
    except (TypeError, ValueError):
        return _text(value)


def _format_time(value) -> str:
    """'2026-12-01 09:26:31' → '2026-12-01 09:26'"""
    if not value:
        return MISSING
    raw = str(value)
    return raw[:16] if len(raw) >= 16 else raw


def build_report_no(history_id, created_at) -> str:
    """报告编号：{前缀}-YYYYMMDD-记录号（同一记录永远得到同一编号）"""
    prefix = (settings.report_number_prefix or 'TJ').strip() or 'TJ'
    date_part = ''
    if created_at:
        try:
            date_part = datetime.strptime(str(created_at)[:19], '%Y-%m-%d %H:%M:%S').strftime('%Y%m%d')
        except ValueError:
            date_part = ''
    if not date_part:
        date_part = datetime.now().strftime('%Y%m%d')
    try:
        seq = f'{int(history_id):04d}'
    except (TypeError, ValueError):
        seq = '0000'
    return f'{prefix}-{date_part}-{seq}'


def _advice_items(health_report: dict) -> list:
    """按 复查 → 饮食 → 作息 → 兼证 → 合规声明 组装建议栏。

    每一条都来自本次舌象，不再出现模板里的静态话术。
    """
    items = []
    review = (health_report or {}).get('review_advice')
    if review:
        items.append(review)
    diet = (health_report or {}).get('diet_advice')
    if diet:
        items.append(f'饮食：{diet}')
    lifestyle = (health_report or {}).get('lifestyle_advice')
    if lifestyle:
        items.append(f'作息：{lifestyle}')
    secondary = (health_report or {}).get('secondary_advice')
    if secondary:
        items.append(secondary)
    items.append('请由执业医师结合临床表现复核，不依据本报告自行用药。')
    return items


def _result_row(record: dict, health_report: dict, task: str, label: str) -> dict:
    """四项结果行：结果值 / 置信度 / 结果提示（提示取自该维度分析摘要）"""
    analysis = (health_report or {}).get(f'{task}_analysis') or {}
    return {
        'label': _text(record.get(f'{task}_name')),
        'confidence': record.get(f'{task}_conf'),
        'note': _text(analysis.get('summary')),
        'item': label,
    }


def compose_report(record: dict, member: dict | None = None, draft: dict | None = None) -> dict:
    """把一条历史记录合成为报告数据。

    Args:
        record: history 表行（get_history_detail 的返回值）
        member: 成员档案（name / age / gender）
        draft:  最新草稿（含 fields / reviewer / signed_at），优先级高于原始记录

    Returns:
        {
            'history_id', 'rejected', 'render_medical_sections',
            'fields': {26 个字段: 值},        # report.advice / results.* 为结构化对象
            'hidden': [...],                  # 不渲染的字段
            'missing': [...],                 # 渲染为「—」的字段
            'meta': {...},
        }
    """
    member = member or {}
    health_report = record.get('health_report') or {}
    if isinstance(health_report, str):
        health_report = {}

    rejected = bool(record.get('rejected'))
    history_id = record.get('id')
    created_at = record.get('created_at')

    fields = {}

    # --- 报告头 ---
    fields['hospital.name'] = _text(settings.report_hospital_name)
    fields['report.report_no'] = build_report_no(history_id, created_at)

    # --- 患者信息 ---
    fields['patient.name'] = _text(member.get('name'))
    fields['patient.sex'] = _format_sex(member.get('gender'))
    fields['patient.age'] = _format_age(member.get('age'))
    fields['patient.medical_record_no'] = MISSING
    fields['report.department'] = _text(settings.report_department)
    fields['report.exam_no'] = MISSING
    fields['report.collected_at'] = _format_time(created_at)
    fields['report.reported_at'] = _format_time(created_at)

    # --- 影像 ---
    fields['images.original'] = (record.get('image_url') or '').strip()
    fields['images.unet'] = (record.get('segmented_url') or '').strip()
    fields['images.g_ran'] = (record.get('gradcam_url') or '').strip()

    # --- 系统信息 ---
    fields['model.name'] = _text(settings.report_model_label)
    fields['model.version'] = _text(settings.report_model_version)
    fields['reviewer.name'] = MISSING
    fields['reviewer.date'] = MISSING

    # --- 医学内容 ---
    if rejected:
        fields['results.color'] = None
        fields['results.coated'] = None
        fields['results.crack'] = None
        fields['results.indent'] = None
        fields['report.summary'] = MISSING
        fields['report.advice'] = []
        fields['quality.clarity'] = None
        fields['quality.roi'] = None
        fields['quality.exposure'] = None
        hidden = [f for f in IMAGE_FIELDS if not fields[f]]
        hidden += ['results.color', 'results.coated', 'results.crack', 'results.indent',
                   'report.summary', 'report.advice', 'reviewer.name', 'reviewer.date']
        hidden.append('quality')
        fields = {key: fields.get(key) for key in REPORT_FIELDS}
        return {
            'history_id': history_id,
            'rejected': True,
            'render_medical_sections': False,
            'recovery_note': _text(health_report.get('review_advice')
                                   or '本次识别信息不足，请在光线充足、舌体完整清晰的条件下重新拍摄。'),
            'fields': fields,
            'hidden': hidden,
            'missing': [f for f in REPORT_FIELDS if fields.get(f) == MISSING],
            'meta': _meta(record, member, draft, editable=False),
        }

    fields['results.color'] = _result_row(record, health_report, 'color', '舌色')
    fields['results.coated'] = _result_row(record, health_report, 'coated', '舌苔')
    fields['results.crack'] = _result_row(record, health_report, 'crack', '裂纹')
    fields['results.indent'] = _result_row(record, health_report, 'indent', '齿痕')

    fields['report.summary'] = _text(health_report.get('summary'))
    fields['report.advice'] = _advice_items(health_report)

    # 质控三项：后端目前不产出清晰度/ROI/曝光指标 → 整块隐藏，不伪装成「合格」
    fields['quality.clarity'] = None
    fields['quality.roi'] = None
    fields['quality.exposure'] = None

    # --- 草稿覆盖（医生修改优先） ---
    applied = False
    if draft and isinstance(draft.get('fields'), dict):
        for key, value in draft['fields'].items():
            if value is None or value == '':
                continue
            # 结果提示以 results.<task>.note 的形式单独覆盖
            if key.endswith('.note') and key.count('.') == 2:
                base = key[:-len('.note')]
                if isinstance(fields.get(base), dict):
                    fields[base] = {**fields[base], 'note': str(value)}
                    applied = True
                    continue
            if key in fields:
                fields[key] = value
                applied = True

    hidden = [f for f in IMAGE_FIELDS if not fields.get(f)]
    if not any(fields.get(f) for f in ('quality.clarity', 'quality.roi', 'quality.exposure')):
        hidden.append('quality')

    # 统一按模板顺序输出，保证前端渲染与字段契约稳定
    fields = {key: fields.get(key) for key in REPORT_FIELDS}
    missing = [f for f in REPORT_FIELDS if fields.get(f) in (None, '', MISSING)]

    return {
        'history_id': history_id,
        'rejected': False,
        'render_medical_sections': True,
        'fields': fields,
        'hidden': hidden,
        'missing': missing,
        'meta': _meta(record, member, draft, editable=True, draft_applied=applied),
    }


def _meta(record, member, draft, editable: bool, draft_applied: bool = False) -> dict:
    draft = draft or {}
    return {
        'history_id': record.get('id'),
        'member_id': record.get('member_id'),
        'created_at': record.get('created_at'),
        'editable_fields': list(EDITABLE_FIELDS) if editable else [],
        'draft_applied': draft_applied,
        'version': draft.get('version'),
        'editor': draft.get('editor'),
        'updated_at': draft.get('updated_at'),
        'reviewer_name': draft.get('reviewer_name'),
        'reviewer_title': draft.get('reviewer_title'),
        'signed_at': draft.get('signed_at'),
        'signed': bool(draft.get('signed_at')),
        'constitution': (record.get('health_report') or {}).get('constitution', {}).get('type')
        if isinstance(record.get('health_report'), dict) else None,
    }
