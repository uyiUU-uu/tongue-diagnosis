# -*- coding: utf-8 -*-
"""
中医安全守护层：输出前禁忌校验

由 llm_service.py 拆分而来（P3 结构治理），为 LLMService 的 mixin 模块。

任务 29 扩展：新增 guard_specific_question，检查具体营养问题的回答正文和来源
是否被古方药物/剂量污染，检测到时删改而非只追加警告。
"""
import json
import re
import httpx
import asyncio
from typing import AsyncGenerator
from api.config import settings
from api.services.diagnosis_context import raw_feature, constitution_type
from api.services.classification import DISPLAY_MAP

# ============================================================
#  中医安全守护层 (创新点)：输出前禁忌校验
# ============================================================

SAFETY_RULES = [
    (['深红', '绛', 'crimson', '热盛', '实热'], ['温补', '人参', '鹿茸', '桂圆'],
     '舌色深红提示实热/阴虚火旺，不宜温补，建议清热养阴。'),
    (['淡白', '血虚', '阳虚'], ['清热', '泻火', '凉茶', '苦寒'],
     '舌色淡白提示气血不足/阳虚，不宜过度清热泻火。'),
    (['齿痕', 'indentation', '脾虚', '湿困'], ['冷饮', '生冷', '冰'],
     '齿痕提示脾虚湿困，忌生冷冰饮，宜温热饮食。'),
    (['黄苔', '湿热'], ['油腻', '油炸'],
     '苔黄提示湿热，忌油腻辛辣，宜清淡饮食。'),
    (['裂纹', '阴虚'], ['熬夜'],
     '裂纹提示阴液亏虚，忌熬夜伤阴。'),
    # —— 补充的体质/舌象触发规则 ——
    # trigger 优先绑定可观测舌象特征（淡白舌→阳虚、腻苔/齿痕→痰湿、紫暗→血瘀），
    # 同时保留体质字符串（阳虚/痰湿/气郁）以兼容上游推断扩展；两条路径均可触发。
    (['淡白', '阳虚', '胖嫩', '嫩', '白滑苔'], ['生冷', '冰镇', '冰', '苦寒', '西瓜', '绿豆'],
     '舌淡白/阳虚体质怕冷，忌生冷寒凉，宜温补脾肾。'),
    (['腻', '痰湿', '白腻', '厚苔', '黏腻', '齿痕'], ['滋补', '阿胶', '熟地', '肥甘', '甜腻', '奶油'],
     '苔腻/痰湿体质忌滋腻肥甘，宜健脾化湿。'),
    (['紫暗', '青紫', '瘀斑', '血瘀', '斑点'], ['寒凉', '止血', '凝血'],
     '舌紫暗瘀斑提示血瘀，忌寒凉凝滞，宜活血行气。'),
    (['气郁', '肝郁', '郁闷'], ['峻补', '壅补', '阿胶'],
     '气郁体质忌峻补壅滞，宜疏肝理气。'),
    (['阴虚', '火旺', '深红', '裂纹', '绛'], ['辛辣', '花椒', '辣椒', '羊肉', '姜', '肉桂', '温燥', '韭菜'],
     '阴虚火旺忌辛温燥烈，宜滋阴润燥。'),
]

# 否定词：其后的禁忌词视为“规避该行为”，不应触发安全拦截（如“避免油腻”是正解）
_NEG_MARKERS = ['避免', '忌', '戒', '少', '不', '勿', '莫', '禁', '不宜', '少吃', '远离', '拒绝', '别']


class SafetyMixin:
    """输出禁忌校验（mixin）"""

    @staticmethod
    def _build_safe_context(context):
        """从聊天上下文提取用于安全校验的舌象特征文本"""
        if not context or not isinstance(context, dict):
            return ''
        diag = context.get('diagnosis')
        if not diag or not isinstance(diag, dict):
            return ''
        parts = []
        for feat in ['color', 'coated', 'crack', 'indent']:
            raw = raw_feature(feat, diag.get(feat))
            # A negative label must never contain the positive trigger text.
            if raw and not (feat in ('crack', 'indent') and raw == 'normal'):
                parts.append(DISPLAY_MAP[feat][raw])
        return '，'.join([p for p in parts if p])


    def guard_answer(self, context, answer_text):
        """统一安全出口：根据诊断上下文对【真实生成的回答】做禁忌校验。

        返回 (answer_text, guard_block)；guard_block 为空字符串表示通过。
        被 Ollama / 回退 / Agent 三条路径统一调用，确保生产环境下安全守护全覆盖。
        """
        if not answer_text:
            return answer_text, ''
        ctx = self._build_safe_context(context)
        constitution = constitution_type(context.get('diagnosis')) if isinstance(context, dict) else ''
        res = self._safety_check(ctx, constitution, answer_text)
        if res['passed']:
            return answer_text, ''
        return answer_text, res['guard_text']


    @staticmethod
    def _safety_check(context_text, constitution, answer_text):
        """中医安全校验（证候触发 → 禁忌扫描）。

        触发条件只看诊断上下文（舌象特征 + 体质），与回答内容无关；
        禁忌扫描只看【真实生成的回答文本】(answer_text)，不再扫静态 suggestion。
        返回 {'passed': bool, 'guard_text': str}。
        """
        diag = (context_text or '') + '，' + (constitution or '')
        answer = answer_text or ''
        hits = []
        for triggers, forbidden, tip in SAFETY_RULES:
            if not any(t in diag for t in triggers):
                continue
            for word in forbidden:
                idx = answer.find(word)
                triggered = False
                while idx >= 0:
                    separators = '，。；\n;,.!?！？'
                    # 子句级否定检测：到最近标点前的整段若含否定标记，视为“规避该行为”
                    last_sep = max((answer[:idx].rfind(c) for c in separators), default=-1)
                    sentence = answer[last_sep + 1:idx]
                    # 后置否定检测：禁忌词紧接其后（如“温燥不宜多吃”）亦视为规避
                    post = answer[idx + len(word): idx + len(word) + 6]
                    boundary = min((i for i, c in enumerate(post) if c in separators), default=len(post))
                    post = post[:boundary]
                    neg_hit = (any(m in sentence for m in _NEG_MARKERS)
                               or any(m in post for m in _NEG_MARKERS))
                    if neg_hit:
                        idx = answer.find(word, idx + len(word))
                        continue
                    triggered = True
                    break
                if triggered:
                    hits.append(tip)
                    break
        if hits:
            return {'passed': False,
                    'guard_text': '⚠️ 安全提醒：以下建议可能与您的舌象/体质冲突，请谨慎并咨询专业中医师：\n- ' + '；'.join(hits[:3])}
        return {'passed': True, 'guard_text': ''}

# ============================================================
#  任务 29：具体营养问题安全守护
# ============================================================

# 古方/中成药名称（出现在具体营养问题回答中视为污染）
_HERBAL_FORMULAS = (
    '参苓白术散', '归脾丸', '补中益气丸', '六味地黄丸', '知柏地黄丸',
    '龙胆泻肝丸', '二妙丸', '四物汤', '乌鸡白凤丸', '四神汤',
    '当归生姜羊肉汤', '银耳莲子羹', '百合粥', '绿豆汤', '冬瓜排骨汤',
    '红枣小米粥', '黄芪炖鸡',
)

# 常见中药材（带剂量时视为处方内容）
_HERBS = (
    '黄芪', '党参', '当归', '红枣', '枸杞', '茯苓', '薏米', '山药',
    '芡实', '陈皮', '银耳', '百合', '桑葚', '麦冬', '茵陈蒿',
    '菊花', '蜂蜜', '人参', '鹿茸', '桂圆', '阿胶', '熟地',
    '冬虫夏草', '三七', '白术', '白芍', '川芎', '熟地黄',
)

# 剂量模式：数字 + 单位（g/枚/分钟/次/杯/克/毫升）
_DOSAGE_PATTERN = re.compile(r'(\d+(?:\.\d+)?)\s*(g|克|枚|分钟|次|杯|毫升|ml|片|粒|袋|包|贴|壮)')

# 体质模板三大块标题（出现在具体营养问题回答中视为污染）
_TEMPLATE_SECTIONS = (
    '【饮食建议】', '【作息建议】', '【运动建议】', '【中医调理】',
    '🍽️  【饮食建议】', '🌙 【作息建议】', '🏃 【运动建议】', '🌿 【中医调理】',
    '🍽️ 【饮食', '🌙 【作息', '🏃 【运动', '🌿 【中医',
)


def detect_herbal_pollution(answer_text: str) -> dict:
    """检测回答正文中是否包含古方药物和剂量。

    返回 dict：
        polluted: bool - 是否被污染
        formulas: list - 命中的古方名
        herbs_with_dosage: list - 带剂量的中药材
        template_sections: list - 命中的模板块标题
    """
    text = answer_text or ''
    formulas = [f for f in _HERBAL_FORMULAS if f in text]
    # 检测带剂量的中药材（药材名 + 剂量模式在同一句中）
    herbs_with_dosage = []
    for herb in _HERBS:
        if herb not in text:
            continue
        # 检查药材附近是否有剂量
        for m in re.finditer(re.escape(herb), text):
            window = text[m.start():m.start() + 30]
            if _DOSAGE_PATTERN.search(window):
                herbs_with_dosage.append(herb)
                break
    template_sections = [s for s in _TEMPLATE_SECTIONS if s in text]
    polluted = bool(formulas or herbs_with_dosage or template_sections)
    return {
        'polluted': polluted,
        'formulas': formulas,
        'herbs_with_dosage': herbs_with_dosage,
        'template_sections': template_sections,
    }


def guard_specific_question(answer_text: str, sources: list = None) -> tuple:
    """具体营养问题的安全守护。

    检查回答正文和来源卡片中是否包含古方药物/剂量/体质模板，
    检测到时删改回答而非只追加警告。

    返回 (cleaned_answer, was_cleaned)：
        cleaned_answer: 清理后的回答（删除污染内容并替换为安全提示）
        was_cleaned: 是否进行了清理
    """
    text = answer_text or ''
    pollution = detect_herbal_pollution(text)
    if not pollution['polluted']:
        # 检查来源卡片
        sources = sources or []
        source_polluted = False
        for s in sources:
            src_text = (s.get('title', '') + s.get('excerpt', ''))
            if detect_herbal_pollution(src_text)['polluted']:
                source_polluted = True
                break
        if not source_polluted:
            return text, False
        # 来源有污染但正文干净：仅标记来源不可靠
        return text + '\n\n⚠️ 注意：部分来源资料与您的问题主题不直接相关，请谨慎参考。', True

    # 正文有污染：删除污染行并替换为安全提示
    lines = text.split('\n')
    cleaned_lines = []
    removed_count = 0
    for line in lines:
        line_pollution = detect_herbal_pollution(line)
        if line_pollution['polluted']:
            removed_count += 1
            continue
        cleaned_lines.append(line)
    cleaned = '\n'.join(cleaned_lines).strip()
    # 追加安全提示
    cleaned += '\n\n⚠️ 安全提示：原回答中包含与您具体问题不直接相关的中医处方/体质模板内容，已自动删除。如需中医调理方案，请明确询问（如"七天调理计划"）。'
    return cleaned, True
