# -*- coding: utf-8 -*-
"""
Agent 工具系统 — Tool Calling + ReAct Agent 编排层

让 AI 助手不再只是被动回答，而是能主动调用工具完成"任务"。
支持两种执行路径：
  1. Ollama 可用时：让 LLM 生成 tool_call（优先）
  2. Ollama 不可用时：规则引擎根据意图路由到工具链（保证可用性）

本模块导出：
  - tools / register_tool / get_tool_specs / call_tool：工具注册与调用
  - ToolCallingAgent：ReAct 风格 Agent 编排器
"""
from functools import wraps
import asyncio
import json
import os
import re
from datetime import datetime, timedelta, date
from api.services.diagnosis_context import (
    constitution_type, constitution_from_features, advice_key, normalize_diagnosis,
)
from api.services.knowledge_base import is_knowledge_question


# ============================================================
#  结构化意图解析（第一阶段：统一意图路由）
# ============================================================

# 已知意图集合
INTENT_TYPES = (
    'report_explanation',    # 舌象报告解读
    'constitution_assessment',  # 体质信息分析
    'meal_plan',             # 单日餐食安排
    'multi_day_plan',        # 多日计划
    'general_advice',        # 一般健康建议
    'specific_question',     # 具体物品的用量/是否需要/选择问题（不靠枚举食物）
    'history_query',         # 历史查询
    'trend_analysis',        # 趋势分析
    'literature_question',   # 文献解释
    'capability_question',   # 功能说明
    'clarification',         # 需要澄清
    'knowledge',             # 知识库问答（保留）
    'no_members',            # 无成员
)

# 功能说明关键词
_CAPABILITY_KEYWORDS = (
    '你是谁', '你能做什么', '能做什么', '功能', '帮助', '帮我什么', '怎么用',
    '使用方法', 'who are you', 'what can you do',
)

# 报告解读关键词
_REPORT_KEYWORDS = (
    '解释下我的报告', '解释我的报告', '解读我的报告', '解读报告', '看下我的报告',
    '舌象分析', '分析下我的舌象', '分析我的舌象', '我的舌象怎么样', '报告解读',
    '我的报告', '看下报告', '帮我看看报告',
    '解读我的舌诊报告', '解读舌诊报告', '解读我的舌象',
)

# 体质分析关键词
_CONSTITUTION_KEYWORDS = (
    '什么体质', '我是什么体质', '属于什么体质', '我属于什么体质',
    '分析下我的体质', '分析我的体质', '判断体质', '体质是什么',
    '辨证', '我的体质', '是啥体质',
)

# 历史查询关键词
_HISTORY_KEYWORDS = (
    '查历史', '历史记录', '之前的记录', '查一下记录', '以前的记录',
    '上次舌诊', '上次记录', '查舌诊', '我的记录', '历史',
)

# 趋势分析关键词
_TREND_KEYWORDS = (
    '变化趋势', '有没有变好', '有没有恶化', '走势', '趋势',
    '变化', '对比', '变好', '变差',
)

# 文献问题关键词（与 is_knowledge_question 协同）
_LITERATURE_KEYWORDS = (
    '文献', '书上说', '中医说', '黄帝内经', '伤寒论',
    '资料', '论文', '研究',
)

# 餐食/计划关键词
_MEAL_KEYWORDS = (
    '吃什么', '推荐吃', '适合吃', '能吃', '宜吃', '建议吃',
    '晚餐', '早餐', '午餐', '早中晚',
    '三餐', '餐食安排', '安排餐食', '三餐安排',
)
_PLAN_MULTI_DAY_KEYWORDS = (
    '七天', '7天', '一周', '1周', '两周', '14天',
    '多天', '几天计划', '调理方案', '调理计划',
)

# 一般建议关键词
# 注意：'推荐'/'建议' 不再单独触发 general_advice，避免"推荐喝多少蛋白粉"被误判
# 仅当上下文确实表达"健康调理/养生方向"时才进入 general_advice
_ADVICE_KEYWORDS = (
    '调理', '养生', '怎么办', '应该',
)

# 具体物品的使用/用量/选择问题模式（不靠枚举所有食物，而是检测问句模式）
# 命中后识别为 specific_question，不调用 generate_health_plan，不输出体质模板
# 模式分两类：
#   - "动词 + 物品"（如"推荐喝多少X"）：用贪婪匹配，捕获后清理尾部标点
#   - "物品 + 动词"（如"X要喝吗"）：用非贪婪匹配，捕获后清理首尾
_SPECIFIC_QUESTION_PATTERNS = [
    # "推荐/建议 + 喝/吃多少 + 物品"（物品在后，贪婪到问号/结尾）
    r'推荐喝多少(.{1,12})',
    r'推荐吃多少(.{1,12})',
    r'建议喝多少(.{1,12})',
    r'建议吃多少(.{1,12})',
    # "物品 + 推荐/建议 + 喝/吃多少"
    r'(.{1,12}?)推荐喝多少',
    r'(.{1,12}?)推荐吃多少',
    r'(.{1,12}?)建议喝多少',
    r'(.{1,12}?)建议吃多少',
    # "喝/吃多少 + 物品"
    r'喝多少(.{1,12})',
    r'吃多少(.{1,12})',
    # "物品 + 是否需要"
    r'(.{1,12}?)要喝吗',
    r'(.{1,12}?)要吃吗',
    r'(.{1,12}?)要不要',
    r'(.{1,12}?)能喝吗',
    r'(.{1,12}?)能吃吗',
    r'(.{1,12}?)可以喝吗',
    r'(.{1,12}?)可以吃吗',
    # "物品 + 用量"
    r'(.{1,12}?)一天多少',
    r'(.{1,12}?)一天喝多少',
    r'(.{1,12}?)一天吃多少',
    r'(.{1,12}?)怎么吃',
    r'(.{1,12}?)怎么喝',
    r'(.{1,12}?)多少克',
    r'(.{1,12}?)多少毫升',
    # "物品 + 不要喝/吃太多"（否定表达仍是具体问题）
    r'(.{1,12}?)不要喝太多',
    r'(.{1,12}?)不要吃太多',
    r'(.{1,12}?)别喝太多',
    r'(.{1,12}?)别吃太多',
]

# 计划性词汇：命中后即使匹配具体问题模式也不识别为 specific_question
_PLAN_INDICATORS = (
    '一周', '七天', '7天', '1周', '两周', '14天',
    '计划', '方案', '三餐', '早餐', '午餐', '晚餐',
    '早饭', '午饭', '晚饭', '早中晚',
)

# 现代营养/补充剂相关词（用于判断 specific_question 的 domain）
_MODERN_NUTRITION_TERMS = (
    '蛋白粉', '蛋白', '乳清', '肌酸', '维生素', '鱼油', '益生菌',
    '钙片', '铁剂', '锌', '镁', '膳食纤维', '代餐', '运动饮料',
    '功能饮料', '保健品', '营养品', '补剂', '补充剂',
)


def _is_modern_topic(text: str) -> bool:
    """判断文本是否涉及现代营养/补充剂话题。"""
    text = text or ''
    return any(term in text for term in _MODERN_NUTRITION_TERMS)


def _clean_object(obj: str) -> str:
    """清理捕获到的对象名：去除首尾标点、修饰词、动词、问句词。"""
    obj = (obj or '').strip()
    # 去除首尾标点和空白
    obj = re.sub(r'^[，,。.；;！!？?\s]+', '', obj)
    obj = re.sub(r'[，,。.；;！!？?\s]+$', '', obj)
    # 去除首部修饰词
    for prefix in ('请问', '请', '想', '想要', '需要', '推荐', '建议'):
        if obj.startswith(prefix):
            obj = obj[len(prefix):].strip()
    # 去除尾部问句词（如"要喝吗""要吃吗""要不要"）
    for suffix in ('要喝吗', '要吃吗', '要不要', '能喝吗', '能吃吗',
                    '可以喝吗', '可以吃吗', '要喝', '要吃', '喝吗', '吃吗',
                    '喝', '吃'):
        if obj.endswith(suffix) and len(obj) > len(suffix):
            obj = obj[:-len(suffix)].strip()
            break
    # 再次去除首尾标点
    obj = re.sub(r'^[，,。.；;！!？?\s]+', '', obj)
    obj = re.sub(r'[，,。.；;！!？?\s]+$', '', obj)
    return obj


def _detect_specific_question(msg: str) -> dict | None:
    """检测具体物品的使用/用量/选择问题，不靠枚举所有食物。

    通过问句模式（如"X要喝吗""X一天多少""喝多少X"）识别具体对象和动作，
    排除明显包含计划性词汇的请求（如"一周计划""三餐安排"）。

    返回 dict（含 object/action）或 None。
    """
    if not msg:
        return None
    # 排除明显计划性请求
    if any(k in msg for k in _PLAN_INDICATORS):
        return None
    for pattern in _SPECIFIC_QUESTION_PATTERNS:
        m = re.search(pattern, msg)
        if not m:
            continue
        obj = _clean_object(m.group(1))
        # 过滤掉过短/无意义的捕获
        if len(obj) < 1:
            continue
        if obj in ('吗', '的', '呢', '啊', '吧', '？', '?', '，', ',', ' '):
            continue
        # 判断动作类型
        if any(k in msg for k in ('要喝吗', '要吃吗', '要不要', '能喝吗', '能吃吗',
                                   '可以喝吗', '可以吃吗', '不要喝太多', '不要吃太多',
                                   '别喝太多', '别吃太多')):
            action = 'necessity'
        elif any(k in msg for k in ('多少', '怎么吃', '怎么喝')):
            action = 'usage'
        else:
            action = 'usage_or_necessity'
        return {'object': obj, 'action': action}
    return None


def _parse_relative_date(message: str, today: date = None) -> str | None:
    """从消息中解析相对日期，返回 ISO 格式 YYYY-MM-DD。

    支持：今天/今天/明天/后天/昨天/大后天/N号/周X。
    默认时区按本地时间（Asia/Shanghai 与本机时间一致）。
    """
    if today is None:
        today = date.today()
    msg = message or ''
    if '今天' in msg or '今日' in msg:
        return today.isoformat()
    if '明天' in msg:
        return (today + timedelta(days=1)).isoformat()
    if '后天' in msg:
        return (today + timedelta(days=2)).isoformat()
    if '大后天' in msg:
        return (today + timedelta(days=3)).isoformat()
    if '昨天' in msg:
        return (today - timedelta(days=1)).isoformat()
    # 具体日期：2026-10-24 或 10月24日 或 24号
    m = re.search(r'(\d{4})-(\d{1,2})-(\d{1,2})', msg)
    if m:
        try:
            return date(int(m.group(1)), int(m.group(2)), int(m.group(3))).isoformat()
        except ValueError:
            pass
    m = re.search(r'(\d{1,2})月(\d{1,2})[日号]', msg)
    if m:
        try:
            return date(today.year, int(m.group(1)), int(m.group(2))).isoformat()
        except ValueError:
            pass
    return None


def _parse_requested_days(message: str) -> int:
    """解析请求的天数。默认 1（单日），明确"七天/一周"才返回 7。"""
    msg = message or ''
    if any(k in msg for k in ('七天', '7天', '一周', '1周')):
        return 7
    if any(k in msg for k in ('两周', '14天')):
        return 14
    if any(k in msg for k in ('三天', '3天')):
        return 3
    if any(k in msg for k in ('五天', '5天')):
        return 5
    m = re.search(r'(\d+)\s*天', msg)
    if m:
        try:
            n = int(m.group(1))
            if 1 <= n <= 30:
                return n
        except ValueError:
            pass
    return 1


def _parse_requested_sections(message: str) -> list:
    """解析请求的餐次。返回 ['breakfast','lunch','dinner'] 子集。"""
    msg = message or ''
    sections = []
    if '早餐' in msg or '早饭' in msg or '早上' in msg:
        sections.append('breakfast')
    if '午餐' in msg or '午饭' in msg or '中午' in msg:
        sections.append('lunch')
    if '晚餐' in msg or '晚饭' in msg or '晚上' in msg:
        sections.append('dinner')
    if not sections:
        # 默认三餐都给
        sections = ['breakfast', 'lunch', 'dinner']
    return sections


def _parse_user_constraints(message: str) -> list:
    """从消息中提取用户已声明的限制/偏好。"""
    msg = message or ''
    constraints = []
    # 忌口
    if any(k in msg for k in ('不吃', '忌口', '不能吃', '不要吃')):
        for food in ('辣', '冰', '油腻', '甜', '海鲜', '牛羊肉', '鸡肉', '猪肉'):
            if food in msg:
                constraints.append(f'忌{food}')
    # 偏好
    if any(k in msg for k in ('喜欢', '爱吃', '偏好')):
        for food in ('粥', '汤', '面', '饭', '素', '荤'):
            if food in msg:
                constraints.append(f'偏好{food}')
    # 限制
    if '素食' in msg:
        constraints.append('素食')
    if '低盐' in msg:
        constraints.append('低盐')
    if '低糖' in msg:
        constraints.append('低糖')
    return constraints


def parse_intent(user_message: str, context: dict = None) -> dict:
    """结构化意图解析。

    返回 dict，至少包含：
        intent: 已知意图类型
        member_id: int | None
        report_id: int | None
        target_date: ISO 日期 | None
        requested_days: int
        requested_sections: list
        user_constraints: list
        missing_info: list
        confidence: float
        raw_message: str
    """
    msg = (user_message or '').strip()
    ctx = context or {}
    member_id = ctx.get('member_id')
    diagnosis = ctx.get('diagnosis')
    report_id = None
    if isinstance(diagnosis, dict):
        report_id = diagnosis.get('history_id')

    result = {
        'intent': 'general_advice',
        'member_id': member_id,
        'report_id': report_id,
        'target_date': None,
        'requested_days': 1,
        'requested_sections': ['breakfast', 'lunch', 'dinner'],
        'user_constraints': [],
        'missing_info': [],
        'confidence': 0.5,
        'raw_message': msg,
    }

    if not msg:
        result['intent'] = 'clarification'
        result['missing_info'].append('问题内容为空')
        result['confidence'] = 0.0
        return result

    # 1. 功能说明（最高优先级，避免被"建议/帮助"误判）
    if any(k in msg for k in _CAPABILITY_KEYWORDS):
        result.update(intent='capability_question', confidence=0.95)
        return result

    # 2. 文献问题（与 is_knowledge_question 协同）
    if is_knowledge_question(msg):
        # is_knowledge_question 为 True 的纯研究问题 → knowledge（保持兼容）
        result.update(intent='knowledge', confidence=0.9)
        return result
    if any(k in msg for k in _LITERATURE_KEYWORDS):
        # 含文献关键词但不是纯研究问题（如"黄帝内经怎么说舌诊"）→ literature_question
        if not any(k in msg for k in ('我的', '本人', '自己', '这次', '这张')):
            result.update(intent='literature_question', confidence=0.9)
            return result

    # 3. 历史查询
    if any(k in msg for k in _HISTORY_KEYWORDS):
        result.update(intent='history_query', confidence=0.9)
        return result

    # 4. 趋势分析
    if any(k in msg for k in _TREND_KEYWORDS):
        result.update(intent='trend_analysis', confidence=0.9)
        return result

    # 5. 报告解读
    if any(k in msg for k in _REPORT_KEYWORDS):
        result.update(intent='report_explanation', confidence=0.9)
        if not diagnosis:
            result['missing_info'].append('未找到舌诊报告，请先上传舌照')
        return result

    # 6. 体质分析
    if any(k in msg for k in _CONSTITUTION_KEYWORDS):
        result.update(intent='constitution_assessment', confidence=0.9)
        if not diagnosis:
            result['missing_info'].append('未找到舌诊报告，将基于历史最近一次报告分析')
        return result

    # 7. 多日计划
    if any(k in msg for k in _PLAN_MULTI_DAY_KEYWORDS):
        result.update(
            intent='multi_day_plan',
            requested_days=_parse_requested_days(msg),
            target_date=_parse_relative_date(msg),
            user_constraints=_parse_user_constraints(msg),
            confidence=0.85,
        )
        return result

    # 8. 单日餐食
    if any(k in msg for k in _MEAL_KEYWORDS):
        result.update(
            intent='meal_plan',
            requested_days=1,
            target_date=_parse_relative_date(msg),
            requested_sections=_parse_requested_sections(msg),
            user_constraints=_parse_user_constraints(msg),
            confidence=0.85,
        )
        return result

    # 8.5 具体物品的使用/用量/选择问题（在 general_advice 之前检测）
    # 关键修复：避免"蛋白粉要喝吗？推荐喝多少？"被"推荐"误判为 general_advice
    specific = _detect_specific_question(msg)
    if specific:
        obj = specific['object']
        result.update(
            intent='specific_question',
            domain='modern_nutrition' if _is_modern_topic(obj) or _is_modern_topic(msg) else 'general',
            target_object=obj,
            action=specific['action'],
            confidence=0.85,
        )
        return result

    # 9. 一般建议
    if any(k in msg for k in _ADVICE_KEYWORDS):
        # "建议"缺少上下文 → 澄清
        if msg in ('建议', '建议一下', '给点建议') or len(msg) <= 4:
            result.update(intent='clarification', confidence=0.7,
                          missing_info=['请说明建议的方向：饮食/作息/运动/中医调理？'])
            return result
        result.update(
            intent='general_advice',
            user_constraints=_parse_user_constraints(msg),
            confidence=0.7,
        )
        return result

    # 9.5 含"建议/推荐"但未命中具体问题模式且未命中计划性词汇 → 兜底澄清
    # 避免裸"推荐/建议"把问题路由到 Agent 的 generate_health_plan
    if any(k in msg for k in ('建议', '推荐')):
        # 短消息或缺上下文 → 澄清
        if len(msg) <= 6:
            result.update(intent='clarification', confidence=0.6,
                          missing_info=['请说明建议/推荐的方向：饮食/作息/运动/中医调理？或是具体物品的用量？'])
            return result
        # 较长但无明确计划/调理上下文 → 仍走澄清，由 LLM 路径处理
        result.update(intent='clarification', confidence=0.55,
                      missing_info=['请说明您希望解读报告/分析体质/安排餐食/查询历史/文献解释，或是询问具体物品的用量？'])
        return result

    # 10. 兜底：低置信度 → 澄清
    result.update(intent='clarification', confidence=0.3,
                  missing_info=['问题不够明确，请说明您希望解读报告/分析体质/安排餐食/查询历史/文献解释？'])
    return result


# ============================================================
#  工具注册表 (ToolRegistry)
# ============================================================

tools = {}


def register_tool(name, description, parameters):
    """装饰器注册工具

    Args:
        name: 工具名称（全局唯一）
        description: 给 LLM 看的工具描述（必须详细说明功能、参数、返回值）
        parameters: JSON Schema 风格的参数定义
    """
    def decorator(func):
        tools[name] = {
            'name': name,
            'description': description,
            'parameters': parameters,
            'func': func,
        }
        @wraps(func)
        async def wrapper(*args, **kwargs):
            return await func(*args, **kwargs)
        wrapper.__wrapped__ = func
        return wrapper
    return decorator


def get_tool_specs():
    """返回所有工具的 JSON Schema 列表（给 LLM 的 tools 参数）"""
    return [
        {
            'type': 'function',
            'function': {
                'name': t['name'],
                'description': t['description'],
                'parameters': t['parameters'],
            }
        }
        for t in tools.values()
    ]


async def call_tool(name, arguments):
    """调用工具

    Args:
        name: 工具名称
        arguments: dict 或 JSON string

    Returns:
        {'success': True, 'result': ...}  或  {'success': False, 'error': ...}
    """
    if name not in tools:
        return {'error': f'Unknown tool: {name}', 'available': list(tools.keys())}
    func = tools[name]['func']
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except json.JSONDecodeError as e:
            return {'success': False, 'error': f'Invalid JSON arguments: {e}'}
    try:
        result = await func(**arguments)
        return {'success': True, 'result': result}
    except Exception as e:
        return {'success': False, 'error': str(e)}


# ============================================================
#  核心工具实现
# ============================================================

@register_tool(
    name="query_history",
    description="查询指定成员最近 N 天的舌诊历史记录。返回每条记录的日期、舌色、苔色、裂纹、齿痕、诊断摘要、置信度。可用于回答'我最近舌诊记录'、'历史趋势'、'查舌诊记录'等问题。",
    parameters={
        "type": "object",
        "properties": {
            "member_id": {
                "type": "integer",
                "description": "成员 ID，默认为 1"
            },
            "days": {
                "type": "integer",
                "description": "查询最近多少天内的记录，默认 30 天，建议 7-90"
            }
        },
        "required": []
    }
)
async def query_history(member_id: int = 1, days: int = 30) -> dict:
    """调用 database 模块查询历史记录"""
    from api.services import database

    records = await asyncio.to_thread(
        database.get_history_list,
        limit=100,
        member_id=member_id,
    )

    # 按 days 过滤
    cutoff = datetime.now() - timedelta(days=days)
    filtered = []
    for r in records:
        try:
            ts = datetime.strptime(r.get('created_at', ''), "%Y-%m-%d %H:%M:%S")
        except ValueError:
            continue
        if ts >= cutoff:
            entry = {'id': r.get('id'), 'date': r.get('created_at', ''),
                     'rejected': bool(r.get('rejected', 0))}
            if entry['rejected']:
                # Legacy rows may still contain confident labels and advice.
                # The tool payload itself must not revive those conclusions.
                filtered.append(entry)
                continue
            entry.update({
                'date': r.get('created_at', ''),
                'color': r.get('color_name', ''),
                'color_conf': round(r.get('color_conf', 0) or 0, 3),
                'coated': r.get('coated_name', ''),
                'coated_conf': round(r.get('coated_conf', 0) or 0, 3),
                'crack': r.get('crack_name', ''),
                'crack_conf': round(r.get('crack_conf', 0) or 0, 3),
                'indent': r.get('indent_name', ''),
                'indent_conf': round(r.get('indent_conf', 0) or 0, 3),
                'suggestion': r.get('suggestion', '')[:120] if r.get('suggestion') else '',
                'constitution': r.get('constitution', ''),
            })
            filtered.append(entry)

    return {
        'member_id': member_id,
        'days': days,
        'total_count': len(filtered),
        'usable_count': sum(not r['rejected'] for r in filtered),
        'rejected_count': sum(r['rejected'] for r in filtered),
        'records': filtered,
    }


@register_tool(
    name="analyze_tongue_from_path",
    description="对指定本地文件路径的舌照进行 AI 舌诊分析。需要图像存在且可读（JPG/PNG）。返回 4 维特征（舌色/苔色/裂纹/齿痕）、置信度、诊断摘要、体质建议。",
    parameters={
        "type": "object",
        "properties": {
            "image_path": {
                "type": "string",
                "description": "本地舌照文件的绝对路径"
            },
            "member_id": {
                "type": "integer",
                "description": "成员 ID（用于保存历史），默认 1"
            }
        },
        "required": ["image_path"]
    }
)
async def analyze_tongue_from_path(image_path: str, member_id: int = 1) -> dict:
    """调用 InferenceService 对指定路径的图片做分析"""
    if not os.path.exists(image_path):
        return {'success': False, 'error': f'文件不存在: {image_path}'}

    # 修复：原代码 `from api.services.model_manager import model_manager` +
    # `model_manager.inference.predict` 是死引用（model_manager 模块无该属性）。
    from api.services.model_manager import ModelManager
    from api.services.inference_service import InferenceService

    mm = ModelManager()  # 单例，模型权重只加载一次
    service = InferenceService(mm)

    def _sync_predict():
        with open(image_path, 'rb') as f:
            image_bytes = f.read()
        return service.predict(image_bytes)

    try:
        result = await asyncio.to_thread(_sync_predict)
    except Exception as e:
        return {'success': False, 'error': f'推理失败: {str(e)}'}

    classifications = result.classifications
    summary = {
        'request_id': result.request_id,
        'color': {
            'name': classifications.get('color').name if classifications.get('color') else '',
            'probability': round(classifications.get('color').probability, 3) if classifications.get('color') else 0,
        },
        'coated': {
            'name': classifications.get('coated').name if classifications.get('coated') else '',
            'probability': round(classifications.get('coated').probability, 3) if classifications.get('coated') else 0,
        },
        'crack': {
            'name': classifications.get('crack').name if classifications.get('crack') else '',
            'probability': round(classifications.get('crack').probability, 3) if classifications.get('crack') else 0,
        },
        'indent': {
            'name': classifications.get('indent').name if classifications.get('indent') else '',
            'probability': round(classifications.get('indent').probability, 3) if classifications.get('indent') else 0,
        },
        'diagnosis_text': result.diagnosis.text[:300] if result.diagnosis else '',
        'warnings': result.diagnosis.warnings if result.diagnosis else [],
        'rejected': result.diagnosis.rejected if result.diagnosis else False,
    }
    return summary


@register_tool(
    name="generate_trend_analysis",
    description="对历史舌诊记录（list 格式，通常由 query_history 返回）做变化趋势分析。输出趋势方向（改善/稳定/恶化）、关键变化点、可能原因与建议。适用于'我的舌象有没有变好'、'最近趋势怎么样'等问题。",
    parameters={
        "type": "object",
        "properties": {
            "history": {
                "type": "array",
                "description": "历史记录列表，每条包含 color/coated/crack/indent 字段",
                "items": {"type": "object"}
            }
        },
        "required": ["history"]
    }
)
async def generate_trend_analysis(history: list) -> dict:
    """分析舌象变化趋势（纯规则，不依赖外部模型）"""
    history = [record for record in history if not record.get('rejected')]
    if len(history) < 2:
        return {
            'trend_direction': 'unknown',
            'summary': f'仅 {len(history)} 条可用记录，无法分析趋势',
            'total_records': len(history),
            'key_changes': [],
            'suggestion': '信息不足的记录不纳入趋势；建议先完成至少 2 次可用舌诊后再做趋势分析',
        }

    sorted_records = sorted(history, key=lambda r: r.get('date', ''))
    n = len(sorted_records)

    color_seq = [r.get('color', '') for r in sorted_records]
    coated_seq = [r.get('coated', '') for r in sorted_records]
    crack_seq = [r.get('crack', '') for r in sorted_records]
    indent_seq = [r.get('indent', '') for r in sorted_records]

    pathological_color = ['深红舌', '淡白舌']
    pathological_coated = ['黄苔']
    pathological_crack = ['裂纹舌']
    pathological_indent = ['齿痕舌']

    def _improvement_score(seq, pathological, normal):
        if len(seq) < 2:
            return 0
        first_bad = seq[0] in pathological
        last_bad = seq[-1] in pathological
        first_normal = seq[0] in normal
        last_normal = seq[-1] in normal
        score = 0
        if first_bad and not last_bad:
            score += 2
        if not first_bad and last_bad:
            score -= 2
        if not first_normal and last_normal:
            score += 1
        if first_normal and not last_normal:
            score -= 1
        return score

    total_score = (
        _improvement_score(color_seq, pathological_color, ['淡红舌', '正常'])
        + _improvement_score(coated_seq, pathological_coated, ['白苔', '薄白'])
        + _improvement_score(crack_seq, pathological_crack, ['无裂纹'])
        + _improvement_score(indent_seq, pathological_indent, ['无齿痕'])
    )

    if total_score >= 2:
        trend_direction = 'improving'
    elif total_score <= -2:
        trend_direction = 'worsening'
    else:
        trend_direction = 'stable'

    # 关键变化点
    key_changes = []
    prev = {}
    for i, r in enumerate(sorted_records):
        if i == 0:
            prev = {k: r.get(k, '') for k in ['color', 'coated', 'crack', 'indent']}
            continue
        changes = []
        for k, cn in [('color', '舌色'), ('coated', '苔色'), ('crack', '裂纹'), ('indent', '齿痕')]:
            cur_v = r.get(k, '')
            if cur_v != prev.get(k, ''):
                changes.append(f'{cn} {prev.get(k, "")}→{cur_v}')
        if changes:
            key_changes.append({'date': r.get('date', ''), 'index': i, 'changes': changes})
        prev = {k: r.get(k, '') for k in ['color', 'coated', 'crack', 'indent']}

    direction_cn = {'improving': '改善', 'stable': '稳定', 'worsening': '有恶化倾向', 'unknown': '数据不足'}
    summary = f"共 {n} 次记录，舌象整体趋势：{direction_cn.get(trend_direction, trend_direction)}" if n >= 2 else f"仅 {n} 条记录"

    suggestion_map = {
        'improving': '继续保持当前生活方式，可逐步恢复正常饮食和运动，建议 1-2 周后复查。',
        'stable': '整体保持稳定，建议继续当前调理方案，2-4 周后复查观察是否出现改善。',
        'worsening': '舌象有恶化倾向，建议调整饮食结构、增加休息、避免熬夜，如持续恶化建议就诊中医师。',
        'unknown': '建议持续记录舌象后再做趋势分析。',
    }

    return {
        'trend_direction': trend_direction,
        'summary': summary,
        'key_changes': key_changes[:5],
        'total_records': n,
        'suggestion': suggestion_map.get(trend_direction, ''),
    }


@register_tool(
    name="search_knowledge",
    description="检索中文自然问题相关的舌象/中医资料。返回相关原文、书目、原始链接、资料范围与研究限制。关键词相关不等于医学证据，不能据此诊断或声称疗效。",
    parameters={
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "搜索关键词"
            },
            "top_k": {
                "type": "integer",
                "description": "最多返回几条，默认 5",
                "minimum": 1,
                "maximum": 10
            }
        },
        "required": ["query"]
    }
)
async def search_knowledge(query: str, top_k: int = 5) -> list:
    """调用知识库搜索"""
    from api.services.knowledge_base import kb

    return await asyncio.to_thread(kb.retrieve, query, top_k)


def _filter_relevant_sources(sources: list, user_message: str) -> list:
    """过滤检索结果，只保留与问题主题相关的来源。

    关键修复：避免无关古方（如体质相关古籍）混入现代营养问题的回答。
    判断依据：
    1. 来源的 matched_terms 与问题主题有重叠
    2. 来源的 excerpt/title 与问题关键词有重叠
    3. 现代营养问题（蛋白粉等）只保留同样涉及现代营养的来源
    """
    if not sources:
        return []
    msg = user_message or ''
    # 现代营养问题：只保留同样涉及现代营养的来源
    if _is_modern_topic(msg):
        filtered = []
        for s in sources:
            text = (s.get('title', '') + s.get('excerpt', '') + s.get('tags', ''))
            if _is_modern_topic(text):
                filtered.append(s)
        return filtered[:2]
    # 一般问题：保留 matched_terms 非空或 excerpt 含问题关键词的来源
    msg_terms = set(re.findall(r'[\u3400-\u9fff]{2,}', msg))
    filtered = []
    for s in sources:
        matched = s.get('matched_terms') or []
        excerpt = s.get('excerpt', '') or ''
        title = s.get('title', '') or ''
        if matched:
            filtered.append(s)
            continue
        if msg_terms and any(t in excerpt or t in title for t in msg_terms):
            filtered.append(s)
    return filtered[:2]


@register_tool(
    name="generate_health_plan",
    description="根据用户基本资料和最近一次诊断结果，生成一份为期 N 天的健康调理计划。输出每日饮食建议、作息建议、运动建议、中医调理方法，并附带知识来源。可指定目标日期、餐次和用户限制。",
    parameters={
        "type": "object",
        "properties": {
            "profile": {
                "type": "object",
                "description": "用户基本信息，可选字段: name, age, gender, health_focus, diagnosis(诊断结果 dict)",
                "items": {"type": "object"}
            },
            "days": {
                "type": "integer",
                "description": "计划持续天数，默认 1（单日）",
                "minimum": 1,
                "maximum": 30
            },
            "target_date": {
                "type": "string",
                "description": "目标日期 ISO 格式 YYYY-MM-DD，可选"
            },
            "requested_sections": {
                "type": "array",
                "description": "请求的餐次：breakfast/lunch/dinner",
                "items": {"type": "string"}
            },
            "user_constraints": {
                "type": "array",
                "description": "用户已声明的限制/偏好",
                "items": {"type": "string"}
            },
            "user_message": {
                "type": "string",
                "description": "用户原始问题，用于按需检索"
            }
        },
        "required": ["profile"]
    }
)
async def generate_health_plan(
    profile: dict,
    days: int = 1,
    target_date: str = None,
    requested_sections: list = None,
    user_constraints: list = None,
    user_message: str = '',
) -> dict:
    """生成健康调理计划（规则引擎 + 知识库片段支撑）

    改造点：
    - 单日计划只生成 1 天，不固定 7 天
    - 接收 user_message 用于按需检索（不固定搜索"体质、饮食调理、舌诊"）
    - 接收 target_date/requested_sections/user_constraints 保留用户意图
    - 返回结构化数据，由 _synthesize 决定如何呈现
    """
    diagnosis = normalize_diagnosis(profile.get('diagnosis') or {})
    if diagnosis.get('rejected'):
        return {
            'rejected': True,
            'reason': '本次选用的舌诊报告信息不足，无法据此生成个体调理计划。请重新拍摄清晰舌照后再咨询。',
            'inferred_constitution': '待进一步确认',
            'daily_plan': [],
            'sources': [],
        }
    color = diagnosis.get('color', {}).get('name', '') if isinstance(diagnosis, dict) else ''
    coated = diagnosis.get('coated', {}).get('name', '') if isinstance(diagnosis, dict) else ''
    crack = diagnosis.get('crack', {}).get('name', '') if isinstance(diagnosis, dict) else ''
    indent = diagnosis.get('indent', {}).get('name', '') if isinstance(diagnosis, dict) else ''
    constitution = profile.get('constitution', '')

    inferred_constitution = constitution_type(diagnosis)

    plan_templates = {
        '脾虚湿困': {
            'diet': [
                '多吃健脾祛湿食物：山药、薏米、芡实、茯苓、陈皮',
                '避免生冷油腻、甜腻食物，少喝冰饮',
                '食疗方：四神汤（山药+薏米+芡实+茯苓炖排骨）',
            ],
            'lifestyle': [
                '保证 23 点前入睡，避免熬夜伤脾',
                '避免长期久坐，每天至少活动 30 分钟',
                '注意腹部保暖，不要让空调直吹腰腹',
            ],
            'exercise': [
                '八段锦每日 1 次，重点练习"调理脾胃须单举"',
                '快走或慢跑 30 分钟，微微出汗即可',
                '饭后摩腹 10 分钟，顺时针方向',
            ],
            'tcm': [
                '艾灸足三里、中脘、关元，每次 15-20 分钟',
                '可服用参苓白术散或归脾丸（需医师指导）',
                '陈皮普洱茶代茶饮，每日 1-2 杯',
            ],
        },
        '气虚证': {
            'diet': [
                '多食补气食物：黄芪、党参、红枣、桂圆、鸡肉',
                '饮食规律，细嚼慢咽，避免过饱',
                '黄芪炖鸡、红枣小米粥为推荐食疗',
            ],
            'lifestyle': [
                '避免过度劳累，注意劳逸结合',
                '保证 7-8 小时充足睡眠',
                '避免长时间连续工作，每 1 小时休息 10 分钟',
            ],
            'exercise': [
                '太极拳或八段锦，动作柔缓为宜',
                '每日散步 30-45 分钟',
                '避免剧烈运动和大汗淋漓',
            ],
            'tcm': [
                '艾灸气海、关元、足三里',
                '黄芪 15g + 红枣 5 枚代茶饮',
                '可考虑补中益气丸（需医师指导）',
            ],
        },
        '阴虚火旺': {
            'diet': [
                '多食滋阴食物：银耳、百合、枸杞、鸭肉、莲藕',
                '避免辛辣刺激、油炸烧烤',
                '银耳莲子羹、百合粥为推荐食疗',
            ],
            'lifestyle': [
                '避免熬夜（尤其 23-3 点），保护阴液',
                '保持情绪平和，避免急躁易怒',
                '居室保持适度湿度，避免干燥',
            ],
            'exercise': [
                '选择八段锦"五劳七伤往后瞧"和"两手托天理三焦"',
                '游泳或瑜伽，避免剧烈运动伤阴',
                '每日静坐冥想 10 分钟',
            ],
            'tcm': [
                '枸杞 + 桑葚 + 麦冬代茶饮',
                '可考虑六味地黄丸或知柏地黄丸（需医师指导）',
                '晚上 11 点前入睡以养阴',
            ],
        },
        '湿热证': {
            'diet': [
                '清淡饮食，多食利湿清热食物：绿豆、冬瓜、苦瓜',
                '避免辛辣、油腻、烟酒',
                '绿豆汤、冬瓜排骨汤为推荐食疗',
            ],
            'lifestyle': [
                '保持室内通风干燥，避免潮湿环境',
                '避免久坐，每日适度运动出汗排湿',
                '不熬夜，保证肝胆排毒时间',
            ],
            'exercise': [
                '跑步、快走或有氧操 45 分钟以上',
                '配合八段锦"调理脾胃须单举"',
                '出汗后及时擦干换衣，避免湿气入侵',
            ],
            'tcm': [
                '茵陈蒿 + 茯苓 + 薏米代茶饮',
                '可考虑龙胆泻肝丸或二妙丸（需医师指导）',
                '拔罐祛湿（每周 1-2 次）',
            ],
        },
        '血虚证': {
            'diet': [
                '多食补血食物：红枣、桂圆、枸杞、黑芝麻、动物肝脏',
                '含铁食物 + 维生素 C（如红枣+橙子）促进吸收',
                '当归生姜羊肉汤为经典食疗方',
            ],
            'lifestyle': [
                '避免久视伤血，每用眼 1 小时远眺休息',
                '保证充足睡眠，避免熬夜耗血',
                '女性注意经期保暖和营养补充',
            ],
            'exercise': [
                '八段锦和太极拳，动作柔和为宜',
                '每日散步 30 分钟，避免剧烈运动',
                '经期暂停运动，注意休息',
            ],
            'tcm': [
                '红枣 + 当归 + 黄芪代茶饮',
                '可考虑四物汤或乌鸡白凤丸（需医师指导）',
                '艾灸血海、三阴交',
            ],
        },
    }

    default_template = {
        'diet': [
            '饮食规律，清淡均衡，多吃蔬菜水果',
            '避免暴饮暴食，少盐少糖少油',
            '每日饮水 1500-2000ml',
        ],
        'lifestyle': [
            '保证每天 7-8 小时睡眠，23 点前入睡',
            '避免久坐，每小时起身活动 5 分钟',
            '保持心情舒畅，避免长期焦虑紧张',
        ],
        'exercise': [
            '每天 30 分钟中等强度运动（快走、慢跑、太极）',
            '每周至少 3 次出汗运动',
            '配合八段锦或五禽戏调养气血',
        ],
        'tcm': [
            '根据自身舌象特征选择合适的代茶饮（可咨询中医师）',
            '定期复查舌象，追踪变化',
            '每年 1-2 次中医体质辨识',
        ],
    }

    template_name = {'湿热': '湿热证', '血虚': '血虚证', '气虚': '脾虚湿困'}.get(
        advice_key(inferred_constitution), advice_key(inferred_constitution))
    template = plan_templates.get(template_name, default_template)

    # 知识库支撑（只用原问题查询，不合并体质查询，避免无关古方出现）
    # 关键修复：原代码把原问题与体质分别查询后合并，导致无关古方混入
    source_results = []
    try:
        if user_message:
            raw_results = await search_knowledge(user_message, 3)
            # 过滤：只保留与问题主题相关的来源，不靠古籍补位
            source_results = _filter_relevant_sources(raw_results, user_message)
        else:
            source_results = []
    except Exception:
        source_results = []

    daily_plan = []
    for day in range(1, days + 1):
        daily_plan.append({
            'day': day,
            'diet': template['diet'],
            'lifestyle': template['lifestyle'],
            'exercise': template['exercise'],
            'tcm': template['tcm'],
        })

    return {
        'inferred_constitution': inferred_constitution,
        'source_diagnosis': {'color': color, 'coated': coated, 'crack': crack, 'indent': indent},
        'days': days,
        'target_date': target_date,
        'requested_sections': requested_sections or ['breakfast', 'lunch', 'dinner'],
        'user_constraints': user_constraints or [],
        'user_message': user_message,
        'daily_plan': daily_plan,
        'sources': source_results,
    }


def _infer_constitution(color: str, coated: str, crack: str, indent: str) -> str:
    return constitution_from_features(color, coated, crack, indent)


# ============================================================
#  ToolCallingAgent — ReAct 风格编排器
# ============================================================


def sanitize_member_scope(context: dict) -> dict:
    """LLM agent 权限域（P3）：把 member_id 限制在当前账号成员范围内。

    chat 路由把服务端算好的 _account_member_ids 放进 context；
    客户端传来的 member_id 不在范围内时强制回退到本账号第一个成员，
    防止对 AI 问诊说一句"看看别人的报告"就越权。
    """
    allowed = context.get("_account_member_ids", [])
    if allowed:
        if context.get("member_id") not in allowed:
            context["member_id"] = allowed[0]
    else:
        context.pop("member_id", None)
        context.pop("member", None)
        context.pop("diagnosis", None)
    return context


DISCLAIMER = "本建议由 AI 生成，仅供参考，不构成医疗诊断，如有不适请及时就医"


def _reference_lines(source):
    """Keep an extract separate from bibliographic citation and evidence limits."""
    title = source.get('title', '')
    lines = [f"  · 《{title}》【来源：《{title}》】"]
    lines.append('    原文摘录：' + (source.get('excerpt') or '仅元数据匹配，暂无相关正文片段。'))
    if source.get('citation'):
        lines.append('    书目引用：' + source['citation'])
    if source.get('source_url'):
        lines.append('    原始链接：' + source['source_url'])
    lines.append('    资料范围：' + source.get('evidence_scope', '范围未标注'))
    lines.append('    研究限制：' + source.get('limitations', '限制未标注'))
    return lines


class ToolCallingAgent:
    """ReAct 风格 Agent：思考 → 选工具 → 执行 → 再思考 → 输出"""

    INTENT_TO_TOOLS = {
        'history_query': ['query_history'],
        'trend_analysis': ['query_history', 'generate_trend_analysis'],
        'health_advice': ['generate_health_plan'],
        'report_explanation': ['query_history', 'generate_health_plan'],
        'constitution_assessment': ['query_history', 'generate_health_plan'],
        'meal_plan': ['generate_health_plan'],
        'multi_day_plan': ['generate_health_plan'],
        # general_advice 不再无条件调用 generate_health_plan：
        # 避免"推荐/建议"类问题被体质模板接管，由 _synthesize_general_advice 直接回答
        'general_advice': [],
        # specific_question 不调用任何计划工具：
        # 围绕具体对象回答，不输出体质模板/古方
        'specific_question': [],
        'knowledge': ['search_knowledge'],
        'literature_question': ['search_knowledge'],
        'capability_question': [],
        'clarification': [],
        'full_check': ['query_history', 'generate_trend_analysis', 'generate_health_plan'],
        'indent_specific': ['query_history', 'generate_trend_analysis', 'generate_health_plan'],
    }

    INTENT_KEYWORDS = {
        'history_query': ['历史', '记录', '查一下', '查舌诊', '之前', '上次', '以前'],
        'trend_analysis': ['趋势', '变化', '有没有变好', '有没有恶化', '变化趋势', '走势', '对比'],
        # 把"什么体质/什么舌象"放在 health_advice 前面，且优先级最高（避免被 knowledge 的"是什么"抢走）
        'health_advice': ['什么体质', '什么舌象', '辨证', '建议', '调理', '吃什么', '怎么办', '健康', '养生', '应该', '推荐'],
        'knowledge': ['什么意思', '怎么看', '中医说', '文献', '书上说', '资料'],
        'full_check': ['全面', '综合', '检查一下我的舌象', '完整分析', '从头到尾'],
    }

    async def run(self, user_message: str, context: dict = None, max_steps: int = 5,
                  history: list = None) -> dict:
        context = dict(context or {})
        context = sanitize_member_scope(context)
        # 第一阶段：结构化意图解析
        intent_info = parse_intent(user_message, context)
        context['_intent'] = intent_info
        context['_history'] = list(history or [])

        intent = intent_info['intent']
        # 兼容旧测试：no_members 检测
        if not context.get('_account_member_ids') and intent not in (
                'knowledge', 'literature_question', 'capability_question', 'clarification',
                'specific_question'):
            return {'intent': 'no_members', 'tool_chain': [], 'tool_results': [],
                    'summary': '请先在家庭管理中添加成员，再查询舌诊历史或获取个人建议。'}
        if intent in ('knowledge', 'literature_question'):
            context['search_query'] = user_message
        tool_chain = list(self.INTENT_TO_TOOLS.get(intent, []))
        if not tool_chain and intent not in ('capability_question', 'clarification',
                                              'specific_question', 'general_advice'):
            # 旧兜底：未识别意图且有诊断时回退到 health_advice
            if context.get('diagnosis'):
                tool_chain = list(self.INTENT_TO_TOOLS['health_advice'])
                intent = 'health_advice'
            else:
                tool_chain = list(self.INTENT_TO_TOOLS['health_advice'])
                intent = 'health_advice'

        tool_results = []
        prev_results = []
        for tool_name in tool_chain[:max_steps]:
            args = self._build_args(tool_name, context, prev_results)
            result = await call_tool(tool_name, args)
            tool_results.append({'tool': tool_name, 'args': args, 'result': result})
            prev_results.append({'tool': tool_name, 'result': result})

        summary = self._synthesize(user_message, tool_results, context)
        return {'intent': intent, 'tool_chain': tool_chain, 'tool_results': tool_results,
                'summary': summary, 'intent_info': intent_info}

    async def _identify_intent(self, user_message: str, context: dict) -> str:
        """旧接口保留：返回字符串意图。新代码请用 parse_intent。"""
        info = parse_intent(user_message, context)
        return info['intent']

    @staticmethod
    def _build_args(tool_name: str, context: dict, prev_results: list) -> dict:
        args = {}
        intent_info = context.get('_intent') or {}
        if tool_name == 'query_history':
            args['member_id'] = context['member_id']
            args['days'] = context.get('history_days', 30)

        elif tool_name == 'analyze_tongue_from_path':
            args['image_path'] = context.get('image_path', '')
            args['member_id'] = context['member_id']

        elif tool_name == 'generate_trend_analysis':
            history = []
            for r in prev_results:
                if r['tool'] == 'query_history' and r['result'].get('success'):
                    history = r['result']['result'].get('records', [])
                    break
            args['history'] = history

        elif tool_name == 'search_knowledge':
            query = context.get('search_query', '')
            if not query and context.get('diagnosis'):
                diag = context['diagnosis']
                parts = []
                for k in ['color', 'coated', 'crack', 'indent']:
                    name = diag.get(k, {}).get('name', '')
                    if name:
                        parts.append(name)
                query = ' '.join(parts)
            args['query'] = query or '舌诊 调理'
            args['top_k'] = 5

        elif tool_name == 'generate_health_plan':
            member = context.get('member') or {}
            profile = {
                'name': member.get('name', ''),
                'age': member.get('age', ''),
                'gender': member.get('gender', ''),
                'health_focus': member.get('health_focus', ''),
                'diagnosis': context.get('diagnosis', {}),
                'constitution': '',
            }
            if context.get('diagnosis') and isinstance(context['diagnosis'], dict):
                hr = context['diagnosis'].get('health_report') or {}
                if isinstance(hr, dict):
                    c = hr.get('constitution', {})
                    if isinstance(c, dict):
                        profile['constitution'] = c.get('type', '')
                    elif isinstance(c, str):
                        profile['constitution'] = c
            args['profile'] = profile
            # 第三阶段：使用意图解析结果，不固定 days=7
            args['days'] = intent_info.get('requested_days', 1) or 1
            args['target_date'] = intent_info.get('target_date')
            args['requested_sections'] = intent_info.get('requested_sections')
            args['user_constraints'] = intent_info.get('user_constraints')
            args['user_message'] = intent_info.get('raw_message', '')

        return args

    @staticmethod
    def _synthesize(user_message: str, tool_results: list, context: dict) -> str:
        """统一回答层：根据意图解析结果生成不同风格的回答。

        第三阶段：工具返回数据，回答层完成任务
        第五阶段：统一回复结构（直接回答→必要理由→按需来源）
        - 不固定"我已经帮您处理了这个问题"开场
        - 不固定追加免责声明（仅健康建议时追加）
        - 模型身份问题不附医疗免责声明
        """
        intent_info = context.get('_intent') or parse_intent(user_message, context)
        intent = intent_info.get('intent', 'general_advice')
        history = context.get('_history') or []

        # 1. 功能说明：不附免责声明
        if intent == 'capability_question':
            return _synthesize_capability(user_message)

        # 2. 澄清：不附免责声明
        if intent == 'clarification':
            return _synthesize_clarification(intent_info, context)

        # 3. 文献解释：附"需核对原文"，不附医疗免责声明
        if intent in ('literature_question', 'knowledge'):
            return _synthesize_literature(user_message, tool_results, history)

        # 4. 历史查询
        if intent == 'history_query':
            return _synthesize_history(user_message, tool_results, context)

        # 5. 趋势分析
        if intent == 'trend_analysis':
            return _synthesize_trend(user_message, tool_results, context)

        # 6. 报告解读
        if intent == 'report_explanation':
            return _synthesize_report(user_message, tool_results, context, intent_info)

        # 7. 体质分析
        if intent == 'constitution_assessment':
            return _synthesize_constitution(user_message, tool_results, context, intent_info)

        diagnosis = context.get('diagnosis') or {}
        if diagnosis.get('rejected') and intent in (
            'meal_plan', 'multi_day_plan', 'health_advice', 'full_check',
            'indent_specific', 'general_advice',
        ):
            return '本次选用的舌诊报告信息不足，无法据此提供个体调理建议。请重新拍摄清晰舌照后再咨询。'

        # 8. 单日餐食
        if intent == 'meal_plan':
            return _synthesize_meal_plan(user_message, tool_results, context, intent_info)

        # 9. 多日计划
        if intent == 'multi_day_plan':
            return _synthesize_multi_day_plan(user_message, tool_results, context, intent_info)

        # 9.5 具体物品问题：不输出体质模板/古方，围绕具体对象回答
        if intent == 'specific_question':
            return _synthesize_specific_question(user_message, tool_results, context, intent_info)

        # 10. 一般建议（兜底）
        return _synthesize_general_advice(user_message, tool_results, context, intent_info)


# ============================================================
#  分意图回答合成（第三/五阶段）
# ============================================================

def _format_sources(sources: list, max_count: int = 2) -> str:
    """格式化来源引用：默认最多 2 条，保留书名、分册、片段ID和位置。"""
    if not sources:
        return ''
    lines = []
    for src in sources[:max_count]:
        title = src.get('title', '')
        if not title:
            continue
        line = f"· 《{title}》【来源：《{title}》】"
        excerpt = src.get('excerpt', '')
        if excerpt:
            line += f"：{excerpt[:80]}"
        lines.append(line)
    return '\n'.join(lines)


def _get_plan_from_results(tool_results: list) -> dict | None:
    for tr in tool_results:
        if tr['tool'] == 'generate_health_plan' and tr['result'].get('success'):
            return tr['result']['result']
    return None


def _get_history_from_results(tool_results: list) -> dict | None:
    for tr in tool_results:
        if tr['tool'] == 'query_history' and tr['result'].get('success'):
            return tr['result']['result']
    return None


def _get_trend_from_results(tool_results: list) -> dict | None:
    for tr in tool_results:
        if tr['tool'] == 'generate_trend_analysis' and tr['result'].get('success'):
            return tr['result']['result']
    return None


def _get_knowledge_from_results(tool_results: list) -> list | None:
    for tr in tool_results:
        if tr['tool'] == 'search_knowledge' and tr['result'].get('success'):
            return tr['result']['result']
    return None


def _synthesize_capability(user_message: str) -> str:
    """功能说明：模型身份问题不附医疗免责声明。"""
    return (
        "您好！我是「舌望家康」中医舌诊 AI 助手，专注于舌象分析、中医体质辨识与健康建议。\n\n"
        "📌 我可以帮您：\n"
        "  · 解读舌诊报告（'解释下我的报告'）\n"
        "  · 分析体质（'我是什么体质'）\n"
        "  · 安排餐食（'明天吃什么' / '今天晚餐吃什么'）\n"
        "  · 多日调理计划（'七天计划' / '一周调理'）\n"
        "  · 查询历史记录与趋势（'查历史' / '有没有变好'）\n"
        "  · 文献解释（'黄帝内经怎么说舌诊'）\n\n"
        "💡 提示：先上传舌照完成 AI 分析，再提问能获得更个性化的回答。"
    )


def _synthesize_clarification(intent_info: dict, context: dict) -> str:
    """澄清：低置信度或缺少上下文时询问方向，不附免责声明。"""
    missing = intent_info.get('missing_info') or []
    msg = intent_info.get('raw_message', '')
    lines = []
    if msg:
        lines.append(f"您的问题「{msg}」我还没完全理解。")
    else:
        lines.append("您的问题我还没完全理解。")
    if missing:
        for m in missing:
            lines.append(f"· {m}")
    lines.append("")
    lines.append("请告诉我您希望：")
    lines.append("  · 解读舌诊报告（例：'解释下我的报告'）")
    lines.append("  · 分析体质（例：'我是什么体质'）")
    lines.append("  · 安排餐食（例：'明天吃什么' / '今天晚餐吃什么'）")
    lines.append("  · 查询历史或趋势（例：'查历史' / '有没有变好'）")
    lines.append("  · 文献解释（例：'黄帝内经怎么说舌诊'）")
    return "\n".join(lines)


def _synthesize_literature(user_message: str, tool_results: list, history: list) -> str:
    """文献解释：附"需核对原文"，不附医疗免责声明。"""
    items = _get_knowledge_from_results(tool_results)
    if not items:
        return ("知识库中暂无与当前问题直接相关的文献，请补充主题或导入相关资料。\n\n"
                "💡 您可以尝试更具体的文献名称或主题，如'舌诊 文献'、'黄帝内经 舌诊'。")
    lines = [f"📚 关于「{user_message}」，知识库中检索到以下相关资料（需核对原始文献）：", ""]
    for item in items[:2]:
        title = item.get('title', '')
        lines.append(f"· 《{title}》【来源：《{title}》】")
        excerpt = item.get('excerpt', '')
        if excerpt:
            lines.append(f"  原文摘录：{excerpt[:200]}")
        if item.get('citation'):
            lines.append(f"  书目引用：{item['citation']}")
        if item.get('source_url'):
            lines.append(f"  原始链接：{item['source_url']}")
        if item.get('evidence_scope'):
            lines.append(f"  资料范围：{item['evidence_scope']}")
        if item.get('limitations'):
            lines.append(f"  研究限制：{item['limitations']}")
        lines.append("")
    lines.append("关键词或标签命中不代表医学证据；研究结果不能直接用于个人诊断或治疗。")
    return "\n".join(lines)


def _synthesize_history(user_message: str, tool_results: list, context: dict) -> str:
    """历史查询。"""
    hist = _get_history_from_results(tool_results)
    if not hist:
        return "暂未查询到您的舌诊历史记录，建议先上传舌照完成 AI 分析。"
    days = hist.get('days', 30)
    total = hist.get('total_count', 0)
    records = hist.get('records', [])
    if total == 0:
        return f"您最近 {days} 天内暂无舌诊记录。建议先上传舌照完成 AI 分析后再查询。"
    lines = [f"📋 您最近 {days} 天共有 {total} 次舌诊记录：", ""]
    for r in records[:5]:
        if r.get('rejected'):
            lines.append(f"· {r.get('date', '')}：信息不足，未形成可参考结论；未纳入变化趋势。")
            continue
        feat_parts = [x for x in [r.get('color', ''), r.get('coated', ''),
                                  r.get('crack', ''), r.get('indent', '')] if x]
        date_str = r.get('date', '')
        constitution = r.get('constitution', '')
        line = f"· {date_str}：{'，'.join(feat_parts)}"
        if constitution:
            line += f"（{constitution}）"
        lines.append(line)
    if total > 5:
        lines.append(f"\n（共 {total} 条，此处展示最近 5 条）")
    if hist.get('rejected_count'):
        lines.append(f"\n其中 {hist['rejected_count']} 次信息不足，不用于体质判断或变化趋势。")
    lines.append("")
    lines.append("💡 如需查看趋势，可问'有没有变好'；如需详细建议，可问'明天吃什么'。")
    lines.append(f"\n⚠️ {DISCLAIMER}")
    return "\n".join(lines)


def _synthesize_trend(user_message: str, tool_results: list, context: dict) -> str:
    """趋势分析。"""
    trend = _get_trend_from_results(tool_results)
    hist = _get_history_from_results(tool_results)
    if not trend:
        if hist and hist.get('total_count', 0) < 2:
            return (f"您目前只有 {hist.get('total_count', 0)} 次舌诊记录，"
                    "无法分析趋势。建议至少完成 2 次舌诊后再查询变化趋势。")
        return "暂未查询到足够的历史记录来分析趋势。建议先完成至少 2 次舌诊。"
    d = trend.get('trend_direction', 'unknown')
    direction_cn = {
        'improving': '📈 舌象整体呈**改善**趋势',
        'stable': '➡️ 舌象整体保持**稳定**',
        'worsening': '📉 舌象有**恶化**倾向',
        'unknown': '❓ 数据不足',
    }[d]
    lines = [direction_cn, ""]
    summary = trend.get('summary', '')
    if summary:
        lines.append(summary)
    key_changes = trend.get('key_changes', [])
    if key_changes:
        lines.append("\n关键变化点：")
        for kc in key_changes[:3]:
            changes = kc.get('changes', [])
            if changes:
                lines.append(f"· {kc.get('date', '')}：{'，'.join(changes)}")
    suggestion = trend.get('suggestion', '')
    if suggestion:
        lines.append(f"\n💡 {suggestion}")
    lines.append(f"\n⚠️ {DISCLAIMER}")
    return "\n".join(lines)


def _synthesize_report(user_message: str, tool_results: list, context: dict,
                       intent_info: dict) -> str:
    """报告解读：说明使用哪份报告，解读特征，区分观察与倾向。"""
    diagnosis = context.get('diagnosis')
    if not diagnosis or not isinstance(diagnosis, dict):
        return ("未找到您的舌诊报告。请先上传舌照完成 AI 分析，"
                "或刷新页面后再次提问（系统会自动读取您最近的报告）。")
    # 区分拒诊报告
    rejected = diagnosis.get('rejected', False)
    if rejected:
        return ("本次选用的舌诊报告被标记为拒诊（图像质量不达标或特征不明确），"
                "建议重新上传清晰舌照后再解读。")
    # 提取特征
    color = diagnosis.get('color', {}).get('name', '未知') if isinstance(diagnosis.get('color'), dict) else '未知'
    coated = diagnosis.get('coated', {}).get('name', '未知') if isinstance(diagnosis.get('coated'), dict) else '未知'
    crack = diagnosis.get('crack', {}).get('name', '未知') if isinstance(diagnosis.get('crack'), dict) else '未知'
    indent = diagnosis.get('indent', {}).get('name', '未知') if isinstance(diagnosis.get('indent'), dict) else '未知'
    suggestion = diagnosis.get('suggestion', '') or ''
    constitution = constitution_type(diagnosis)
    history_id = diagnosis.get('history_id')

    lines = []
    if history_id:
        lines.append(f"📋 基于您的舌诊报告（编号 #{history_id}）解读：")
    else:
        lines.append("📋 基于当前舌诊报告解读：")
    lines.append("")
    # 体质输出分层：图像模型观察到的特征 / 规则提供的推断倾向 / 依据不足
    lines.append("🔍 【图像观察特征】")
    lines.append(f"  · 舌色：{color}")
    lines.append(f"  · 苔色：{coated}")
    lines.append(f"  · 裂纹：{crack}")
    lines.append(f"  · 齿痕：{indent}")
    lines.append("")
    lines.append("🧬 【规则推断倾向】")
    lines.append(f"  · 综合体质：{constitution}")
    if suggestion:
        lines.append(f"  · 诊断依据：{suggestion[:200]}")
    lines.append("")
    # 依据不足说明
    if constitution == '待进一步确认':
        lines.append("⚠️ 当前特征组合不足以明确推断体质，建议结合更多体征或咨询专业中医师。")
        lines.append("")
    # 简短引导
    lines.append("💡 如需进一步了解，可问：'我是什么体质' / '明天吃什么' / '七天调理计划'。")
    lines.append(f"\n⚠️ {DISCLAIMER}")
    return "\n".join(lines)


def _synthesize_constitution(user_message: str, tool_results: list, context: dict,
                             intent_info: dict) -> str:
    """体质分析：说明使用哪份报告，区分观察与倾向。"""
    diagnosis = context.get('diagnosis')
    if not diagnosis or not isinstance(diagnosis, dict):
        return ("未找到您的舌诊报告，无法分析体质。请先上传舌照完成 AI 分析，"
                "或刷新页面后再次提问。")
    rejected = diagnosis.get('rejected', False)
    if rejected:
        return "本次选用的舌诊报告被标记为拒诊，无法据此分析体质。建议重新上传清晰舌照。"
    color = diagnosis.get('color', {}).get('name', '未知') if isinstance(diagnosis.get('color'), dict) else '未知'
    coated = diagnosis.get('coated', {}).get('name', '未知') if isinstance(diagnosis.get('coated'), dict) else '未知'
    crack = diagnosis.get('crack', {}).get('name', '未知') if isinstance(diagnosis.get('crack'), dict) else '未知'
    indent = diagnosis.get('indent', {}).get('name', '未知') if isinstance(diagnosis.get('indent'), dict) else '未知'
    constitution = constitution_type(diagnosis)
    history_id = diagnosis.get('history_id')

    lines = []
    if history_id:
        lines.append(f"🧬 基于您的舌诊报告（编号 #{history_id}）分析体质：")
    else:
        lines.append("🧬 基于当前舌诊报告分析体质：")
    lines.append("")
    # 体质输出分层
    lines.append("🔍 【图像观察特征】")
    lines.append(f"  · 舌色：{color}；苔色：{coated}；裂纹：{crack}；齿痕：{indent}")
    lines.append("")
    lines.append("🧬 【规则推断倾向】")
    lines.append(f"  · 综合体质：{constitution}")
    lines.append("")
    if constitution == '待进一步确认':
        lines.append("⚠️ 当前特征组合不足以明确推断体质，建议：")
        lines.append("  1. 重新上传更清晰的舌照")
        lines.append("  2. 结合更多体征咨询专业中医师")
        lines.append("")
    lines.append("💡 如需饮食/作息/运动等详细建议，可继续问我（例：'适合吃什么'/'忌口什么'）。")
    lines.append(f"\n⚠️ {DISCLAIMER}")
    return "\n".join(lines)


def _synthesize_meal_plan(user_message: str, tool_results: list, context: dict,
                          intent_info: dict) -> str:
    """单日餐食：围绕目标日期回答，给出早中晚餐具体安排。"""
    plan = _get_plan_from_results(tool_results)
    if not plan:
        return "暂未获取到您的舌诊数据，无法生成餐食建议。建议先上传舌照完成 AI 分析。"
    constitution = plan.get('inferred_constitution', '未识别')
    target_date = plan.get('target_date') or intent_info.get('target_date')
    sections = plan.get('requested_sections') or ['breakfast', 'lunch', 'dinner']
    constraints = plan.get('user_constraints') or []
    daily_plan = plan.get('daily_plan', [])
    if not daily_plan:
        return "暂未生成餐食计划，请稍后重试。"
    today = daily_plan[0]
    diet = today.get('diet', [])

    date_label = f"{target_date} " if target_date else ""
    lines = [f"🍽️ {date_label}基于您的体质（{constitution}），今日餐食建议：", ""]

    # 按餐次给出具体安排
    if 'breakfast' in sections:
        lines.append("🌅 早餐：")
        lines.append(f"  · {diet[0] if len(diet) > 0 else '清淡温热粥品'}")
        lines.append(f"  · 配一杯温水或红枣茶")
        lines.append("")
    if 'lunch' in sections:
        lines.append("☀️ 午餐：")
        lines.append(f"  · {diet[1] if len(diet) > 1 else (diet[0] if diet else '均衡主食+蔬菜+适量蛋白')}")
        lines.append(f"  · 七八分饱，细嚼慢咽")
        lines.append("")
    if 'dinner' in sections:
        lines.append("🌙 晚餐：")
        lines.append(f"  · {diet[2] if len(diet) > 2 else (diet[0] if diet else '清淡少量，避免油腻')}")
        lines.append(f"  · 19 点前用完，饭后散步 15 分钟")
        lines.append("")

    # 用户限制保留
    if constraints:
        lines.append("📌 您的限制：")
        for c in constraints:
            lines.append(f"  · {c}")
        lines.append("")

    # 按需来源（最多 2 条）
    sources = plan.get('sources') or []
    src_text = _format_sources(sources, max_count=2)
    if src_text:
        lines.append("📚 相关资料：")
        lines.append(src_text)
        lines.append("")

    lines.append(f"⚠️ {DISCLAIMER}")
    return "\n".join(lines)


def _synthesize_multi_day_plan(user_message: str, tool_results: list, context: dict,
                               intent_info: dict) -> str:
    """多日计划：列出每日要点，不重复堆砌同一模板。"""
    plan = _get_plan_from_results(tool_results)
    if not plan:
        return "暂未获取到您的舌诊数据，无法生成多日计划。建议先上传舌照完成 AI 分析。"
    constitution = plan.get('inferred_constitution', '未识别')
    days = plan.get('days', 7)
    target_date = plan.get('target_date')
    constraints = plan.get('user_constraints') or []
    daily_plan = plan.get('daily_plan', [])
    if not daily_plan:
        return "暂未生成多日计划，请稍后重试。"

    date_label = f"从 {target_date} 起 " if target_date else ""
    lines = [f"📅 {date_label}为您制定 **{days} 天调理计划**（基于体质：{constitution}）：", ""]

    for day_data in daily_plan:
        day = day_data.get('day', 0)
        diet = day_data.get('diet', [])
        lifestyle = day_data.get('lifestyle', [])
        exercise = day_data.get('exercise', [])
        lines.append(f"【第 {day} 天】")
        lines.append(f"  · 饮食：{diet[0] if diet else '清淡均衡'}")
        lines.append(f"  · 作息：{lifestyle[0] if lifestyle else '23 点前入睡'}")
        lines.append(f"  · 运动：{exercise[0] if exercise else '30 分钟中等强度'}")
        lines.append("")

    if constraints:
        lines.append("📌 您的限制：")
        for c in constraints:
            lines.append(f"  · {c}")
        lines.append("")

    sources = plan.get('sources') or []
    src_text = _format_sources(sources, max_count=2)
    if src_text:
        lines.append("📚 相关资料：")
        lines.append(src_text)
        lines.append("")

    lines.append(f"⚠️ {DISCLAIMER}")
    return "\n".join(lines)


def _synthesize_specific_question(user_message: str, tool_results: list, context: dict,
                                   intent_info: dict) -> str:
    """具体物品问题：围绕具体对象回答，不输出体质模板/古方/三大块。

    关键约束：
    - 不调用 generate_health_plan（INTENT_TO_TOOLS 已置空）
    - 不输出"饮食/作息/运动"三大块模板
    - 不附体质推断
    - 引导用户咨询专业医师或营养师，不凭空给剂量
    """
    obj = intent_info.get('target_object', '')
    action = intent_info.get('action', 'usage_or_necessity')
    domain = intent_info.get('domain', 'general')
    msg = intent_info.get('raw_message', user_message or '')

    lines = []
    if obj:
        lines.append(f"📌 关于「{obj}」的问题：")
    else:
        lines.append(f"📌 关于您的问题：")
    lines.append("")

    # 现代营养/补充剂类问题：明确不凭空给剂量，引到专业渠道
    if domain == 'modern_nutrition':
        lines.append(f"「{obj}」属于现代营养/补充剂范畴，超出中医舌诊 AI 助手的核心能力范围。")
        lines.append("")
        lines.append("💡 建议您：")
        lines.append("  1. 咨询执业营养师或医师，结合个人体质、运动量、健康状况确定是否需要及用量")
        lines.append("  2. 如需中医体质辨识作为参考，可先上传舌照完成 AI 分析，再问'我是什么体质'")
        lines.append("  3. 任何补充剂的使用都应基于专业评估，不建议自行决定剂量")
        lines.append("")
        lines.append("⚠️ 本助手专注于舌象分析、中医体质辨识，不提供现代营养剂的用量建议。")
        return "\n".join(lines)

    # 一般具体物品问题：基于知识库检索回答，无依据则明确说明
    # 尝试从 tool_results 中获取检索结果（若上游配置了 search_knowledge）
    items = _get_knowledge_from_results(tool_results)
    if items:
        lines.append(f"📚 根据知识库中的相关文献：")
        lines.append("")
        for item in items[:2]:
            title = item.get('title', '')
            lines.append(f"· 《{title}》【来源：《{title}》】")
            excerpt = item.get('excerpt', '')
            if excerpt:
                lines.append(f"  原文摘录：{excerpt[:200]}")
            lines.append("")
        lines.append("💡 以上来自知识库中医文献，建议结合个人情况咨询专业中医师。")
        lines.append(f"\n⚠️ {DISCLAIMER}")
        return "\n".join(lines)

    # 无知识库依据：明确说明，不凭空回答
    lines.append(f"目前我无法基于中医舌诊知识库直接回答「{msg}」。")
    lines.append("")
    lines.append("💡 您可以：")
    lines.append("  1. 咨询专业中医师或营养师，获取针对您个人情况的建议")
    lines.append("  2. 先上传舌照完成 AI 分析，再问'我是什么体质'/'适合吃什么'等中医问题")
    lines.append("  3. 如需中医调理方案，可问'七天调理计划'/'明天吃什么'")
    lines.append("")
    lines.append("⚠️ 本助手不会凭空给出具体物品的用量或必要性判断，请通过专业渠道获取。")
    return "\n".join(lines)


def _synthesize_general_advice(user_message: str, tool_results: list, context: dict,
                               intent_info: dict) -> str:
    """一般建议：承接上下文，给出简洁回答。"""
    plan = _get_plan_from_results(tool_results)
    diagnosis = context.get('diagnosis')
    if not plan:
        if not diagnosis:
            return ("暂未获取到您的舌诊数据。建议先上传舌照完成 AI 分析后再提问，"
                    "或问更具体的问题，如'明天吃什么'、'我是什么体质'。")
        return "暂未生成建议，请稍后重试或换一种问法。"
    constitution = plan.get('inferred_constitution', '未识别')
    daily_plan = plan.get('daily_plan', [])
    today = daily_plan[0] if daily_plan else {}
    diet = today.get('diet', [])
    lifestyle = today.get('lifestyle', [])
    exercise = today.get('exercise', [])

    lines = [f"💡 基于您的体质（{constitution}），给出以下建议：", ""]
    lines.append("🍽️ 饮食：")
    for i, item in enumerate(diet[:2], 1):
        lines.append(f"  {i}. {item}")
    lines.append("")
    lines.append("🌙 作息：")
    for i, item in enumerate(lifestyle[:2], 1):
        lines.append(f"  {i}. {item}")
    lines.append("")
    lines.append("🏃 运动：")
    for i, item in enumerate(exercise[:2], 1):
        lines.append(f"  {i}. {item}")
    lines.append("")

    constraints = plan.get('user_constraints') or []
    if constraints:
        lines.append("📌 您的限制：")
        for c in constraints:
            lines.append(f"  · {c}")
        lines.append("")

    sources = plan.get('sources') or []
    src_text = _format_sources(sources, max_count=2)
    if src_text:
        lines.append("📚 相关资料：")
        lines.append(src_text)
        lines.append("")

    lines.append(f"⚠️ {DISCLAIMER}")
    return "\n".join(lines)


agent = ToolCallingAgent()
