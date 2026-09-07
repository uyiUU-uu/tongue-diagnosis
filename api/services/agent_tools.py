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
from datetime import datetime, timedelta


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
            filtered.append({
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

    return {
        'member_id': member_id,
        'days': days,
        'total_count': len(filtered),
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
    if not history:
        return {
            'trend_direction': 'unknown',
            'summary': '历史记录不足，无法分析趋势',
            'key_changes': [],
            'suggestion': '建议先完成至少 2 次舌诊后再做趋势分析',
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
    description="在中医知识库中搜索与查询词相关的文献段落。返回文献标题、分类、原文片段、匹配关键词。用于回答'脾虚吃什么'、'齿痕怎么调理'等基于古籍的问题。",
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

    results = await asyncio.to_thread(kb.search, query, top_k)

    output = []
    for r in results:
        content = r.get('content', '')
        idx = content.find(query)
        if idx < 0:
            excerpt = content[:200].strip() + ('……' if len(content) > 200 else '')
        else:
            start = max(0, idx - 80)
            end = min(len(content), idx + 200)
            excerpt = content[start:end].strip()
            if start > 0:
                excerpt = '……' + excerpt
            if end < len(content):
                excerpt = excerpt + '……'
            excerpt = excerpt[:300]
        output.append({
            'title': r.get('title', ''),
            'category': r.get('category', ''),
            'tags': r.get('tags', ''),
            'excerpt': excerpt,
            'source': f"《{r.get('title', '')}》",
        })
    return output


@register_tool(
    name="generate_health_plan",
    description="根据用户基本资料和最近一次诊断结果，生成一份为期 N 天的健康调理计划。输出每日饮食建议、作息建议、运动建议、中医调理方法，并附带知识来源。",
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
                "description": "计划持续天数，默认 7",
                "minimum": 3,
                "maximum": 30
            }
        },
        "required": ["profile"]
    }
)
async def generate_health_plan(profile: dict, days: int = 7) -> dict:
    """生成健康调理计划（规则引擎 + 知识库片段支撑）"""
    diagnosis = profile.get('diagnosis') or {}
    color = diagnosis.get('color', {}).get('name', '') if isinstance(diagnosis, dict) else ''
    coated = diagnosis.get('coated', {}).get('name', '') if isinstance(diagnosis, dict) else ''
    crack = diagnosis.get('crack', {}).get('name', '') if isinstance(diagnosis, dict) else ''
    indent = diagnosis.get('indent', {}).get('name', '') if isinstance(diagnosis, dict) else ''
    constitution = profile.get('constitution', '')

    inferred_constitution = constitution or _infer_constitution(color, coated, crack, indent)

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

    template = plan_templates.get(inferred_constitution, default_template)

    # 知识库支撑
    source_results = []
    try:
        kb_results = await asyncio.gather(
            *[search_knowledge(q, 2) for q in [inferred_constitution, '饮食调理', '舌诊']]
        )
        for batch in kb_results:
            source_results.extend(batch)
        seen = set()
        deduped = []
        for s in source_results:
            key = s.get('title', '')
            if key and key not in seen:
                seen.add(key)
                deduped.append(s)
        source_results = deduped[:5]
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
        'daily_plan': daily_plan,
        'sources': source_results,
    }


def _infer_constitution(color: str, coated: str, crack: str, indent: str) -> str:
    """根据 4 维舌象特征推断体质"""
    if '齿痕' in indent and '裂纹' in crack and ('淡白' in color):
        return '脾虚湿困'
    if '齿痕' in indent:
        if '黄苔' in coated:
            return '湿热证'
        return '脾虚湿困'
    if '裂纹' in crack and ('深红' in color):
        return '阴虚火旺'
    if '裂纹' in crack:
        return '阴虚火旺'
    if '淡白' in color:
        return '血虚证'
    if '深红' in color:
        if '黄苔' in coated:
            return '湿热证'
        return '阴虚火旺'
    if '黄苔' in coated:
        return '湿热证'
    return '平和体质'


# ============================================================
#  ToolCallingAgent — ReAct 风格编排器
# ============================================================

class ToolCallingAgent:
    """ReAct 风格 Agent：思考 → 选工具 → 执行 → 再思考 → 输出"""

    INTENT_TO_TOOLS = {
        'history_query': ['query_history'],
        'trend_analysis': ['query_history', 'generate_trend_analysis'],
        'health_advice': ['generate_health_plan'],
        'knowledge': ['search_knowledge'],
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

    async def run(self, user_message: str, context: dict = None, max_steps: int = 5) -> dict:
        context = context or {}
        intent = await self._identify_intent(user_message, context)
        tool_chain = list(self.INTENT_TO_TOOLS.get(intent, []))
        if not tool_chain:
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
        return {'intent': intent, 'tool_chain': tool_chain, 'tool_results': tool_results, 'summary': summary}

    async def _identify_intent(self, user_message: str, context: dict) -> str:
        msg = user_message.lower()
        best_intent = None
        best_count = 0
        for intent, keywords in self.INTENT_KEYWORDS.items():
            count = sum(1 for kw in keywords if kw.lower() in msg)
            if count > best_count:
                best_count = count
                best_intent = intent
        if best_intent and best_count > 0:
            return best_intent
        if context.get('diagnosis'):
            return 'health_advice'
        return 'health_advice'

    @staticmethod
    def _build_args(tool_name: str, context: dict, prev_results: list) -> dict:
        args = {}
        if tool_name == 'query_history':
            args['member_id'] = context.get('member_id', 1)
            args['days'] = context.get('history_days', 30)

        elif tool_name == 'analyze_tongue_from_path':
            args['image_path'] = context.get('image_path', '')
            args['member_id'] = context.get('member_id', 1)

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
            args['days'] = 7

        return args

    @staticmethod
    def _synthesize(user_message: str, tool_results: list, context: dict) -> str:
        lines = ["我已经帮您处理了这个问题，以下是分析结果：\n"]
        for tr in tool_results:
            if tr['tool'] == 'query_history' and tr['result'].get('success'):
                hist = tr['result']['result']
                lines.append(f"📋 您最近 {hist.get('days', 30)} 天共有 {hist.get('total_count', 0)} 次舌诊记录。")
                records = hist.get('records', [])
                for r in records[:3]:
                    feat_parts = [x for x in [r.get('color', ''), r.get('coated', ''), r.get('crack', ''), r.get('indent', '')] if x]
                    if feat_parts:
                        lines.append(f"  · {r.get('date', '')}: {'，'.join(feat_parts)}")
                lines.append("")
            elif tr['tool'] == 'generate_trend_analysis' and tr['result'].get('success'):
                trend = tr['result']['result']
                d = trend.get('trend_direction', 'unknown')
                lines.append({'improving': '📈 舌象整体呈**改善**趋势', 'stable': '➡️ 舌象整体保持**稳定**', 'worsening': '📉 舌象有**恶化**倾向', 'unknown': '❓ 数据不足'}[d])
                if trend.get('suggestion'):
                    lines.append(f"💡 {trend['suggestion']}")
                lines.append("")
            elif tr['tool'] == 'generate_health_plan' and tr['result'].get('success'):
                plan = tr['result']['result']
                days = plan.get('days', 7)
                constitution = plan.get('inferred_constitution', '未识别')
                msg_lower = (user_message or '').lower()
                kw_eat_yes = ['吃什么', '推荐吃', '适合吃', '能吃', '宜吃', '建议吃']
                kw_eat_no = ['不推荐', '忌口', '不能吃', '少吃', '避免吃', '不宜吃', '禁吃']
                kw_constitution = ['什么体质', '我是什么', '什么舌象', '辨证', '判断', '诊断']
                kw_full = ['调理', '养生', '建议', '怎么办', '怎么调', '怎么养', '计划', '方案']
                is_eat_yes = any(k in msg_lower for k in kw_eat_yes)
                is_eat_no = any(k in msg_lower for k in kw_eat_no)
                is_constitution = any(k in msg_lower for k in kw_constitution)
                # 只问"什么体质/不推荐/吃什么"时，只输出相关块，不每次都列 5 大块
                lines.append(f"🥗 为您制定了 **{days} 天健康调理计划**（基于体质：{constitution}）")
                daily_plan = plan.get('daily_plan', [])
                if daily_plan:
                    today = daily_plan[0]
                    if is_eat_yes or (not is_eat_no and not is_constitution):
                        lines.append("📅 今日饮食建议：")
                        for i, item in enumerate(today.get('diet', [])[:3], 1):
                            lines.append(f"  {i}. {item}")
                    if is_eat_no:
                        lines.append("📅 今日饮食禁忌：")
                        forbid_map = {
                            '阴虚火旺': ['辛辣刺激（辣椒、麻辣烫）', '油炸烧烤', '温热助火（羊肉、桂圆）', '酒类、咖啡、浓茶'],
                            '脾虚湿困': ['生冷冰饮', '寒凉水果（西瓜、梨）', '油腻甜腻'],
                            '湿热': ['辛辣刺激', '油腻油炸', '酒类'],
                            '血虚': ['过度苦寒（苦瓜、黄连）', '生冷冰饮'],
                            '气虚': ['耗气食物（生萝卜）'],
                            '平和': ['暴饮暴食', '过度辛辣油腻'],
                        }
                        items = []
                        for k, v in forbid_map.items():
                            if k in constitution: items = v; break
                        if not items: items = ['过度辛辣油腻', '生冷冰饮', '酒类过量']
                        for i, item in enumerate(items, 1):
                            lines.append(f"  {i}. {item}")
                    if not is_eat_yes and not is_eat_no and not is_constitution:
                        # 完整建议（命中"调理/养生/计划"或兜底）
                        lines.append("📅 今日建议：")
                        lines.append(f"  · 饮食：{'；'.join(today.get('diet', [])[:2])}")
                        lines.append(f"  · 作息：{'；'.join(today.get('lifestyle', [])[:2])}")
                        lines.append(f"  · 运动：{'；'.join(today.get('exercise', [])[:2])}")
                        lines.append(f"  · 中医：{'；'.join(today.get('tcm', [])[:2])}")
                    if is_constitution and not is_eat_yes and not is_eat_no:
                        # 只问"什么体质"：补一句引导
                        lines.append("💡 如需饮食/作息/运动等详细建议，可继续问我（例：'适合吃什么'/'忌口什么'）。\n")
                lines.append("")
            elif tr['tool'] == 'search_knowledge' and tr['result'].get('success'):
                items = tr['result']['result']
                if items:
                    lines.append("📚 相关中医文献：")
                    for item in items[:3]:
                        lines.append(f"  · 《{item.get('title', '')}》：{item.get('excerpt', '')[:100]}")
                    lines.append("")

        if len(lines) <= 1:
            if context.get('diagnosis'):
                diag = context['diagnosis']
                lines.append(f"诊断结论：{diag.get('suggestion', '') or ''}")
            else:
                lines.append("暂未获取到您的舌诊数据，建议先上传舌照完成 AI 分析后再提问。")
        return "\n".join(lines)


agent = ToolCallingAgent()
