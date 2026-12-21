# -*- coding: utf-8 -*-
"""
AI 聊天路由 — WebSocket 流式对话（支持 Agent 模式）

任务 29 修复：统一任务解析入口，移除外层关键词路由。
- 不再用 AGENT_TRIGGER_KEYWORDS 的裸"推荐/建议"等词判断是否走 Agent
- 改为调用 parse_intent 获取结构化意图，根据意图决定走 Agent 还是 LLM
- specific_question（具体物品用量/是否需要）走 LLM 路径，不被体质模板接管
- 保留 INTERACTIVE_VERBS/INTERACTIVE_TOPICS 仅为向后兼容，不再用于路由判断
"""
from fastapi import APIRouter, WebSocket, WebSocketDisconnect
import json
import asyncio
import re
import logging

from api.config import settings
from api.services import auth
from api.services import database
from api.services.diagnosis_context import normalize_diagnosis
from api.services.llm_service import llm_service

logger = logging.getLogger(__name__)

# 延迟导入 agent_tools（避免启动时强制初始化，GPU 相关模块按需加载）
_agent = None


def get_agent():
    global _agent
    if _agent is None:
        from api.services.agent_tools import agent
        _agent = agent
    return _agent


# 触发 Agent 路径的意图关键词（仅用于向后兼容/日志，不再用于路由判断）
# 任务 29：移除裸"推荐/建议/吃什么/怎么办/养生/调理/体质/舌象/计划/分析"等词，
# 这些词由 parse_intent 统一识别，避免"推荐喝多少蛋白粉"被误判为 Agent 路径
AGENT_TRIGGER_KEYWORDS = [
    '查历史', '历史记录', '查一下', '之前', '上次', '以前', '历史',
    '趋势', '变化', '有没有变好', '有没有恶化', '变化趋势', '走势', '对比',
    '调理计划', '健康计划', '饮食计划', '作息建议', '运动建议',
    '舌诊报告', '查历史', '趋势', '变化趋势',
    '七天', '一周', '一周调理',
]

# 互动型问题（保留向后兼容，但不再用于路由判断）
# 任务 29：移除 INTERACTIVE_TOPICS 白名单限制，改为 parse_intent 判断具体对象和动作
INTERACTIVE_VERBS = ['能不能', '可以', '可否', '该不该', '要不要', '是否', '会不会', '为什么', '怎么', '如何', '推荐', '能喝', '能吃']
INTERACTIVE_TOPICS = [
    '酒', '喝酒', '饮酒', '白酒', '啤酒', '红酒', '葡萄酒',
    '茶', '喝茶', '绿茶', '红茶', '普洱', '咖啡',
    '辣', '辣椒', '麻辣', '冰', '冷饮', '油炸', '烧烤',
    '熬夜', '睡眠', '运动', '跑步', '太极', '八段锦', '艾灸', '拔罐',
    '人参', '枸杞', '红枣', '当归', '黄芪', '菊花', '蜂蜜',
    '抽烟', '吸烟', '烟',
]

# 需要 Agent 工具链的意图（parse_intent 识别后，这些意图走 Agent 路径）
# specific_question / clarification / general_advice / capability_question / knowledge 走 LLM 路径
_AGENT_INTENTS = frozenset({
    'history_query', 'trend_analysis', 'report_explanation',
    'constitution_assessment', 'meal_plan', 'multi_day_plan',
    'literature_question',
})


def _should_use_agent(message: str) -> bool:
    """判断用户消息是否应该走 Agent 路径。

    任务 29 修复：不再用裸关键词判断，而是调用 parse_intent 获取结构化意图，
    根据意图决定路径。这样"蛋白粉要喝吗？推荐喝多少？"会被识别为 specific_question，
    走 LLM 路径，而不是被"推荐"误判为 Agent 路径。
    """
    from api.services.agent_tools import parse_intent
    try:
        intent_info = parse_intent(message, {})
    except Exception:
        return False
    intent = intent_info.get('intent', '')
    return intent in _AGENT_INTENTS


def _is_interactive(message: str) -> bool:
    """检测是否是互动型问题（具体物品的用量/是否需要/选择）。

    任务 29 修复：不再用 INTERACTIVE_TOPICS 白名单判断（无法枚举所有食物），
    改为基于 parse_intent 判断是否为 specific_question 意图。
    specific_question 意图的问题走 LLM 路径，不被 Agent 的体质模板接管。
    """
    from api.services.agent_tools import parse_intent
    try:
        intent_info = parse_intent(message, {})
    except Exception:
        return False
    return intent_info.get('intent', '') == 'specific_question'


router = APIRouter(prefix="/api/v1/chat", tags=["chat"])


def _positive_id(value, error_message):
    """Accept integer identities without silently truncating floats or booleans."""
    if isinstance(value, bool) or not isinstance(value, (int, str)):
        raise ValueError(error_message)
    if isinstance(value, str) and not re.fullmatch(r"[0-9]+", value):
        raise ValueError(error_message)
    number = int(value)
    if number <= 0:
        raise ValueError(error_message)
    return number


def _normalize_chat_diagnosis(diagnosis):
    """Do not expose legacy rejected conclusions as usable chat observations."""
    result = normalize_diagnosis(diagnosis)
    if result.get("rejected"):
        from api.services.health_report import generate_health_report
        result["health_report"] = generate_health_report("", "", "", "", rejected=True)
        result["suggestion"] = "本次选用的舌诊报告信息不足，暂不能解读，请重新拍摄清晰舌照。"
        for task in ("color", "coated", "crack", "indent"):
            result[task] = {"name": "未知", "name_raw": "", "confidence": 0}
    return result


def _context_identity(context):
    """Separate conversations by member and selected stored/unsaved report."""
    diagnosis = context.get("diagnosis") or {}
    report = diagnosis.get("history_id")
    if report is None and diagnosis:
        report = diagnosis.get("request_id") or json.dumps(diagnosis, sort_keys=True, ensure_ascii=False)
    return context.get("member_id"), report


def _context_metadata(context):
    diagnosis = context.get("diagnosis") or {}
    member = context.get("member") or {}
    return {
        "member_id": context.get("member_id"),
        "member_name": member.get("name", ""),
        "history_id": diagnosis.get("history_id"),
        "created_at": diagnosis.get("created_at"),
        "rejected": bool(diagnosis.get("rejected")),
    }


def _prepare_context(raw, user):
    """Resolve the member on the server; client data cannot expand its scope.

    第二阶段：未指定报告时，自动读取该成员最近有效报告（从 history 表）。
    刷新页面后仍能通过服务端读取已存在的报告。
    """
    if not isinstance(raw, dict):
        raise ValueError("聊天上下文格式不正确")
    allowed = auth.get_account_member_ids(user)
    supplied = raw.get("member_id")
    if supplied is None and isinstance(raw.get("member"), dict):
        supplied = raw["member"].get("id")  # older clients
    if not allowed:
        if supplied is not None:
            raise ValueError("成员不存在")
        return {"_account_member_ids": []}
    if supplied is None:
        member_id = allowed[0]
    else:
        member_id = _positive_id(supplied, "成员不存在")
        if member_id not in allowed:
            raise ValueError("成员不存在")
    result = {"member_id": member_id, "member": database.get_member(member_id),
              "_account_member_ids": allowed}
    days = raw.get("history_days", 30)
    try:
        result["history_days"] = max(1, min(int(days), 365))
    except (TypeError, ValueError):
        result["history_days"] = 30
    diagnosis = raw.get("diagnosis")
    client_supplied_diagnosis = diagnosis is not None
    if isinstance(diagnosis, dict):
        history_id = diagnosis.get("history_id")
        if history_id is not None:
            history_id = _positive_id(history_id, "诊断记录不存在")
            record = database.get_history_detail(history_id)
            if not record or record["member_id"] != member_id:
                raise ValueError("诊断记录不存在")
            result["diagnosis"] = _record_to_diagnosis(record, member_id)
        elif diagnosis.get("member_id") == member_id:
            # An analysis whose persistence failed still remains tied to its member.
            result["diagnosis"] = _normalize_chat_diagnosis(diagnosis)
    # 第二阶段：客户端未指定报告时，自动读取该成员最近有效报告
    # （客户端传入但不合法时不自动加载，保持原越权防护行为）
    if not client_supplied_diagnosis and "diagnosis" not in result:
        result["diagnosis"] = _load_latest_report(member_id)
    return result


def _load_latest_report(member_id: int) -> dict | None:
    """读取该成员最近一次有效舌诊报告。

    区分有效报告、旧报告、拒诊报告和无报告：
    - 优先返回最近一条未拒诊报告
    - 全部拒诊时返回最近一条拒诊报告（标注 rejected）
    - 无记录时返回 None
    """
    try:
        records = database.get_history_list(limit=10, member_id=member_id)
    except Exception:
        return None
    if not records:
        return None
    # 优先未拒诊
    for r in records:
        if not r.get("rejected", 0):
            return _record_to_diagnosis(r, member_id)
    # 全部拒诊 → 返回最近一条（标注 rejected）
    return _record_to_diagnosis(records[0], member_id)


def _record_to_diagnosis(record: dict, member_id: int) -> dict:
    """把 history 记录转换为 diagnosis dict。"""
    resolved = {task: {"name": record.get(f"{task}_name", ""),
                       "name_raw": record.get(f"{task}_raw", ""),
                       "confidence": record.get(f"{task}_conf", 0)}
                for task in ("color", "coated", "crack", "indent")}
    # history_list 不返回 health_report，需要单独读取
    health_report = record.get("health_report") or {}
    if "health_report" not in record:
        try:
            detail = database.get_history_detail(int(record["id"]))
            if detail:
                health_report = detail.get("health_report") or {}
        except Exception:
            pass
    resolved.update(suggestion=record.get("suggestion", ""),
                    rejected=bool(record.get("rejected", 0)),
                    health_report=health_report,
                    member_id=member_id, history_id=record["id"],
                    created_at=record.get("created_at"))
    return _normalize_chat_diagnosis(resolved)


@router.websocket("/ws")
async def chat_websocket(websocket: WebSocket):
    """WebSocket 流式聊天（需登录：连接时通过 ?token= 传 JWT）"""
    # 鉴权：accept 前校验，失败直接关闭（WebSocket 不支持 HTTP 401 响应）
    user = {"id": 1, "username": "local"}
    if settings.auth_enabled:
        token = websocket.query_params.get("token", "")
        try:
            user = auth.decode_token(token) if token else None
        except Exception:
            user = None
        if not user:
            await websocket.close(code=4401)
            return
    await websocket.accept()

    history = []
    context = {}
    context_valid = True  # Older clients may send their first question directly.

    try:
        while True:
            raw = await websocket.receive_text()
            try:
                data = json.loads(raw)
                if not isinstance(data, dict):
                    raise ValueError("消息格式不正确")
                if data.get("type") == "context":
                    try:
                        updated = _prepare_context(data.get("data", {}), user)
                    except Exception:
                        context, context_valid = {}, False
                        history.clear()
                        raise
                    if _context_identity(updated) != _context_identity(context):
                        history.clear()
                    context, context_valid = updated, True
                    await websocket.send_text(json.dumps({"type": "context_updated", "data": _context_metadata(context)}))
                    continue
                message = data.get("message", "")
                if not isinstance(message, str) or len(message) > 8000:
                    raise ValueError("消息应为不超过 8000 字的文本")
                message = message.strip()
                if not message:
                    continue
                if not context_valid:
                    raise ValueError("咨询报告未确认，请重新选择成员或报告后再提问")
                try:
                    updated = _prepare_context(context, user)
                except Exception:
                    context, context_valid = {}, False
                    history.clear()
                    raise
                if _context_identity(updated) != _context_identity(context):
                    history.clear()
                context = updated
                history.append({"role": "user", "content": message})
                history[:] = history[-20:]
                if _should_use_agent(message):
                    await _agent_chat_flow(websocket, message, history, context)
                else:
                    await _llm_chat_flow(websocket, message, history, context)
                history[:] = history[-20:]
            except WebSocketDisconnect:
                raise
            except (ValueError, TypeError, KeyError) as e:
                await websocket.send_text(json.dumps({"type": "error", "content": str(e),
                                                      "context_invalid": not context_valid}))
                await websocket.send_text(json.dumps({"type": "done"}))
            except Exception:
                logger.exception("聊天消息处理失败")
                await websocket.send_text(json.dumps({"type": "error", "content": "处理失败，请稍后重试",
                                                      "context_invalid": not context_valid}))
                await websocket.send_text(json.dumps({"type": "done"}))

    except WebSocketDisconnect:
        pass
    except Exception:
        logger.exception("聊天连接处理失败")
        try:
            await websocket.send_text(json.dumps({"type": "error", "content": "处理失败，请稍后重试",
                                                  "context_invalid": not context_valid}))
            await websocket.send_text(json.dumps({"type": "done"}))
        except Exception:
            pass


async def _llm_chat_flow(websocket, message, history, context):
    """原有的 Ollama/规则回退流式路径"""
    await websocket.send_text(json.dumps({"type": "start"}))

    service = llm_service.for_request()
    full_response = ""
    async for token in service.chat_stream(message, history[:-1], context):
        full_response += token
        await websocket.send_text(json.dumps({"type": "token", "content": token}))
        await asyncio.sleep(0.01)

    sources = service.get_sources()
    cited = _extract_cited_titles(full_response)
    if sources:
        await service.generate_source_summaries(message)
        sources = service.get_sources()
        # 只保留回答中【来源：《书名》】真正引用的文献；无引用时仍发送 sources 卡片
        # （第四阶段：删除"无引用时追加全部 sources 到正文"的逻辑，避免把资料当主体）
        shown = [s for s in sources if s.get("title") in cited] if cited else sources
        if shown:
            await websocket.send_text(json.dumps({"type": "sources", "data": shown}))

    await websocket.send_text(json.dumps({"type": "done"}))
    history.append({"role": "assistant", "content": full_response})
    llm_service._available = service._available
    llm_service._availability_checked_at = service._availability_checked_at


def _extract_cited_titles(text: str):
    """Extract single or grouped titles from explicit source markers."""
    blocks = re.findall(r'【来源\s*[：:]\s*([^】]+)】', text or '')
    return {title for block in blocks for title in re.findall(r'《([^》\n]+)》', block)}


async def _agent_chat_flow(websocket, message, history, context):
    """Agent 工具调用路径"""
    agent = get_agent()

    # 执行 Agent run（先规划后执行）；第二阶段：传入 history 用于多轮上下文
    result = await agent.run(message, context=context, history=history)

    tool_chain = result.get('tool_chain') or [
        tr.get('tool', '') for tr in result.get('tool_results', [])
    ]

    # 发送开始信号 + 工具链（前端据此渲染步骤占位）
    await websocket.send_text(json.dumps({
        "type": "agent_start",
        "intent": result.get('intent', ''),
        "tool_chain": tool_chain,
        "message": "🤖 AI Agent 已启动，正在为您处理问题……",
    }))

    # 逐步 emit 工具执行结果（前端可以渲染这个过程）
    for tr in result.get('tool_results', []):
        tool_name = tr.get('tool', '')
        tool_result = tr.get('result', {})
        success = tool_result.get('success', True)

        # 工具输出做适度截断，避免前端收到过大 payload
        result_payload = tool_result
        if success and isinstance(result_payload.get('result'), list):
            result_payload = {
                'success': True,
                'result_count': len(result_payload['result']),
                'preview': result_payload['result'][:3],
            }

        await websocket.send_text(json.dumps({
            "type": "agent_step",
            "tool": tool_name,
            "args": tr.get('args', {}),
            "success": success,
            "result": result_payload,
        }))

        # 工具执行完毕，通知前端标记完成/失败
        await websocket.send_text(json.dumps({
            "type": "agent_step_done" if success else "agent_step_error",
            "tool": tool_name,
            "success": success,
            "result": result_payload,
        }))
        await asyncio.sleep(0.05)

    # 发送汇总
    summary = result.get('summary', '')
    full_response = summary

    # P0-安全：Agent 汇总同样需过安全守护（统一出口，覆盖 Ollama/回退/Agent 三路）
    _, guard_block = llm_service.guard_answer(context, full_response)
    if guard_block:
        full_response = full_response + "\n\n" + guard_block

    # 任务 29：specific_question 意图的回答需过古方污染检查
    # 检测回答正文中是否包含古方药物/剂量/体质模板，检测到时删改而非只追加警告
    if result.get('intent') == 'specific_question':
        from api.services.llm.safety import guard_specific_question
        cleaned, was_cleaned = guard_specific_question(full_response)
        if was_cleaned:
            full_response = cleaned

    # Agent 路径不单独发 sources 卡片：相关文献已在 summary 里内联展示
    # （避免把 llm_service 残留的 _current_sources 误发给前端）

    # 汇总也按 token 流发一遍（保持和原有路径兼容，前端能逐步渲染）
    await websocket.send_text(json.dumps({"type": "start"}))
    async for token in _iter_text_tokens(full_response):
        await websocket.send_text(json.dumps({"type": "token", "content": token}))
        await asyncio.sleep(0.005)

    await websocket.send_text(json.dumps({"type": "agent_done", "intent": result.get('intent', '')}))
    await websocket.send_text(json.dumps({"type": "done"}))
    history.append({"role": "assistant", "content": full_response})


async def _iter_text_tokens(text: str, chunk_size: int = 20):
    """把文本切成小块 yield，模拟 LLM 的 token 流输出"""
    for i in range(0, len(text), chunk_size):
        yield text[i:i + chunk_size]
        await asyncio.sleep(0)  # 让出事件循环
