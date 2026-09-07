# -*- coding: utf-8 -*-
"""
AI 聊天路由 — WebSocket 流式对话（支持 Agent 模式）

当检测到用户消息包含"查历史/趋势/分析/建议/调理/体质/计划"等意图关键词时，
走 Agent 路径：Agent 执行 → 逐步 emit agent_step → 汇总输出。
否则走原有的 LLM 流式路径。
"""
from fastapi import APIRouter, WebSocket, WebSocketDisconnect
import json
import asyncio
import re

from api.services.llm_service import llm_service

# 延迟导入 agent_tools（避免启动时强制初始化，GPU 相关模块按需加载）
_agent = None


def get_agent():
    global _agent
    if _agent is None:
        from api.services.agent_tools import agent
        _agent = agent
    return _agent


# 触发 Agent 路径的意图关键词（只要命中任一关键词，就走 Agent）
AGENT_TRIGGER_KEYWORDS = [
    '查历史', '历史记录', '查一下', '之前', '上次', '以前', '历史',
    '趋势', '变化', '有没有变好', '有没有恶化', '变化趋势', '走势', '对比',
    '建议', '调理', '吃什么', '怎么办', '养生', '推荐', '调理方法',
    '全面检查', '综合分析', '完整分析', '从头到尾',
    '体质', '齿痕', '裂纹', '舌色', '苔色', '舌象',
    '舌诊报告', '健康计划', '饮食建议', '作息建议', '运动建议',
    '计划', '分析一下我的舌象',
]

# 互动型问题（具体能不能/推荐 X/为什么 X/怎么 X + 具体物名）→ 走 LLM 路径，走 RAG 检索知识库
INTERACTIVE_VERBS = ['能不能', '可以', '可否', '该不该', '要不要', '是否', '会不会', '为什么', '怎么', '如何', '推荐', '能喝', '能吃']
INTERACTIVE_TOPICS = [
    '酒', '喝酒', '饮酒', '白酒', '啤酒', '红酒', '葡萄酒',
    '茶', '喝茶', '绿茶', '红茶', '普洱', '咖啡',
    '辣', '辣椒', '麻辣', '冰', '冷饮', '油炸', '烧烤',
    '熬夜', '睡眠', '运动', '跑步', '太极', '八段锦', '艾灸', '拔罐',
    '人参', '枸杞', '红枣', '当归', '黄芪', '菊花', '蜂蜜',
    '抽烟', '吸烟', '烟',
]


def _should_use_agent(message: str) -> bool:
    """判断用户消息是否应该走 Agent 路径"""
    msg = message.lower()
    for kw in AGENT_TRIGGER_KEYWORDS:
        if kw.lower() in msg:
            return True
    return False


def _is_interactive(message: str) -> bool:
    """检测是否是互动型问题（具体能不能/推荐 X + 具体物名）
    互动型问题不走 Agent（避免被 generate_health_plan 接管输出 5 大块模板），
    而是走 LLM 路径，由 _fallback_stream 的 RAG + 拒绝逻辑处理。
    """
    has_verb = any(v in message for v in INTERACTIVE_VERBS)
    has_topic = any(t in message for t in INTERACTIVE_TOPICS)
    return has_verb and has_topic


router = APIRouter(prefix="/api/v1/chat", tags=["chat"])


@router.websocket("/ws")
async def chat_websocket(websocket: WebSocket):
    """WebSocket 流式聊天"""
    await websocket.accept()

    history = []
    context = {}

    try:
        while True:
            raw = await websocket.receive_text()
            data = json.loads(raw)

            if data.get("type") == "context":
                context = data.get("data", {})
                await websocket.send_text(json.dumps({"type": "context_updated"}))
                continue

            message = data.get("message", "").strip()
            if not message:
                continue

            history.append({"role": "user", "content": message})

            # ========== 路径分流：Agent vs LLM ==========
            # 1) 互动型问题（能不能/推荐 X/为什么 X + 具体物名）→ 走 LLM（_fallback_stream RAG + 拒绝）
            # 2) 命中"工具调用意图"关键词 → 走 Agent
            # 3) 其他 → 走 LLM
            use_agent = _should_use_agent(message) and not _is_interactive(message)

            if use_agent:
                await _agent_chat_flow(websocket, message, history, context)
            else:
                await _llm_chat_flow(websocket, message, history, context)

    except WebSocketDisconnect:
        pass
    except Exception as e:
        try:
            await websocket.send_text(json.dumps({"type": "error", "content": str(e)}))
        except Exception:
            pass


async def _llm_chat_flow(websocket, message, history, context):
    """原有的 Ollama/规则回退流式路径"""
    await websocket.send_text(json.dumps({"type": "start"}))

    full_response = ""
    async for token in llm_service.chat_stream(message, history, context):
        full_response += token
        await websocket.send_text(json.dumps({"type": "token", "content": token}))
        await asyncio.sleep(0.01)

    sources = llm_service.get_sources()
    if sources:
        await llm_service.generate_source_summaries(message)
        sources = llm_service.get_sources()
        # 只保留回答中【来源：《书名》】真正引用的文献，避免把检索到的无关文献全发给前端
        cited = _extract_cited_titles(full_response)
        if cited:
            sources = [s for s in sources if s.get("title") in cited]
        await websocket.send_text(json.dumps({"type": "sources", "data": sources}))

    await websocket.send_text(json.dumps({"type": "done"}))
    history.append({"role": "assistant", "content": full_response})


def _extract_cited_titles(text: str):
    """从回答文本中提取【来源：《书名》】里被引用的书名"""
    return set(re.findall(r'【来源：《([^》]+)》】', text or ''))


async def _agent_chat_flow(websocket, message, history, context):
    """Agent 工具调用路径"""
    agent = get_agent()

    # 执行 Agent run（先规划后执行）
    result = await agent.run(message, context=context)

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
