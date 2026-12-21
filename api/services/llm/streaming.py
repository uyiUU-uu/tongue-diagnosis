# -*- coding: utf-8 -*-
"""
流式对话：Ollama / MaaS 优先，失败回退规则引擎

由 llm_service.py 拆分而来（P3 结构治理），为 LLMService 的 mixin 模块。
P6 扩展：根据 settings.llm_provider 选择 Ollama 或华为云 MaaS 后端。
"""
import json
import logging
import httpx
import asyncio
from typing import AsyncGenerator
from api.config import settings
from api.services.llm.prompts import SYSTEM_PROMPT
from api.services.diagnosis_context import normalize_diagnosis
from api.services.knowledge_base import is_knowledge_question

logger = logging.getLogger(__name__)


class StreamingMixin:
    """流式对话（mixin）"""

    async def chat_stream(self, message, history=None, context=None):
        """流式聊天，返回 token 生成器

        统一入口：所有问题先经过超范围/互动型分流，再走 Ollama 或 fallback。
        - 超范围问题：直接礼貌拒绝（无论是否有 Ollama，避免 LLM 幻觉）
        - 互动型问题（能不能 X/推荐 X + 具体物）：强制走 _fallback_stream 的 RAG（基于知识库，无依据拒绝）
        - 其他问题：Ollama 优先，否则 fallback
        """
        msg = (message or "").strip()
        self._current_sources = []
        self._safe_context_text = ""
        if isinstance(context, dict) and isinstance(context.get("diagnosis"), dict):
            context = dict(context, diagnosis=normalize_diagnosis(context["diagnosis"]))

        # 1. 超能力范围检测（强制，避免 LLM 幻觉）
        if self._is_out_of_scope(msg):
            async def _oof():
                yield "抱歉，我是「舌望家康」中医舌诊 AI 助手，专注于舌象分析、中医体质辨识、健康建议领域。\n\n"
                yield "📌 我可以帮您：\n"
                yield "  · 解读舌诊结果 / 分析体质（'我是什么体质'）\n"
                yield "  · 饮食建议（'适合吃什么' / '不推荐吃什么'）\n"
                yield "  · 调理方案（'怎么调理'）\n"
                yield "  · 查询历史记录与趋势\n"
                yield "  · 知识库问答（基于中医文献）\n"
            async for t in _oof():
                yield t
            return

        # 2. 互动型问题（有具体物名 + 询问/推荐）→ 强制走 fallback 的 RAG（避免 LLM 幻觉）
        # 必须有 diagnosis 才能给个性化 RAG；否则降级为引导
        literature_question = is_knowledge_question(msg)
        if self._is_interactive(msg) and context and context.get("diagnosis") and not literature_question:
            async for t in self._guarded_fallback(message, context):
                yield t
            return

        # 3. 通用问题：Ollama 优先，否则 fallback
        if literature_question:
            # Personal history must neither bias retrieval nor imply an individual
            # conclusion when the user is asking about research.
            context = {'_literature_question': True}
        self._current_sources = await asyncio.to_thread(self._search_knowledge, message, context)
        # 安全守护层：记录当前诊断上下文，供输出前禁忌校验使用
        self._safe_context_text = self._build_safe_context(context)

        if await self.check_available():
            async for token in self._ollama_stream(message, history, context):
                yield token
        else:
            async for token in self._fallback_for_question(message, context):
                yield token

    async def _fallback_for_question(self, message, context=None):
        if is_knowledge_question(message):
            async for token in self._knowledge_fallback(message, context):
                yield token
        else:
            async for token in self._guarded_fallback(message, context):
                yield token


    async def _ollama_stream(self, message, history=None, context=None):
        """LLM 推理（安全起见：缓冲整段后做禁忌校验再一次性发出，放弃逐字流式）

        根据 self.provider 选择后端：
        - "ollama": 本地 Ollama /api/chat（NDJSON 流）
        - "maas":   华为云 MaaS /v1/chat/completions（SSE 流，OpenAI 兼容）
        """
        messages = [{"role": "system", "content": self._build_system_prompt(context)}]
        if history:
            messages.extend(history[-10:])
        messages.append({"role": "user", "content": message})

        if getattr(self, "provider", "ollama") == "maas":
            async for token in self._maas_stream(message, history, context, messages):
                yield token
            return

        payload = {
            "model": self.model,
            "messages": messages,
            "stream": True,
            "options": {"temperature": 0.3, "top_p": 0.85, "num_predict": 1024},
        }

        full = []
        try:
            async with httpx.AsyncClient(timeout=120) as client:
                async with client.stream("POST", f"{self.base_url}/api/chat", json=payload) as resp:
                    if resp.status_code != 200:
                        self._available = False
                        async for token in self._fallback_for_question(message, context):
                            yield token
                        return
                    async for line in resp.aiter_lines():
                        if not line.strip():
                            continue
                        try:
                            data = json.loads(line)
                            if data.get("message", {}).get("content"):
                                full.append(data["message"]["content"])
                            if data.get("done"):
                                break
                        except json.JSONDecodeError:
                            continue
        except httpx.ConnectError:
            self._available = False
            async for token in self._fallback_for_question(message, context):
                yield token
            return
        except Exception as e:
            yield f"[推理异常: {e}]"
            return

        text = "".join(full)
        _, block = self.guard_answer(context, text)
        if block:
            text = text + "\n\n" + block
        yield text

    async def _maas_stream(self, message, history=None, context=None, messages=None):
        """华为云 MaaS 推理（OpenAI 兼容 SSE 流）

        与 _ollama_stream 对齐：缓冲整段后做禁忌校验再一次性发出。
        MaaS 不可用或请求失败时回退到规则引擎，保证服务可用性。
        """
        if messages is None:
            messages = [{"role": "system", "content": self._build_system_prompt(context)}]
            if history:
                messages.extend(history[-10:])
            messages.append({"role": "user", "content": message})

        full = []
        try:
            async for content in self._maas.chat_stream(
                messages, temperature=0.3, max_tokens=1024
            ):
                full.append(content)
        except httpx.ConnectError:
            self._available = False
            async for token in self._fallback_for_question(message, context):
                yield token
            return
        except httpx.HTTPStatusError as e:
            logger.warning(f"[MaaS] HTTP 错误: {e}")
            self._available = False
            async for token in self._fallback_for_question(message, context):
                yield token
            return
        except Exception as e:
            yield f"[推理异常: {e}]"
            return

        text = "".join(full)
        _, block = self.guard_answer(context, text)
        if block:
            text = text + "\n\n" + block
        yield text

    # ---------- 互动型 / 超范围 / 问题分类辅助 ----------

    OUT_OF_SCOPE_KEYWORDS = [
        '游戏', '电影', '音乐', '明星', '八卦', '综艺', '电视剧', '动漫',
        '政治', '天气', '股票', '基金', '理财', '财经', '彩票',
        '电脑', '手机', 'iPhone', '安卓', '编程', '代码', '算法',
        '旅游', '景点', '酒店', '飞机',
        '做饭', '菜谱', '教程', '作业', '考试',
        '英语', '日语', '翻译', '数学', '物理',
    ]

    # 命中超范围词但仍视为"在范围内"的中医/健康相关词（防误杀合法提问）
    IN_SCOPE_OVERRIDE = [
        '舌象', '舌照', '舌色', '舌质', '舌苔', '舌诊', '面诊', '体质',
        '中医', '食疗', '药膳', '养生', '调理', '八段锦', '太极', '艾灸',
        '拔罐', '睡眠', '熬夜', '饮食', '运动', '健康', '诊断',
    ]

    INTERACTIVE_VERBS = ['能不能', '可以喝', '可以吃', '可以喝', '可以喝', '可以喝吗',
                         '可以', '可否', '能不能喝', '能不能吃', '能不能用',
                         '该不该', '要不要', '是否', '会不会', '会不会',
                         '为什么', '怎么', '如何', '为什么']
    INTERACTIVE_TOPICS = [
        '酒', '喝酒', '饮酒', '白酒', '啤酒', '红酒', '葡萄酒',
        '茶', '喝茶', '绿茶', '红茶', '普洱', '咖啡',
        '辣', '辣椒', '麻辣', '冰', '冷饮', '油炸', '烧烤', '酒', '喝酒',
        '熬夜', '睡眠', '运动', '跑步', '太极', '八段锦', '艾灸', '拔罐',
        '人参', '枸杞', '红枣', '当归', '黄芪', '菊花', '蜂蜜',
        '抽烟', '吸烟', '烟',
    ]

    # 现代物名 → 中医属性检索词（P2 离线桥接：古籍不出现"咖啡"等现代词，
    # 故映射到其中医属性/近义古词以提升 RAG 命中；环境无嵌入模型/网络，走此离线方案）
    _SUBSTANCE_BRIDGE = {
        '酒': ['酒', '饮酒', '湿热', '助湿', '伤肝'],
        '茶': ['茶', '茶饮', '苦寒', '醒神', '伤胃'],
        '咖啡': ['咖啡', '苦', '提神', '伤阴', '助火', '不寐'],
        '辣': ['辛辣', '椒', '辛温', '助火'],
        '辣椒': ['辛辣', '椒', '助火'],
        '冰': ['生冷', '寒凉', '冰'],
        '冷饮': ['生冷', '寒凉'],
        '油炸': ['油腻', '油炸', '助湿'],
        '烧烤': ['炙煿', '烧烤', '助火'],
        '熬夜': ['熬夜', '伤阴', '虚火', '血', '不寐'],
        '睡眠': ['不寐', '睡眠', '心神'],
        '运动': ['运动', '劳逸', '气血', '汗出'],
        '跑步': ['运动', '汗出', '气血'],
        '太极': ['太极', '导引', '养生', '气血'],
        '八段锦': ['八段锦', '导引', '养生'],
        '艾灸': ['艾灸', '灸', '温阳', '虚寒'],
        '拔罐': ['拔罐', '祛湿'],
        '人参': ['人参', '补气', '温补'],
        '枸杞': ['枸杞', '滋补', '明目'],
        '红枣': ['红枣', '补血', '甘温'],
        '当归': ['当归', '补血', '活血'],
        '黄芪': ['黄芪', '补气', '升阳'],
        '菊花': ['菊花', '清热', '明目'],
        '蜂蜜': ['蜂蜜', '润燥', '甘平'],
        '抽烟': ['烟', '燥', '伤肺'],
        '吸烟': ['烟', '燥', '伤肺'],
    }
