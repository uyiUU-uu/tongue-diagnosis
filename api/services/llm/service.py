# -*- coding: utf-8 -*-
"""
本地大模型服务（Ollama 优先，规则回退）

由 llm_service.py 拆分而来（P3 结构治理），为 LLMService 的 mixin 模块。
"""
import json
import httpx
import asyncio
from contextvars import ContextVar
from time import monotonic
from typing import AsyncGenerator
from api.config import settings
from api.services.llm.prompts import PromptsMixin, SYSTEM_PROMPT
from api.services.llm.safety import SafetyMixin
from api.services.llm.knowledge import KnowledgeMixin
from api.services.llm.fallback import FallbackMixin
from api.services.llm.streaming import StreamingMixin


class LLMService(PromptsMixin, SafetyMixin, KnowledgeMixin, FallbackMixin, StreamingMixin):
    """本地大模型服务（Ollama / 华为云 MaaS 优先，规则回退）

    通过 settings.llm_provider 选择后端：
    - "ollama"（默认）: 本地 Ollama 服务，向后兼容
    - "maas": 华为云 MaaS，OpenAI 兼容 Chat API
    """

    def __init__(self, *, request_local=False):
        self.base_url = settings.llm_base_url
        self.model = settings.llm_model
        self.provider = settings.llm_provider
        self._available = None
        self._availability_checked_at = 0.0
        # 请求实例已经独立，普通字段即可隔离来源。动态 ContextVar 一旦 set
        # 会被长寿命 WebSocket Task 的 Context 保留，不能每个回答创建一个。
        self._sources_var = None if request_local else ContextVar(f"llm_sources_{id(self)}", default=None)
        self._sources = []
        # 安全守护层：最近一次诊断的舌象特征文本（输出前禁忌校验用）
        self._safe_context_text = ""
        # MaaS provider（按需懒加载，避免未配置时也导入 httpx 链路）
        self._maas = None
        if self.provider == "maas":
            from api.services.llm.maas_provider import MaasProvider
            self._maas = MaasProvider()

    @property
    def _current_sources(self):
        if self._sources_var is None:
            return self._sources
        return self._sources_var.get() or []

    @_current_sources.setter
    def _current_sources(self, value):
        if self._sources_var is None:
            self._sources = value
        else:
            self._sources_var.set(value)

    def for_request(self):
        """Each response owns its sources, including early-return branches."""
        request_service = type(self)(request_local=True)
        request_service.base_url = self.base_url
        request_service.model = self.model
        request_service.provider = self.provider
        request_service._available = self._available
        request_service._availability_checked_at = self._availability_checked_at
        # 共享同一个 MaaS provider 实例（无状态，可复用）
        request_service._maas = self._maas
        return request_service


    async def check_available(self):
        """检查 LLM 后端是否可用（Ollama 或 MaaS）"""
        if self._available is not None and monotonic() - self._availability_checked_at < 10:
            return self._available
        if self.provider == "maas":
            self._available = await self._maas.check_available()
        else:
            try:
                async with httpx.AsyncClient(timeout=3) as client:
                    resp = await client.get(f"{self.base_url}/api/tags")
                    self._available = resp.status_code == 200
            except Exception:
                self._available = False
        self._availability_checked_at = monotonic()
        return self._available

    _MEDICAL_TERMS = [
        '舌色', '苔色', '裂纹', '齿痕', '舌质', '舌苔', '淡红', '淡白', '深红', '绛舌',
        '白苔', '黄苔', '无苔', '镜面舌', '气虚', '血虚', '阴虚', '阳虚', '痰湿', '湿热',
        '血瘀', '气郁', '平和', '脾虚', '肾虚', '心火', '胃热', '肝郁', '肺虚',
        '气血', '阴液', '津液', '脾胃', '肝肾', '心肾', '饮食', '食疗', '药膳',
        '养生', '调理', '八段锦', '太极', '体质', '伤寒', '温病', '舌诊',
    ]


llm_service = LLMService()
