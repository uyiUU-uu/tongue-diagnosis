# -*- coding: utf-8 -*-
"""本地大模型服务包（llm_service.py 拆分产物，保持原有导入路径兼容）

P6 扩展：支持华为云 MaaS 后端（通过 settings.llm_provider 切换）。
"""
from api.services.llm.prompts import SYSTEM_PROMPT
from api.services.llm.safety import SAFETY_RULES
from api.services.llm.service import LLMService, llm_service
from api.services.llm.maas_provider import MaasProvider

__all__ = ["LLMService", "llm_service", "MaasProvider", "SYSTEM_PROMPT", "SAFETY_RULES"]
