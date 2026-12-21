# -*- coding: utf-8 -*-
"""
本地大模型服务 — 兼容垫片（P3 结构治理）

实现已拆分到 api/services/llm/ 包（prompts / safety / knowledge / fallback / streaming / service）。
本文件保留原导入路径兼容，含模块级单例 llm_service。
"""
from api.services.llm import LLMService, llm_service, SYSTEM_PROMPT, SAFETY_RULES

__all__ = ["LLMService", "llm_service", "SYSTEM_PROMPT", "SAFETY_RULES"]
