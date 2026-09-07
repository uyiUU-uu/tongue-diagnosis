# -*- coding: utf-8 -*-
"""
services 包初始化
"""
from .model_manager import ModelManager
from .inference_service import (
    InferenceService,
    InferenceResult,
    image_to_base64,
    load_image_from_bytes,
    NoTongueDetectedError,
    GPUMemoryError,
)
from .diagnosis_engine import DiagnosisEngine

# Agent 工具系统（按需延迟导入，避免启动时强制加载 GPU 相关模块）
# 可以通过 from api.services.agent_tools import agent, tools, ToolCallingAgent 使用
