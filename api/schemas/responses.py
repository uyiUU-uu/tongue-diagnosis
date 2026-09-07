# -*- coding: utf-8 -*-
"""
响应数据模型 (Pydantic)
统一 REST 和 WebSocket 的数据结构 (修复审查问题 #2, #7)
新增标准化错误响应 (修复审查问题 #24)
"""
from pydantic import BaseModel, Field
from enum import Enum


class StepName(str, Enum):
    """WebSocket 推送步骤"""
    SEGMENTATION = "segmentation"
    CLASSIFICATION = "classification"
    GRADCAM = "gradcam"
    DIAGNOSIS = "diagnosis"
    ERROR = "error"
    DONE = "done"


class ClassificationResult(BaseModel):
    """单个分类任务的结果 — REST 和 WebSocket 共用"""
    name: str = Field(..., description="中文显示名，如 '淡红舌'")
    name_raw: str = Field(..., description="原始类别名，如 'red'")
    probability: float = Field(..., ge=0.0, le=1.0, description="置信度 0~1")
    probs: list[float] = Field(
        default_factory=list,
        description="完整 softmax 分布（TTA 平均后，未经过 YOLO 融合与后处理），用于监控模型把握度",
    )
    tta_diff: float = Field(
        default=0.0, ge=0.0, le=1.0,
        description="TTA 原图与水平翻转 softmax 的最大差异，越大越不稳定",
    )
    conflict: str = Field(
        default="",
        description="分类与 YOLO 检测交叉验证的冲突标志，如 cls_pos_yolo_neg",
    )


class DiagnosisReport(BaseModel):
    """诊断报告"""
    text: str = Field(..., description="诊断建议文本")
    warnings: list[str] = Field(default_factory=list, description="低置信度警告")
    rejected: bool = Field(default=False, description="是否因置信度过低而拒绝诊断")


class InferenceResponse(BaseModel):
    """REST 完整响应"""
    request_id: str = Field(..., description="请求唯一ID，用于追溯")
    segmented_image: str = Field(..., description="分割裁剪后的舌体图 base64")
    gradcam_image: str = Field(..., description="Grad-CAM 热力图 base64")
    color: ClassificationResult
    coated: ClassificationResult
    crack: ClassificationResult
    indent: ClassificationResult
    diagnosis: str
    warnings: list[str] = Field(default_factory=list)
    rejected: bool = Field(default=False, description="是否因置信度过低拒绝诊断")
    data_retention_note: str = Field(
        default="您的舌象数据仅用于本次诊断，将在30分钟后自动删除，不会长期保存。",
        description="数据留存声明"
    )


class HealthResponse(BaseModel):
    """健康检查响应"""
    status: str
    device: str
    models_loaded: bool
    gpu_memory_used: str = Field(default="N/A", description="GPU 显存使用情况")
    segmentation_weight: str
    multitask_weight: str


class ErrorResponse(BaseModel):
    """标准化错误响应 (修复审查问题 #24)"""
    code: str = Field(..., description="错误代码，如 MODEL_LOAD_FAILED, INVALID_IMAGE")
    message: str = Field(..., description="用户可读的中文错误消息")
    detail: str | None = Field(default=None, description="调试用详细信息(生产环境可关闭)")
    request_id: str | None = Field(default=None, description="请求ID，用于追溯")
