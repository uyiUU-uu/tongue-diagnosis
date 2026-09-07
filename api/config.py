# -*- coding: utf-8 -*-
"""
统一配置管理 (修复审查问题 #21)

使用 pydantic-settings 集中管理所有配置项，
支持 .env 文件和环境变量覆盖，Docker 部署时方便调整。

修复点:
  #11: 路径基于 __file__ 推算绝对路径
  #12: 文件大小/类型限制集中管理
  #16: 数据隐私相关配置 (TTL, TLS)
  #19: 低置信度阈值
  #22: GPU 显存管理参数
"""
from pathlib import Path
from typing import Optional
from pydantic_settings import BaseSettings
from pydantic import Field



class Settings(BaseSettings):
    """全局配置 — 通过环境变量或 .env 文件覆盖

    环境变量前缀: TONGUE_
    示例: TONGUE_DEVICE=cpu TONGUE_MAX_FILE_SIZE=5242880
    """

    # === 路径配置 ===
    project_root: Path = Path(__file__).resolve().parent.parent
    weights_dir: Optional[Path] = Field(default=None, description="权重目录")
    data_root: Path = Field(default=Path("D:/本地数据库"), description="本地数据根目录（数据库 + 图片）")

    # === 模型配置 ===
    device: str = Field(default="auto", description="推理设备: auto/cpu/cuda:0")
    img_size: int = Field(default=224, description="模型输入尺寸")

    # === 检测模型配置 ===
    detection_weight_name: str = Field(default="best_detect.pt", description="YOLO 权重文件名")
    detection_conf_threshold: float = Field(default=0.25, description="检测置信度阈值")
    detection_iou_threshold: float = Field(default=0.45, description="NMS IoU 阈值")
    detection_img_size: int = Field(default=640, description="YOLO 推理输入尺寸")

    # === 文件上传限制 ===
    max_file_size: int = Field(default=10 * 1024 * 1024, description="最大文件大小(字节)")
    allowed_image_types: set[str] = Field(
        default_factory=lambda: {"image/jpeg", "image/png", "image/jpg"}
    )

    # === 服务器配置 ===
    host: str = Field(default="0.0.0.0")
    port: int = Field(default=8000)
    cors_origins: list[str] = Field(
        default_factory=lambda: [
            "http://localhost:5173",
            "http://localhost:3000",
            "http://127.0.0.1:5173",
            "http://localhost:8501",
        ]
    )

    # === 数据隐私 (修复审查问题 #16) ===
    temp_image_ttl: int = Field(default=1800, description="临时图片保留时间(秒), 默认30分钟")
    enable_result_persistence: bool = Field(default=True, description="是否持久化诊断结果")
    db_path: Optional[Path] = Field(default=None, description="SQLite 数据库路径")
    require_user_consent: bool = Field(default=True, description="是否要求用户同意数据处理")
    force_tls: bool = Field(default=False, description="生产环境是否强制 HTTPS")
    admin_token: str = Field(default="", description="管理员标注/导出的鉴权 token，空则不做校验（本地工具默认放行）")

    # === 推理质量控制 (修复审查问题 #18, #19) ===
    min_tongue_area_ratio: float = Field(
        default=0.015, description="分割掩码面积占比低于此值判定为未检测到舌体（放宽至1.5%以适配远距离拍摄）"
    )
    max_tongue_area_ratio: float = Field(
        default=0.80, description="分割掩码面积占比高于此值判定为分割异常（可能误将整张脸圈入）"
    )
    low_confidence_threshold: float = Field(
        default=0.6, description="分类置信度低于此值标记警告（兜底值，任务级阈值见 task_low_conf_thresholds）"
    )
    reject_confidence_threshold: float = Field(
        default=0.3, description="分类置信度低于此值拒绝输出诊断"
    )
    task_low_conf_thresholds: dict = Field(
        default_factory=lambda: {
            'color': 0.48,
            'coated': 0.45,
            'crack': 0.60,
            'indent': 0.55,
        },
        description="各任务低置信度警告阈值。由 26 条真实数据分位数分析得出，目标让约 10-20% 样本触发人工复核",
    )

    # === 齿痕准确率后处理配置项（增强边缘区域检测）===
    indent_edge_width_ratio: float = Field(
        default=0.15, description="齿痕边缘区域宽度占舌体短边的比例（从边缘向内收缩的宽度）"
    )
    indent_spatial_center_penalty: float = Field(
        default=0.7, description="YOLO 齿痕框位于舌体中央区域时对分类置信度的惩罚系数"
    )
    indent_tta_stability_threshold: float = Field(
        default=0.3, description="TTA 原图与翻转结果差值超过此阈值标记为不稳定"
    )
    indent_min_confidence_after_enhance: float = Field(
        default=0.25, description="齿痕增强后置信度的最低下限（避免惩罚后过低）"
    )

    # === GPU 显存管理 (修复审查问题 #22) ===
    max_concurrent_inference: int = Field(default=2, description="最大并发推理数")
    gpu_cache_cleanup_interval: int = Field(
        default=10, description="每 N 次推理清理一次 GPU 缓存"
    )
    gpu_memory_limit_ratio: float = Field(
        default=0.9, description="GPU 显存使用率超过此值时拒绝新请求"
    )

    # === 优雅停机 (修复审查问题 #23) ===
    shutdown_timeout: int = Field(default=30, description="停机时等待推理完成的最长时间(秒)")


    # === 本地大模型配置 ===
    llm_base_url: str = Field(default="http://localhost:11434", description="Ollama 服务地址")
    llm_model: str = Field(default="qwen2.5:7b", description="Ollama 模型名称")

    # === 知识库配置 ===
    kb_max_results: int = Field(default=10, description="知识库搜索最大结果数")

    model_config = {"env_prefix": "TONGUE_", "env_file": ".env", "env_file_encoding": "utf-8"}

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # 派生路径
        if self.weights_dir is None:
            self.weights_dir = self.project_root / "weights"
        if self.db_path is None:
            self.db_path = self.data_root / "tongue_health.db"

    # === 派生属性 ===

    @property
    def segmentation_weight(self) -> Path:
        return self.weights_dir / "segmentation" / "best_unet.pth"

    @property
    def multitask_weight(self) -> Path:
        return self.weights_dir / "multitask" / "best_multitask.pth"

    @property
    def detection_weight(self) -> Path:
        return self.weights_dir / "detection" / self.detection_weight_name

    @property
    def configs_dir(self) -> Path:
        return self.project_root / "configs"

    @property
    def image_dir(self) -> Path:
        """图片存储根目录（原图/分割图/热力图/检测图）"""
        return self.data_root / "images"

    @property
    def effective_device(self) -> str:
        """解析实际使用的设备"""
        if self.device == "auto":
            import torch
            return "cuda:0" if torch.cuda.is_available() else "cpu"
        return self.device

    @property
    def is_production(self) -> bool:
        """是否生产环境"""
        return self.force_tls


# 全局单例
settings = Settings()

