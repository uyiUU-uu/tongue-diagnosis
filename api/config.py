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
import re
from typing import Optional
from pydantic_settings import BaseSettings
from pydantic import Field, field_validator



class Settings(BaseSettings):
    """全局配置 — 通过环境变量或 .env 文件覆盖

    环境变量前缀: TONGUE_
    示例: TONGUE_DEVICE=cpu TONGUE_MAX_FILE_SIZE=5242880
    """

    # === 路径配置 ===
    project_root: Path = Path(__file__).resolve().parent.parent
    weights_dir: Optional[Path] = Field(default=None, description="权重目录")
    data_root: Path = Field(default=Path("local_data"),
                            description="数据根目录（数据库 + 图片）。相对路径按项目根目录解析；"
                                        "从旧版升级请运行 python scripts/migrate_data.py 迁移 D:/本地数据库")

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

    # === 用户鉴权 ===
    auth_enabled: bool = Field(default=True, description="是否启用用户鉴权（关闭仅用于本地调试）")
    secret_key: str = Field(default="", description="JWT 签名密钥；为空时自动生成并持久化到 data_root/.secret_key")
    token_expire_hours: int = Field(default=168, description="登录 token 有效期(小时)，默认 7 天")
    bootstrap_username: str = Field(default="admin", description="首次启动创建的初始管理员账号名")
    bootstrap_password: str = Field(default="", description="初始管理员密码；为空时自动生成随机密码并打印到日志（仅一次）")
    registration_invite_hash: str = Field(
        default="", repr=False,
        description="注册邀请码的 SHA-256 十六进制摘要；留空时兼容本地开放注册",
    )

    @field_validator("registration_invite_hash")
    @classmethod
    def validate_registration_invite_hash(cls, value: str) -> str:
        if value and not re.fullmatch(r"[0-9a-fA-F]{64}", value):
            raise ValueError("registration_invite_hash 必须为空或合法的 64 位 SHA-256 十六进制摘要")
        return value.lower()

    # === 数据隐私 (修复审查问题 #16) ===
    temp_image_ttl: int = Field(default=1800, description="临时图片保留时间(秒), 默认30分钟")
    enable_result_persistence: bool = Field(default=True, description="是否持久化诊断结果")
    db_path: Optional[Path] = Field(default=None, description="SQLite 数据库路径")
    require_user_consent: bool = Field(default=True, description="是否要求用户同意数据处理")
    force_tls: bool = Field(default=False, description="生产环境是否强制 HTTPS")
    admin_token: str = Field(default="", description="管理员标注/导出的鉴权 token，为空时拒绝管理接口")

    # === 推理质量控制 (修复审查问题 #18, #19) ===
    min_tongue_area_ratio: float = Field(
        default=0.015, description="分割掩码面积占比低于此值判定为未检测到舌体（放宽至1.5%以适配远距离拍摄）"
    )
    max_tongue_area_ratio: float = Field(
        default=0.80, description="分割掩码面积占比高于此值判定为分割异常（可能误将整张脸圈入）"
    )

    # === 色彩标准化（P4）===
    enable_preseg_white_balance: bool = Field(
        default=True, description="分割前对整图做灰度世界白平衡，消除光源色温干扰（舌色判别前提）"
    )
    color_cast_reject_ratio: float = Field(
        default=0.35, description="整图通道均值偏差超过此比例判定严重偏色并拒诊（0.35=35%）"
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


    # === 数据库配置（PostgreSQL/RDS 适配）===
    db_engine: str = Field(default="sqlite", description="数据库引擎: sqlite/postgresql")
    db_url: Optional[str] = Field(default=None, description="PostgreSQL连接URL，如 postgresql://user:pass@host:5432/dbname；为空时使用SQLite")
    db_pool_size: int = Field(default=5, description="PostgreSQL连接池最小连接数")
    db_pool_max_overflow: int = Field(default=10, description="PostgreSQL连接池最大溢出连接数")
    db_pool_recycle: int = Field(default=3600, description="PostgreSQL连接回收周期(秒)")

    # === Redis 配置（共享限流）===
    redis_url: Optional[str] = Field(default=None, description="Redis连接URL，如 redis://:pass@host:6379/0；为空时使用进程内内存存储")
    redis_enabled: bool = Field(default=False, description="是否启用Redis共享限流")

    # === 本地大模型配置 ===
    llm_base_url: str = Field(default="http://localhost:11434", description="Ollama 服务地址")
    llm_model: str = Field(default="qwen2.5:7b", description="Ollama 模型名称")

    # === MaaS 大模型配置（华为云）===
    llm_provider: str = Field(default="ollama", description="LLM供应商: ollama/maas")
    maas_base_url: str = Field(default="", description="华为云MaaS API基础URL")
    maas_api_key: str = Field(default="", description="华为云MaaS API密钥")
    maas_model: str = Field(default="", description="华为云MaaS模型名称")

    # === OBS 对象存储配置（华为云）===
    storage_backend: str = Field(default="local", description="存储后端: local/obs")
    obs_access_key: str = Field(default="", description="OBS访问密钥ID")
    obs_secret_key: str = Field(default="", description="OBS访问密钥")
    obs_endpoint: str = Field(default="", description="OBS终端节点，如 obs.cn-north-4.myhuaweicloud.com")
    obs_bucket: str = Field(default="", description="OBS桶名称")

    # === 知识库配置 ===
    kb_max_results: int = Field(default=10, description="知识库搜索最大结果数")

    # === 报告配置 ===
    # 医疗机构信息不预置示例值：留空时报告渲染为「—」，由医生在报告页填写后入库。
    report_hospital_name: str = Field(default="", description="报告抬头医院名称，留空渲染为「—」")
    report_department: str = Field(default="", description="报告默认送检科室，留空渲染为「—」")
    report_number_prefix: str = Field(default="TJ", description="报告编号前缀，编号规则 {前缀}-YYYYMMDD-记录号")
    report_model_label: str = Field(default="舌象多任务分析系统", description="报告「分析系统」栏名称")
    report_model_version: str = Field(default="EfficientNet-B0", description="报告「分析模型版本」栏")

    # === 权限配置 ===
    user_role_default: str = Field(default="user", description="新注册用户默认角色: user/curator/admin")
    kb_admin_roles: set[str] = Field(default_factory=lambda: {"admin"}, description="可管理知识库的角色")
    kb_curator_roles: set[str] = Field(default_factory=lambda: {"admin", "curator"}, description="可上传/编辑知识库文档的角色")

    model_config = {"env_prefix": "TONGUE_", "env_file": ".env", "env_file_encoding": "utf-8"}

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # 相对路径的数据目录统一按项目根目录解析（避免依赖启动时的 CWD）
        if not self.data_root.is_absolute():
            self.data_root = self.project_root / self.data_root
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

