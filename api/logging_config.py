# -*- coding: utf-8 -*-
"""
统一日志配置

- 同时输出到控制台与文件（文件位于 D:/本地数据库/logs/app.log）
- 幂等：重复调用不会重复添加 handler（uvicorn reload 场景安全）
- 使用方式：各模块顶部 `logger = logging.getLogger(__name__)`

级别约定:
  - info    : 启动、模型加载、正常流程
  - warning : 可恢复的异常（如保存历史失败，不影响主流程）
  - error   : 服务层故障（需人工关注）
"""
import logging
from pathlib import Path

from api.config import settings


def setup_logging(level: int = logging.INFO) -> None:
    """初始化 root logger（控制台 + 文件双输出）"""
    log_dir = Path(settings.data_root) / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    fmt = logging.Formatter(
        "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    root = logging.getLogger()
    root.setLevel(level)
    # 幂等：清掉既有 handler 再重建，避免 reload 时堆积
    for h in root.handlers[:]:
        root.removeHandler(h)

    console = logging.StreamHandler()
    console.setFormatter(fmt)

    file_h = logging.FileHandler(str(log_dir / "app.log"), encoding="utf-8")
    file_h.setFormatter(fmt)

    root.addHandler(console)
    root.addHandler(file_h)
