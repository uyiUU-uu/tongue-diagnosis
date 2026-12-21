# -*- coding: utf-8 -*-
"""存储后端抽象层

根据 settings.storage_backend 选择后端：
- "local"（默认）: 本地文件系统，保持现有行为
- "obs":          华为云 OBS 对象存储

统一接口（save / read / delete / exists / get_url），
让上层路由/服务无需关心底层存储实现。

使用方式：
    from api.services.storage import storage
    url = storage.get_url("original/20260804/abc.jpg")
    data = storage.read("original/20260804/abc.jpg")
"""
import logging

from api.config import settings

logger = logging.getLogger(__name__)


def _build_storage():
    """根据配置构建存储后端实例

    单独函数便于测试时 mock，并避免在导入时硬绑定后端类型。
    """
    backend = settings.storage_backend
    if backend == "obs":
        from api.services.storage.obs import ObsStorage
        return ObsStorage()
    # 默认及 "local" 均走本地后端
    from api.services.storage.local import LocalStorage
    return LocalStorage()


storage = _build_storage()

__all__ = ["storage"]