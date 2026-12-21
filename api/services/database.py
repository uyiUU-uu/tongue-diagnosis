# -*- coding: utf-8 -*-
"""
本地 SQLite 数据库模块 — 兼容垫片（P3 结构治理）

实现已拆分到 api/services/db/ 包，本文件 re-export 全部公开接口，
所有 `from api.services import database` / `database.xxx()` 调用不受影响。
"""
from api.services.db import *  # noqa: F401,F403
from api.services.db import (  # noqa: F401
    init_db, DB_PATH, ALERT_RULES,
    _get_conn, conn_ctx,
)
