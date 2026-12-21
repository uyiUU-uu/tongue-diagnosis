# -*- coding: utf-8 -*-
"""
限流器（slowapi）

- 登录接口: 5 次/分钟（防口令爆破）
- 分析接口: 10 次/分钟（推理昂贵，防 DoS）
按来源 IP 限流。

存储后端:
- Redis（共享限流）: 当 settings.redis_enabled=True 且 settings.redis_url 有值时启用，
  多实例部署下各进程共享限流计数。
- 内存（默认）: 单实例部署使用进程内存储，与历史行为完全一致。

TONGUE_RATE_LIMIT_ENABLED=false 可整体关闭（测试/调试用途）。

优雅降级: Redis 不可用（未安装 redis 包 / 连接失败）时自动回退到内存存储，
不中断服务启动。
"""
import os
import logging

from slowapi import Limiter
from slowapi.util import get_remote_address

from api.config import settings

logger = logging.getLogger(__name__)

# 整体开关：TONGUE_RATE_LIMIT_ENABLED=false 时禁用限流
_enabled = os.getenv("TONGUE_RATE_LIMIT_ENABLED", "true").lower() == "true"

# 存储后端配置：storage_uri=None 时 slowapi/limits 自动使用 memory://（内存存储）
_storage_uri = None
_storage_options = {}

if settings.redis_enabled and settings.redis_url:
    try:
        from redis import Redis

        # 先用 redis-py 探测连接，避免 Limiter 在首次限流时才暴露连接问题。
        # 设置较短超时，防止 Redis 不可用时阻塞启动。
        _redis_client = Redis.from_url(
            settings.redis_url,
            decode_responses=False,
            socket_connect_timeout=3,
            socket_timeout=3,
        )
        _redis_client.ping()
        # 连接成功：把 URI 和超时选项交给 slowapi，由 limits 库内部创建 RedisStorage
        _storage_uri = settings.redis_url
        _storage_options = {
            "socket_connect_timeout": 3,
            "socket_timeout": 3,
        }
        logger.info("[限流] Redis存储后端已启用: %s", settings.redis_url)
    except ImportError:
        logger.warning("[限流] redis包未安装，回退到内存存储")
    except Exception as e:  # noqa: BLE001 - 任何连接异常都应优雅降级
        logger.warning("[限流] Redis连接失败，回退到内存存储: %s", e)
        _storage_uri = None
        _storage_options = {}

limiter = Limiter(
    key_func=get_remote_address,
    enabled=_enabled,
    storage_uri=_storage_uri,
    storage_options=_storage_options,
)

if _storage_uri is None:
    logger.info("[限流] 使用进程内内存存储")
