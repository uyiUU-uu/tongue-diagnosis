# -*- coding: utf-8 -*-
"""测试 Redis 限流存储配置逻辑

验证 api/rate_limit.py 在不同配置下的行为:
- 默认使用内存存储（redis_enabled=False）
- redis_enabled=True 且 redis_url 有值时尝试使用 Redis
- Redis 连接失败时优雅回退到内存存储
- TONGUE_RATE_LIMIT_ENABLED=false 时禁用限流
"""
import importlib
import os
from unittest.mock import patch

import api.rate_limit


def _reload_rate_limit():
    """重新加载 api.rate_limit 模块以应用当前环境/配置。"""
    return importlib.reload(api.rate_limit)


def test_memory_storage_default():
    """默认使用内存存储（redis_enabled=False）。"""
    with patch("api.config.settings") as mock_settings:
        mock_settings.redis_enabled = False
        mock_settings.redis_url = None
        _reload_rate_limit()
        assert api.rate_limit.limiter is not None
        # 未启用 Redis 时 storage_uri 必须为 None（内存存储）
        assert api.rate_limit._storage_uri is None


def test_redis_storage_enabled():
    """redis_enabled=True 且 redis_url 有值时尝试使用 Redis。

    无论本机是否运行 Redis，limiter 都应正常创建：
    - 连接成功 -> 使用 Redis 存储
    - 连接失败 -> 回退内存存储
    """
    with patch("api.config.settings") as mock_settings:
        mock_settings.redis_enabled = True
        mock_settings.redis_url = "redis://localhost:6379/0"
        _reload_rate_limit()
        assert api.rate_limit.limiter is not None


def test_redis_connection_failure_fallback():
    """Redis 连接失败时回退到内存存储。"""
    with patch("api.config.settings") as mock_settings:
        mock_settings.redis_enabled = True
        # 不可达地址：DNS 解析失败或连接被拒，快速失败
        mock_settings.redis_url = "redis://invalid-host:6379/0"
        _reload_rate_limit()
        # 应该回退到内存存储，limiter 仍然可用
        assert api.rate_limit.limiter is not None
        assert api.rate_limit._storage_uri is None


def test_rate_limit_can_be_disabled():
    """TONGUE_RATE_LIMIT_ENABLED=false 时禁用限流。"""
    with patch.dict(os.environ, {"TONGUE_RATE_LIMIT_ENABLED": "false"}):
        _reload_rate_limit()
        assert api.rate_limit.limiter.enabled is False


def test_rate_limit_can_be_enabled():
    """TONGUE_RATE_LIMIT_ENABLED=true 时启用限流。"""
    with patch.dict(os.environ, {"TONGUE_RATE_LIMIT_ENABLED": "true"}):
        _reload_rate_limit()
        assert api.rate_limit.limiter.enabled is True