# -*- coding: utf-8 -*-
"""测试华为云 MaaS 供应商适配器

覆盖：
1. 未配置时 check_available 返回 False（不发起网络请求）
2. check_available 正常路径（mock httpx）
3. chat 请求格式（OpenAI 兼容：model/messages/temperature/stream）
4. chat_stream 流式解析（SSE data: 行 → content 片段）
5. Bearer token 认证头
6. 错误处理（连接失败返回 False）
7. LLMService provider 切换

注意：环境未安装 pytest-asyncio，统一用 asyncio.run() 驱动异步用例
（与 test_chat_regressions.py 一致）。
"""
import asyncio
import json
from unittest.mock import patch, AsyncMock, MagicMock

import pytest

from api.services.llm.maas_provider import MaasProvider


def _make_provider(base_url="https://maas.example.com", api_key="sk-test", model="qwen"):
    """构造一个 MaaS provider，直接覆盖属性避免依赖全局 settings

    MaasProvider.__init__ 从 settings 读取配置，但测试中我们直接覆盖实例属性，
    这样既不污染全局 settings，也不依赖 settings 的具体值。
    """
    provider = MaasProvider()
    provider.base_url = (base_url or "").rstrip("/")
    provider.api_key = api_key or ""
    provider.model = model or ""
    return provider


# ---------- check_available ----------

def test_check_available_no_config_returns_false():
    """未配置 base_url/api_key 时直接返回 False，不发起网络请求"""
    provider = _make_provider(base_url="", api_key="")
    assert asyncio.run(provider.check_available()) is False


def test_check_available_no_api_key_returns_false():
    """缺少 api_key 时返回 False"""
    provider = _make_provider(api_key="")
    assert asyncio.run(provider.check_available()) is False


def test_check_available_success():
    """配置完整且 /v1/models 返回 200 时返回 True"""
    provider = _make_provider()

    fake_resp = MagicMock()
    fake_resp.status_code = 200

    fake_client = AsyncMock()
    fake_client.get = AsyncMock(return_value=fake_resp)
    fake_client.__aenter__ = AsyncMock(return_value=fake_client)
    fake_client.__aexit__ = AsyncMock(return_value=None)

    with patch("api.services.llm.maas_provider.httpx.AsyncClient", return_value=fake_client):
        assert asyncio.run(provider.check_available()) is True


def test_check_available_http_error_returns_false():
    """/v1/models 返回非 200 时返回 False"""
    provider = _make_provider()

    fake_resp = MagicMock()
    fake_resp.status_code = 500

    fake_client = AsyncMock()
    fake_client.get = AsyncMock(return_value=fake_resp)
    fake_client.__aenter__ = AsyncMock(return_value=fake_client)
    fake_client.__aexit__ = AsyncMock(return_value=None)

    with patch("api.services.llm.maas_provider.httpx.AsyncClient", return_value=fake_client):
        assert asyncio.run(provider.check_available()) is False


def test_check_available_connection_error_returns_false():
    """网络异常时返回 False（不抛异常）"""
    provider = _make_provider()

    fake_client = AsyncMock()
    fake_client.get = AsyncMock(side_effect=ConnectionError("network down"))
    fake_client.__aenter__ = AsyncMock(return_value=fake_client)
    fake_client.__aexit__ = AsyncMock(return_value=None)

    with patch("api.services.llm.maas_provider.httpx.AsyncClient", return_value=fake_client):
        assert asyncio.run(provider.check_available()) is False


# ---------- 认证头 ----------

def test_headers_contain_bearer_token():
    """请求头必须包含 Authorization: Bearer <api_key>"""
    provider = _make_provider(api_key="sk-secret-123")
    headers = provider._headers()
    assert headers["Authorization"] == "Bearer sk-secret-123"
    assert headers["Content-Type"] == "application/json"


# ---------- chat 请求格式 ----------

def test_chat_request_payload_format():
    """chat 非流式请求体符合 OpenAI 兼容格式"""
    provider = _make_provider(model="qwen2.5-72b")

    captured = {}

    fake_resp = MagicMock()
    fake_resp.status_code = 200
    fake_resp.raise_for_status = MagicMock()
    fake_resp.json = MagicMock(return_value={"choices": [{"message": {"content": "hello"}}]})

    async def fake_post(url, headers=None, json=None, **kwargs):
        captured["url"] = url
        captured["headers"] = headers
        captured["json"] = json
        return fake_resp

    fake_client = AsyncMock()
    fake_client.post = fake_post
    fake_client.__aenter__ = AsyncMock(return_value=fake_client)
    fake_client.__aexit__ = AsyncMock(return_value=None)

    messages = [{"role": "system", "content": "你是中医助手"}, {"role": "user", "content": "我是什么体质"}]

    with patch("api.services.llm.maas_provider.httpx.AsyncClient", return_value=fake_client):
        result = asyncio.run(provider.chat(messages, temperature=0.3, max_tokens=512))

    # URL 指向 OpenAI 兼容的 chat completions 端点
    assert captured["url"] == "https://maas.example.com/v1/chat/completions"
    # 请求体格式
    payload = captured["json"]
    assert payload["model"] == "qwen2.5-72b"
    assert payload["messages"] == messages
    assert payload["temperature"] == 0.3
    assert payload["stream"] is False
    assert payload["max_tokens"] == 512
    # 认证头
    assert captured["headers"]["Authorization"] == "Bearer sk-test"
    # 返回值
    assert result["choices"][0]["message"]["content"] == "hello"


def test_chat_omits_max_tokens_when_none():
    """max_tokens=None 时不应出现在 payload 中"""
    provider = _make_provider()

    captured = {}
    fake_resp = MagicMock()
    fake_resp.raise_for_status = MagicMock()
    fake_resp.json = MagicMock(return_value={})

    async def fake_post(url, headers=None, json=None, **kwargs):
        captured["json"] = json
        return fake_resp

    fake_client = AsyncMock()
    fake_client.post = fake_post
    fake_client.__aenter__ = AsyncMock(return_value=fake_client)
    fake_client.__aexit__ = AsyncMock(return_value=None)

    with patch("api.services.llm.maas_provider.httpx.AsyncClient", return_value=fake_client):
        asyncio.run(provider.chat([{"role": "user", "content": "hi"}]))

    assert "max_tokens" not in captured["json"]


# ---------- chat_stream 流式解析 ----------

def test_chat_stream_parses_sse_content():
    """chat_stream 应从 SSE data: 行中提取 delta.content 并逐片 yield"""
    provider = _make_provider(model="qwen-test")

    # 模拟 SSE 流式响应行
    sse_lines = [
        'data: {"choices":[{"delta":{"content":"你好"}}]}',
        'data: {"choices":[{"delta":{"content":"，我是"}}]}',
        'data: {"choices":[{"delta":{"content":"中医助手"}}]}',
        'data: [DONE]',
    ]

    class FakeStreamResp:
        def raise_for_status(self): pass
        async def aiter_lines(self):
            for line in sse_lines:
                yield line

    class FakeStreamContext:
        async def __aenter__(self): return FakeStreamResp()
        async def __aexit__(self, *args): pass

    fake_client = AsyncMock()
    fake_client.stream = MagicMock(return_value=FakeStreamContext())
    fake_client.__aenter__ = AsyncMock(return_value=fake_client)
    fake_client.__aexit__ = AsyncMock(return_value=None)

    async def collect():
        chunks = []
        async for c in provider.chat_stream([{"role": "user", "content": "hi"}]):
            chunks.append(c)
        return chunks

    with patch("api.services.llm.maas_provider.httpx.AsyncClient", return_value=fake_client):
        result = asyncio.run(collect())

    assert result == ["你好", "，我是", "中医助手"]


def test_chat_stream_skips_malformed_lines():
    """chat_stream 应跳过无法解析的 SSE 行，不抛异常"""
    provider = _make_provider()

    sse_lines = [
        'data: {"choices":[{"delta":{"content":"ok"}}]}',
        'data: {invalid json}',
        '',  # 空行
        'data: {"choices":[{"delta":{}}]}',  # 无 content
        'data: [DONE]',
    ]

    class FakeStreamResp:
        def raise_for_status(self): pass
        async def aiter_lines(self):
            for line in sse_lines:
                yield line

    class FakeStreamContext:
        async def __aenter__(self): return FakeStreamResp()
        async def __aexit__(self, *args): pass

    fake_client = AsyncMock()
    fake_client.stream = MagicMock(return_value=FakeStreamContext())
    fake_client.__aenter__ = AsyncMock(return_value=fake_client)
    fake_client.__aexit__ = AsyncMock(return_value=None)

    async def collect():
        chunks = []
        async for c in provider.chat_stream([{"role": "user", "content": "hi"}]):
            chunks.append(c)
        return chunks

    with patch("api.services.llm.maas_provider.httpx.AsyncClient", return_value=fake_client):
        result = asyncio.run(collect())

    assert result == ["ok"]


# ---------- LLMService provider 切换 ----------

def test_llm_service_default_provider_is_ollama():
    """默认 provider 为 ollama，不初始化 MaaS"""
    from api.config import settings
    from api.services.llm.service import LLMService
    # 确保使用真实 settings 的默认值
    original = settings.llm_provider
    settings.llm_provider = "ollama"
    try:
        service = LLMService()
        assert service.provider == "ollama"
        assert service._maas is None
    finally:
        settings.llm_provider = original


def test_llm_service_maas_provider_initialized():
    """provider=maas 时初始化 MaasProvider"""
    from api.config import settings
    from api.services.llm.service import LLMService
    originals = {
        "llm_provider": settings.llm_provider,
        "maas_base_url": settings.maas_base_url,
        "maas_api_key": settings.maas_api_key,
        "maas_model": settings.maas_model,
    }
    settings.llm_provider = "maas"
    settings.maas_base_url = "https://maas.example.com"
    settings.maas_api_key = "sk-test"
    settings.maas_model = "qwen"
    try:
        service = LLMService()
        assert service.provider == "maas"
        assert service._maas is not None
        assert service._maas.base_url == "https://maas.example.com"
    finally:
        for k, v in originals.items():
            setattr(settings, k, v)


def test_llm_service_for_request_propagates_provider():
    """for_request 应传播 provider 和 _maas 实例"""
    from api.config import settings
    from api.services.llm.service import LLMService
    originals = {
        "llm_provider": settings.llm_provider,
        "maas_base_url": settings.maas_base_url,
        "maas_api_key": settings.maas_api_key,
        "maas_model": settings.maas_model,
    }
    settings.llm_provider = "maas"
    settings.maas_base_url = "https://maas.example.com"
    settings.maas_api_key = "sk-test"
    settings.maas_model = "qwen"
    try:
        template = LLMService()
        request_service = template.for_request()
        assert request_service.provider == "maas"
        assert request_service._maas is template._maas
    finally:
        for k, v in originals.items():
            setattr(settings, k, v)


def test_llm_service_check_available_maas_branch():
    """provider=maas 时 check_available 委托给 MaasProvider"""
    from api.config import settings
    from api.services.llm.service import LLMService
    originals = {
        "llm_provider": settings.llm_provider,
        "maas_base_url": settings.maas_base_url,
        "maas_api_key": settings.maas_api_key,
        "maas_model": settings.maas_model,
    }
    settings.llm_provider = "maas"
    settings.maas_base_url = "https://maas.example.com"
    settings.maas_api_key = "sk-test"
    settings.maas_model = "qwen"
    try:
        service = LLMService()
        # mock MaaS check_available 返回 True
        service._maas.check_available = AsyncMock(return_value=True)
        assert asyncio.run(service.check_available()) is True
    finally:
        for k, v in originals.items():
            setattr(settings, k, v)


def test_llm_service_check_available_ollama_branch():
    """provider=ollama 时 check_available 走原有 Ollama 逻辑"""
    from api.config import settings
    from api.services.llm.service import LLMService
    original = settings.llm_provider
    settings.llm_provider = "ollama"
    try:
        service = LLMService()
        assert service._maas is None
        # mock httpx 验证走 ollama 分支
        fake_resp = MagicMock()
        fake_resp.status_code = 200
        fake_client = AsyncMock()
        fake_client.get = AsyncMock(return_value=fake_resp)
        fake_client.__aenter__ = AsyncMock(return_value=fake_client)
        fake_client.__aexit__ = AsyncMock(return_value=None)
        with patch("api.services.llm.service.httpx.AsyncClient", return_value=fake_client):
            assert asyncio.run(service.check_available()) is True
    finally:
        settings.llm_provider = original