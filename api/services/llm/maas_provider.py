# -*- coding: utf-8 -*-
"""
华为云 MaaS 大模型适配器

华为云 MaaS（Model as a Service）提供 OpenAI 兼容的 Chat Completions API。
- 文档: https://support.huaweicloud.com/api-maas/api-maas-0002.html
- 认证: HTTP 头 Authorization: Bearer <api_key>
- 接口: POST /v1/chat/completions（OpenAI 兼容）
- 流式: 同一接口 stream=true，返回 SSE data: <json>\\n\\n

设计要点：
1. 与 Ollama 适配器解耦，独立类，便于单测与替换。
2. 仅依赖 httpx（已在 requirements 中），不引入 OpenAI SDK 减少依赖。
3. 错误处理：连接/超时/HTTP 错误均捕获并日志，由上层决定是否回退。
4. check_available 用 GET /v1/models 探活，5s 超时。
"""
import json
import logging
from typing import AsyncIterator, Optional

import httpx

from api.config import settings

logger = logging.getLogger(__name__)


class MaasProvider:
    """华为云 MaaS 大模型供应商（OpenAI 兼容接口）"""

    def __init__(self):
        self.base_url = (settings.maas_base_url or "").rstrip("/")
        self.api_key = settings.maas_api_key or ""
        self.model = settings.maas_model or ""

    def _headers(self) -> dict:
        """构造请求头（Bearer token 认证）"""
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

    async def check_available(self) -> bool:
        """检查 MaaS 服务是否可用

        通过 GET /v1/models 探活；未配置 base_url/api_key 时直接返回 False，
        避免在本地开发环境产生无意义的网络请求。
        """
        if not self.base_url or not self.api_key:
            return False
        try:
            async with httpx.AsyncClient(timeout=5) as client:
                resp = await client.get(
                    f"{self.base_url}/v1/models",
                    headers=self._headers(),
                )
                return resp.status_code == 200
        except Exception as e:
            logger.warning(f"[MaaS] 连接检查失败: {e}")
            return False

    async def chat(
        self,
        messages: list[dict],
        *,
        stream: bool = False,
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
    ) -> dict | AsyncIterator:
        """发送聊天请求（OpenAI 兼容格式）

        Args:
            messages: 消息列表 [{"role": "system", "content": "..."}, ...]
            stream: 是否流式输出
            temperature: 采样温度
            max_tokens: 最大生成 token 数

        Returns:
            stream=False: 返回完整 JSON 响应 dict
            stream=True: 返回异步迭代器，逐行产出 SSE data 负载字符串
        """
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "stream": stream,
        }
        if max_tokens:
            payload["max_tokens"] = max_tokens

        async with httpx.AsyncClient(timeout=30) as client:
            resp = await client.post(
                f"{self.base_url}/v1/chat/completions",
                headers=self._headers(),
                json=payload,
            )
            resp.raise_for_status()
            if stream:
                return self._iter_sse_payload(resp)
            return resp.json()

    async def _iter_sse_payload(self, resp) -> AsyncIterator[str]:
        """从已完成的响应中按行解析 SSE 负载（保留以兼容旧调用）"""
        async for line in resp.aiter_lines():
            if line.startswith("data: ") and line.strip() != "data: [DONE]":
                yield line[6:]  # 去掉 "data: " 前缀

    async def chat_stream(
        self,
        messages: list[dict],
        *,
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
    ) -> AsyncIterator[str]:
        """流式聊天，逐 token 返回文本内容

        与 Ollama 的 _ollama_stream 行为对齐：只 yield 文本片段，
        由上层拼接后做安全校验。SSE 行格式：
            data: {"choices":[{"delta":{"content":"片段"}}]}
            data: [DONE]
        """
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "stream": True,
        }
        if max_tokens:
            payload["max_tokens"] = max_tokens

        async with httpx.AsyncClient(timeout=60) as client:
            async with client.stream(
                "POST",
                f"{self.base_url}/v1/chat/completions",
                headers=self._headers(),
                json=payload,
            ) as resp:
                resp.raise_for_status()
                async for line in resp.aiter_lines():
                    if not line.startswith("data: "):
                        continue
                    if line.strip() == "data: [DONE]":
                        break
                    try:
                        chunk = json.loads(line[6:])
                        delta = chunk.get("choices", [{}])[0].get("delta", {})
                        content = delta.get("content", "")
                        if content:
                            yield content
                    except json.JSONDecodeError:
                        continue