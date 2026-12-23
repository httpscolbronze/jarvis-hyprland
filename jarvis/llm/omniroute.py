"""Async client for OmniRoute's OpenAI-compatible /v1 gateway."""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any

import httpx

from jarvis.config import OmniRouteConfig


_RETRYABLE_STATUS = {429, 502, 503, 504}


class OmniRouteError(RuntimeError):
    """Raised when the OmniRoute gateway fails or returns an invalid payload."""


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments_json: str

    def parsed_arguments(self) -> dict[str, Any]:
        if not self.arguments_json.strip():
            return {}
        try:
            data = json.loads(self.arguments_json)
            return data if isinstance(data, dict) else {}
        except json.JSONDecodeError:
            return {}


@dataclass(frozen=True)
class ChatCompletionResponse:
    content: str
    model: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    finish_reason: str = "stop"
    latency_ms: float = 0.0
    usage: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class OmniRouteHealth:
    reachable: bool
    base_url: str
    latency_ms: float
    models: list[str] = field(default_factory=list)
    error: str = ""


class OmniRouteClient:
    """Talks to self-hosted or remote OmniRoute via OpenAI-compatible /v1 endpoints."""

    def __init__(
        self,
        cfg: OmniRouteConfig,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
        max_retries: int = 2,
    ) -> None:
        self.cfg = cfg
        self.max_retries = max_retries
        self._client = httpx.AsyncClient(
            base_url=cfg.normalized_base_url,
            timeout=httpx.Timeout(cfg.timeout_seconds),
            transport=transport,
        )

    async def aclose(self) -> None:
        await self._client.aclose()

    async def __aenter__(self) -> OmniRouteClient:
        return self

    async def __aexit__(self, *args: object) -> None:
        await self.aclose()

    def _headers(self, *, no_cache: bool = False, request_id: str | None = None) -> dict[str, str]:
        headers = {
            "Content-Type": "application/json",
            "X-Request-Id": request_id or uuid.uuid4().hex,
        }
        if self.cfg.api_key:
            headers["Authorization"] = f"Bearer {self.cfg.api_key}"
        if no_cache:
            headers["X-OmniRoute-No-Cache"] = "true"
        return headers

    async def list_models(self) -> list[str]:
        try:
            resp = await self._client.get("/models", headers=self._headers())
            resp.raise_for_status()
            body = resp.json()
        except httpx.HTTPError as exc:
            raise OmniRouteError(f"Failed to query OmniRoute /models: {exc}") from exc
        except ValueError as exc:
            raise OmniRouteError(f"Invalid JSON from OmniRoute /models: {exc}") from exc

        data = body.get("data", []) if isinstance(body, dict) else []
        return [str(item["id"]) for item in data if isinstance(item, dict) and "id" in item]

    async def health_check(self) -> OmniRouteHealth:
        start = time.perf_counter()
        try:
            models = await self.list_models()
            elapsed = (time.perf_counter() - start) * 1000.0
            return OmniRouteHealth(
                reachable=True,
                base_url=self.cfg.normalized_base_url,
                latency_ms=round(elapsed, 1),
                models=models,
            )
        except OmniRouteError as exc:
            elapsed = (time.perf_counter() - start) * 1000.0
            return OmniRouteHealth(
                reachable=False,
                base_url=self.cfg.normalized_base_url,
                latency_ms=round(elapsed, 1),
                error=str(exc),
            )

    async def chat_completion(
        self,
        messages: list[dict[str, Any]],
        *,
        model: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.2,
        no_cache: bool | None = None,
    ) -> ChatCompletionResponse:
        chosen_model = model or self.cfg.model
        bypass_cache = self.cfg.disable_cache_for_tools if no_cache is None else no_cache
        if tools:
            bypass_cache = True if self.cfg.disable_cache_for_tools else bypass_cache

        payload: dict[str, Any] = {
            "model": chosen_model,
            "messages": messages,
            "temperature": temperature,
            "stream": False,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"

        req_id = uuid.uuid4().hex
        start = time.perf_counter()
        last_error: Exception | None = None

        for attempt in range(self.max_retries + 1):
            try:
                resp = await self._client.post(
                    "/chat/completions",
                    headers=self._headers(no_cache=bypass_cache, request_id=req_id),
                    json=payload,
                )
                if resp.status_code in _RETRYABLE_STATUS and attempt < self.max_retries:
                    await asyncio.sleep(0.25 * (2**attempt))
                    continue
                if resp.status_code >= 400:
                    raise OmniRouteError(
                        f"OmniRoute returned HTTP {resp.status_code}: {resp.text[:300]}"
                    )
                body = resp.json()
                break
            except (httpx.ConnectError, httpx.TimeoutException) as exc:
                last_error = exc
                if attempt < self.max_retries:
                    await asyncio.sleep(0.25 * (2**attempt))
                    continue
                raise OmniRouteError(f"OmniRoute unreachable at {self.cfg.normalized_base_url}: {exc}") from exc
            except ValueError as exc:
                raise OmniRouteError(f"Invalid JSON from OmniRoute /chat/completions: {exc}") from exc
        else:
            raise OmniRouteError(f"OmniRoute request failed after retries: {last_error}")

        elapsed = (time.perf_counter() - start) * 1000.0
        choices = body.get("choices") or []
        if not choices:
            raise OmniRouteError("OmniRoute returned empty choices array")

        choice = choices[0]
        msg = choice.get("message") or {}
        raw_calls = msg.get("tool_calls") or []
        tool_calls = [
            ToolCall(
                id=str(tc.get("id") or uuid.uuid4().hex[:8]),
                name=str((tc.get("function") or {}).get("name", "")),
                arguments_json=str((tc.get("function") or {}).get("arguments", "{}")),
            )
            for tc in raw_calls
            if isinstance(tc, dict)
        ]

        return ChatCompletionResponse(
            content=str(msg.get("content") or ""),
            model=str(body.get("model") or chosen_model),
            tool_calls=tool_calls,
            finish_reason=str(choice.get("finish_reason") or "stop"),
            latency_ms=round(elapsed, 1),
            usage=body.get("usage") or {},
        )

    async def stream_chat_deltas(
        self,
        messages: list[dict[str, Any]],
        *,
        model: str | None = None,
        temperature: float = 0.2,
        no_cache: bool = True,
    ) -> AsyncIterator[str]:
        """Yield text token deltas from OmniRoute's SSE /chat/completions stream."""
        chosen_model = model or self.cfg.model
        payload = {
            "model": chosen_model,
            "messages": messages,
            "temperature": temperature,
            "stream": True,
        }
        try:
            async with self._client.stream(
                "POST",
                "/chat/completions",
                headers=self._headers(no_cache=no_cache),
                json=payload,
            ) as resp:
                if resp.status_code >= 400:
                    text = (await resp.aread()).decode("utf-8", errors="replace")
                    raise OmniRouteError(f"OmniRoute stream HTTP {resp.status_code}: {text[:300]}")
                async for line in resp.aiter_lines():
                    if not line or not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue
                    choices = chunk.get("choices") or []
                    if not choices:
                        continue
                    delta = choices[0].get("delta") or {}
                    if piece := delta.get("content"):
                        yield str(piece)
        except httpx.HTTPError as exc:
            raise OmniRouteError(f"OmniRoute stream error: {exc}") from exc
