"""OpenAI-compatible async HTTP adapter for Ollama, OpenRouter (:free), Groq, and Cerebras."""

from __future__ import annotations

import asyncio
import time
from pathlib import Path
from typing import Any, Sequence

import httpx

from llm_council.config import ProviderSettings
from llm_council.models import EffortLevel, Message, ProviderResponse, RepoAccessMode
from llm_council.providers.base import (
    ProviderAdapter,
    ProviderHealth,
    effort_reasoning_preamble,
)


HTTP_REASONING_EFFORT_MAP: dict[EffortLevel, str] = {
    EffortLevel.LOW: "low",
    EffortLevel.MEDIUM: "medium",
    EffortLevel.HIGH: "high",
    EffortLevel.XHIGH: "high",
    EffortLevel.MAX: "high",
    EffortLevel.ULTRA: "high",
}

_REASONING_MODEL_HINTS = ("r1", "qwq", "qwen3", "o1", "o3", "o4", "gpt-5", "thinking", "reason")


def _supports_native_reasoning_param(model_name: str) -> bool:
    lowered = model_name.lower()
    return any(h in lowered for h in _REASONING_MODEL_HINTS)


class OpenAICompatAdapter(ProviderAdapter):
    """Unified async HTTP adapter for Ollama, OpenRouter, Groq, and Cerebras."""

    def __init__(
        self,
        name: str,
        settings: ProviderSettings,
        api_key: str | None = None,
        requires_api_key: bool = True,
    ) -> None:
        super().__init__(settings)
        self.name = name
        self.api_key = api_key
        self.requires_api_key = requires_api_key
        self.base_url = (settings.base_url or "http://localhost:11434/v1").rstrip("/")

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        if self.name == "openrouter":
            headers["HTTP-Referer"] = "https://github.com/Jack/LLM-Council"
            headers["X-Title"] = "LLM-Council"
        return headers

    async def _discover_ollama_default_model(self) -> str | None:
        models = await self.list_models()
        for m in models:
            if "embed" not in m.lower():
                return m
        return models[0] if models else None

    @staticmethod
    def _inject_effort_guidance(messages: Sequence[Message], effort: EffortLevel) -> list[dict[str, str]]:
        guidance = effort_reasoning_preamble(effort)
        payload_msgs: list[dict[str, str]] = []
        injected = False
        for m in messages:
            if m.role == "system" and not injected:
                payload_msgs.append({"role": "system", "content": f"{m.content}\n\n[Reasoning Effort: {effort.value.upper()}]\n{guidance}"})
                injected = True
            else:
                payload_msgs.append({"role": m.role, "content": m.content})
        if not injected:
            payload_msgs.insert(0, {"role": "system", "content": f"[Reasoning Effort: {effort.value.upper()}]\n{guidance}"})
        return payload_msgs

    async def generate(
        self,
        messages: Sequence[Message],
        model: str | None = None,
        effort: EffortLevel = EffortLevel.HIGH,
        repo_access: RepoAccessMode = RepoAccessMode.NONE,
        cwd: str | Path | None = None,
        timeout_sec: float | None = None,
    ) -> ProviderResponse:
        effective_model = model or self.settings.default_model
        if not effective_model and self.name == "ollama":
            effective_model = await self._discover_ollama_default_model()

        if not effective_model:
            return ProviderResponse(
                provider=self.name,
                model="unspecified",
                effort=effort,
                ok=False,
                error=(
                    f"No model specified or discovered for '{self.name}'. "
                    + ("Run `ollama pull <model>` first." if self.name == "ollama" else "Specify `provider:model`.")
                ),
            )

        if self.requires_api_key and not self.api_key:
            env_hint = self.settings.api_key_env or f"{self.name.upper()}_API_KEY"
            return ProviderResponse(
                provider=self.name,
                model=effective_model,
                effort=effort,
                ok=False,
                error=f"Missing API key for '{self.name}'. Set environment variable `{env_hint}` or run `council configure`.",
            )

        payload: dict[str, Any] = {
            "model": effective_model,
            "messages": self._inject_effort_guidance(messages, effort),
        }
        if self.name in ("openrouter", "groq", "cerebras") and _supports_native_reasoning_param(effective_model):
            payload["reasoning_effort"] = HTTP_REASONING_EFFORT_MAP[effort]

        url = f"{self.base_url}/chat/completions"
        timeout = timeout_sec or self.settings.timeout_sec
        start = time.perf_counter()

        async with httpx.AsyncClient(timeout=timeout) as client:
            max_attempts = 3
            last_error = ""
            for attempt in range(max_attempts):
                try:
                    resp = await client.post(url, headers=self._headers(), json=payload)
                except httpx.HTTPError as exc:
                    last_error = f"HTTP error contacting {self.name}: {exc}"
                    if attempt < max_attempts - 1:
                        await asyncio.sleep(1.5 * (attempt + 1))
                        continue
                    return ProviderResponse(
                        provider=self.name,
                        model=effective_model,
                        effort=effort,
                        latency_sec=time.perf_counter() - start,
                        ok=False,
                        error=last_error,
                    )

                # If provider rejects `reasoning_effort` parameter, strip and retry immediately
                if resp.status_code == 400 and "reasoning_effort" in payload:
                    payload.pop("reasoning_effort", None)
                    continue

                # Retry rate limits (common on OpenRouter :free) and transient 5xx
                if resp.status_code in (429, 502, 503, 504) and attempt < max_attempts - 1:
                    await asyncio.sleep(2.0 * (2**attempt))
                    continue

                if resp.status_code >= 400:
                    return ProviderResponse(
                        provider=self.name,
                        model=effective_model,
                        effort=effort,
                        latency_sec=time.perf_counter() - start,
                        ok=False,
                        error=f"{self.name} HTTP {resp.status_code}: {resp.text[:600]}",
                    )

                data = resp.json()
                choices = data.get("choices") or []
                if not choices:
                    return ProviderResponse(
                        provider=self.name,
                        model=effective_model,
                        effort=effort,
                        latency_sec=time.perf_counter() - start,
                        ok=False,
                        error=f"{self.name} returned empty choices: {str(data)[:500]}",
                    )

                msg_obj = choices[0].get("message") or {}
                content = str(msg_obj.get("content") or "").strip()
                usage = data.get("usage") or {}
                return ProviderResponse(
                    provider=self.name,
                    model=effective_model,
                    effort=effort,
                    content=content,
                    latency_sec=time.perf_counter() - start,
                    ok=bool(content),
                    error=None if content else f"{self.name} returned empty message content.",
                    metadata={"usage": usage} if usage else {},
                )

        return ProviderResponse(
            provider=self.name,
            model=effective_model,
            effort=effort,
            latency_sec=time.perf_counter() - start,
            ok=False,
            error=last_error or f"{self.name} request failed after retries.",
        )

    async def list_models(self) -> list[str]:
        try:
            async with httpx.AsyncClient(timeout=10.0) as client:
                if self.name == "ollama":
                    ollama_root = self.base_url[:-3] if self.base_url.endswith("/v1") else self.base_url
                    resp = await client.get(f"{ollama_root}/api/tags")
                    if resp.status_code == 200:
                        items = resp.json().get("models") or []
                        return [str(m.get("name")) for m in items if m.get("name")]
                    return []

                if self.requires_api_key and not self.api_key:
                    return [self.settings.default_model] if self.settings.default_model else []

                resp = await client.get(f"{self.base_url}/models", headers=self._headers())
                if resp.status_code == 200:
                    raw_models = resp.json().get("data") or []
                    ids = [str(m.get("id")) for m in raw_models if m.get("id")]
                    if self.name == "openrouter":
                        free_ids = [mid for mid in ids if mid.endswith(":free")]
                        return free_ids[:40] if free_ids else ids[:25]
                    return ids[:30]
        except Exception:
            pass
        return [self.settings.default_model] if self.settings.default_model else []

    async def healthcheck(self) -> ProviderHealth:
        if self.name == "ollama":
            models = await self.list_models()
            if models:
                return ProviderHealth(
                    provider=self.name,
                    available=True,
                    detail=f"Ollama daemon reachable ({len(models)} local model(s) pulled)",
                    binary_or_url=self.base_url,
                    sample_models=models[:6],
                )
            # Check if daemon responds even with 0 pulled models
            try:
                ollama_root = self.base_url[:-3] if self.base_url.endswith("/v1") else self.base_url
                async with httpx.AsyncClient(timeout=5.0) as client:
                    resp = await client.get(f"{ollama_root}/api/tags")
                if resp.status_code == 200:
                    return ProviderHealth(
                        provider=self.name,
                        available=False,
                        detail="Ollama daemon running, but 0 models pulled (`ollama pull qwen2.5-coder:7b`).",
                        binary_or_url=self.base_url,
                    )
            except Exception:
                pass
            return ProviderHealth(
                provider=self.name,
                available=False,
                detail=f"Ollama daemon not reachable at {self.base_url} (start Ollama or run `ollama serve`).",
                binary_or_url=self.base_url,
            )

        env_name = self.settings.api_key_env or f"{self.name.upper()}_API_KEY"
        if self.requires_api_key and not self.api_key:
            return ProviderHealth(
                provider=self.name,
                available=False,
                detail=f"API key not set (`{env_name}`). Free tier supported once configured.",
                binary_or_url=self.base_url,
                sample_models=[self.settings.default_model] if self.settings.default_model else [],
            )

        models = await self.list_models()
        return ProviderHealth(
            provider=self.name,
            available=True,
            detail=f"API key configured (`{env_name}`)" + (f", {len(models)} models listed" if models else ""),
            binary_or_url=self.base_url,
            sample_models=models[:6],
        )
