"""Provider registry mapping provider IDs to configured adapter instances."""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Sequence

from llm_council.config import CouncilConfig, ProviderSettings
from llm_council.models import EffortLevel, Message, ProviderResponse, RepoAccessMode
from llm_council.providers.antigravity_cli import AntigravityCliAdapter
from llm_council.providers.base import ProviderAdapter, ProviderHealth
from llm_council.providers.claude_cli import ClaudeCliAdapter
from llm_council.providers.codex_cli import CodexCliAdapter
from llm_council.providers.openai_compat import OpenAICompatAdapter


class MockProviderAdapter(ProviderAdapter):
    """Deterministic in-memory provider used for unit and integration testing."""

    name = "mock"

    def __init__(
        self,
        responder: Callable[[Sequence[Message], str | None, EffortLevel], str | ProviderResponse] | None = None,
    ) -> None:
        super().__init__(ProviderSettings(default_model="mock-v1"))
        self._responder = responder

    async def generate(
        self,
        messages: Sequence[Message],
        model: str | None = None,
        effort: EffortLevel = EffortLevel.HIGH,
        repo_access: RepoAccessMode = RepoAccessMode.NONE,
        cwd: str | Path | None = None,
        timeout_sec: float | None = None,
    ) -> ProviderResponse:
        eff_model = model or "mock-v1"
        if self._responder is not None:
            out = self._responder(messages, eff_model, effort)
            if isinstance(out, ProviderResponse):
                return out
            return ProviderResponse(provider=self.name, model=eff_model, effort=effort, content=out, latency_sec=0.01)

        last_user = next((m.content for m in reversed(messages) if m.role == "user"), "")
        return ProviderResponse(
            provider=self.name,
            model=eff_model,
            effort=effort,
            content=f"Mock response ({eff_model}@{effort.value}): {last_user[:120]}",
            latency_sec=0.01,
        )

    async def healthcheck(self) -> ProviderHealth:
        return ProviderHealth(provider=self.name, available=True, detail="Mock provider ready", sample_models=["mock-v1"])


class ProviderRegistry:
    """Instantiates and caches provider adapters for a given `CouncilConfig`."""

    def __init__(self, config: CouncilConfig) -> None:
        self.config = config
        self._adapters: dict[str, ProviderAdapter] = {}

    def register(self, name: str, adapter: ProviderAdapter) -> None:
        self._adapters[name] = adapter

    def get(self, provider: str) -> ProviderAdapter:
        key = provider.lower().strip()
        if key in self._adapters:
            return self._adapters[key]

        settings = self.config.providers.get(key, ProviderSettings())
        adapter: ProviderAdapter
        if key == "claude":
            adapter = ClaudeCliAdapter(settings)
        elif key == "codex":
            adapter = CodexCliAdapter(settings)
        elif key == "antigravity":
            adapter = AntigravityCliAdapter(settings)
        elif key == "ollama":
            adapter = OpenAICompatAdapter(
                name="ollama",
                settings=settings,
                api_key=None,
                requires_api_key=False,
            )
        elif key in ("openrouter", "groq", "cerebras"):
            adapter = OpenAICompatAdapter(
                name=key,
                settings=settings,
                api_key=self.config.get_api_key(key),
                requires_api_key=True,
            )
        elif key == "mock":
            adapter = MockProviderAdapter()
        else:
            raise ValueError(f"Unsupported provider '{provider}'.")

        self._adapters[key] = adapter
        return adapter

    async def check_all_health(self) -> list[ProviderHealth]:
        import asyncio

        names = ["claude", "codex", "antigravity", "ollama", "openrouter", "groq", "cerebras"]
        tasks = [self.get(n).healthcheck() for n in names]
        return list(await asyncio.gather(*tasks))
