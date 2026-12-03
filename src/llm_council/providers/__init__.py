"""Provider adapters for subscription CLIs and free/local HTTP endpoints."""

from llm_council.providers.antigravity_cli import AntigravityCliAdapter
from llm_council.providers.base import ProviderAdapter, ProviderHealth
from llm_council.providers.claude_cli import ClaudeCliAdapter
from llm_council.providers.codex_cli import CodexCliAdapter
from llm_council.providers.openai_compat import OpenAICompatAdapter
from llm_council.providers.registry import MockProviderAdapter, ProviderRegistry

__all__ = [
    "AntigravityCliAdapter",
    "ClaudeCliAdapter",
    "CodexCliAdapter",
    "MockProviderAdapter",
    "OpenAICompatAdapter",
    "ProviderAdapter",
    "ProviderHealth",
    "ProviderRegistry",
]
