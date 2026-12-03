"""Tests for seat spec parsing, seat expansion, and cross-provider effort flag mapping."""

from __future__ import annotations

import pytest

from llm_council.config import ProviderSettings
from llm_council.models import (
    EffortLevel,
    Message,
    RepoAccessMode,
    expand_seats,
    parse_seat_spec,
)
from llm_council.providers.antigravity_cli import (
    AntigravityCliAdapter,
    model_has_baked_effort,
    resolve_antigravity_model,
)
from llm_council.providers.claude_cli import ClaudeCliAdapter, resolve_claude_model_name
from llm_council.providers.codex_cli import CodexCliAdapter, resolve_codex_model_name
from llm_council.providers.openai_compat import OpenAICompatAdapter


def test_parse_seat_spec_preserves_colons_in_model_ids() -> None:
    s1 = parse_seat_spec("openrouter:deepseek/deepseek-r1:free@max#systems")
    assert s1.provider == "openrouter"
    assert s1.model == "deepseek/deepseek-r1:free"
    assert s1.effort == EffortLevel.MAX
    assert s1.lens == "systems"

    s2 = parse_seat_spec("ollama:qwen2.5-coder:14b@medium#simplicity")
    assert s2.provider == "ollama"
    assert s2.model == "qwen2.5-coder:14b"
    assert s2.effort == EffortLevel.MEDIUM
    assert s2.lens == "simplicity"

    s3 = parse_seat_spec("agy", default_effort=EffortLevel.LOW)
    assert s3.provider == "antigravity"
    assert s3.model is None
    assert s3.effort == EffortLevel.LOW


def test_parse_seat_spec_rejects_unknown_provider_or_effort() -> None:
    with pytest.raises(ValueError, match="Unknown provider"):
        parse_seat_spec("foobar:v1")
    with pytest.raises(ValueError, match="Invalid effort"):
        parse_seat_spec("claude:opus@turbo")


def test_expand_seats_scales_up_with_distinct_lenses() -> None:
    base = [parse_seat_spec("claude:sonnet"), parse_seat_spec("codex")]
    expanded = expand_seats(base, num_members=5)
    assert len(expanded) == 5
    assert [s.seat_id for s in expanded] == ["seat-1", "seat-2", "seat-3", "seat-4", "seat-5"]
    # Every expanded seat gets a distinct lens across the first 5 default lenses
    assert len({s.lens for s in expanded}) == 5


def test_claude_cli_effort_and_repo_access_flags() -> None:
    adapter = ClaudeCliAdapter(ProviderSettings(default_model="sonnet"))
    args_none = adapter.build_args(model="opus", effort=EffortLevel.MAX, repo_access=RepoAccessMode.NONE)
    assert "--effort" in args_none
    assert args_none[args_none.index("--effort") + 1] == "max"
    assert args_none[args_none.index("--model") + 1] == "opus"
    assert "--tools" in args_none
    assert args_none[args_none.index("--tools") + 1] == ""

    args_ro = adapter.build_args(model=None, effort=EffortLevel.MEDIUM, repo_access=RepoAccessMode.READ_ONLY)
    assert args_ro[args_ro.index("--model") + 1] == "sonnet"
    assert args_ro[args_ro.index("--permission-mode") + 1] == "plan"
    assert args_ro[args_ro.index("--tools") + 1] == "Read,Glob,Grep"


def test_codex_cli_effort_flags() -> None:
    adapter = CodexCliAdapter(ProviderSettings())
    cached = ["gpt-6.2-sol", "gpt-6.2-astra", "gpt-6.1-terra", "gpt-6.1-sol"]
    assert resolve_codex_model_name("sol", cached_slugs=cached) == "gpt-6.2-sol"
    assert resolve_codex_model_name("astra", cached_slugs=cached) == "gpt-6.2-astra"
    assert resolve_codex_model_name("terra", cached_slugs=cached) == "gpt-6.1-terra"
    assert resolve_codex_model_name("6.1-sol", cached_slugs=cached) == "gpt-6.1-sol"
    assert resolve_codex_model_name("gpt-5.6-luna", cached_slugs=cached) == "gpt-5.6-luna"

    args = adapter.build_args(model="astra", effort_value="ultra", cached_slugs=cached)
    assert 'model_reasoning_effort="ultra"' in args
    assert "gpt-6.2-astra" in args
    assert "--sandbox" in args and "read-only" in args
    assert args[-1] == "-"


def test_claude_and_antigravity_family_shorthands() -> None:
    assert resolve_claude_model_name("opus") == "opus"
    assert resolve_claude_model_name("opus-4.8") == "claude-opus-4-8"
    assert resolve_claude_model_name("sonnet-5.5") == "claude-sonnet-5-5"

    assert resolve_antigravity_model("neon", EffortLevel.XHIGH) == "gemini-4-neon-xhigh"
    assert resolve_antigravity_model("neon", EffortLevel.MAX) == "gemini-4-neon-xhigh"
    # Carbon caps at high -> clamps max/xhigh cleanly to gemini-4-carbon-high
    assert resolve_antigravity_model("carbon", EffortLevel.MAX) == "gemini-4-carbon-high"
    assert resolve_antigravity_model("hydron", EffortLevel.HIGH) == "gemini-4-hydrogen-high"
    assert resolve_antigravity_model("gemini-4-neon-low", EffortLevel.HIGH) == "gemini-4-neon-low"


def test_antigravity_cli_omits_effort_when_baked_into_model() -> None:
    assert model_has_baked_effort("Gemini 3.1 Pro (High)") is True
    assert model_has_baked_effort("gemini-3.1-pro-low") is True
    assert model_has_baked_effort("gemini-3.1-pro") is False

    adapter = AntigravityCliAdapter(ProviderSettings())
    args_baked = adapter.build_args(model="Gemini 3.1 Pro (High)", effort=EffortLevel.HIGH)
    assert "--effort" not in args_baked
    assert "--mode" not in args_baked
    assert "--input-format" in args_baked and "stream-json" in args_baked
    assert "--output-format" in args_baked

    args_plain = adapter.build_args(model="gemini-3.1-pro", effort=EffortLevel.LOW)
    assert "--effort" in args_plain
    assert args_plain[args_plain.index("--effort") + 1] == "low"

    # Verify NDJSON stream-json result extraction
    ndjson = (
        '{"event":"init","conversation_id":"abc"}\n'
        '{"event":"step_update","step_update":{"step_type":"agent_response","text_delta":"Hel"}}\n'
        '{"event":"step_update","step_update":{"step_type":"agent_response","text_delta":"lo"}}\n'
        '{"event":"result","result":{"status":"SUCCESS","response":"Hello world\\n","usage":{"total_tokens":42}}}\n'
    )
    text, meta = adapter._clean_output(ndjson)
    assert text == "Hello world"
    assert meta["status"] == "SUCCESS"
    assert meta["usage"]["total_tokens"] == 42


def test_openai_compat_effort_guidance_injection() -> None:
    msgs = [
        Message(role="system", content="Base system prompt."),
        Message(role="user", content="Solve X."),
    ]
    injected = OpenAICompatAdapter._inject_effort_guidance(msgs, EffortLevel.MAX)
    assert len(injected) == 2
    assert "[Reasoning Effort: MAX]" in injected[0]["content"]
    assert "first-principles" in injected[0]["content"]
