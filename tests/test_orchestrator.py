"""End-to-end orchestrator tests across deliberation topologies, fault tolerance, and session follow-ups."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

from llm_council.config import CouncilConfig
from llm_council.models import (
    CouncilRequest,
    DeliberationMode,
    EffortLevel,
    GateVerdict,
    Message,
    ProviderResponse,
    parse_seat_spec,
)
from llm_council.orchestrator import CouncilOrchestrator
from llm_council.providers.registry import MockProviderAdapter, ProviderRegistry


def _build_test_registry(cfg: CouncilConfig) -> ProviderRegistry:
    reg = ProviderRegistry(cfg)

    def claude_responder(messages: Sequence[Message], model: str | None, effort: EffortLevel) -> str:
        sys_txt = messages[0].content if messages else ""
        if "Stage 2 Blind Peer Review" in sys_txt or "Adversarial Red-Team" in sys_txt:
            return "Critique from Claude.\n\nFINAL RANKING:\n1. Proposal B\n2. Proposal A\n3. Proposal C\nGATE VERDICT: APPROVE_WITH_CHANGES"
        if "Chairman of the LLM Council" in sys_txt or "follow-up session" in sys_txt:
            return "## 1. High-Confidence Consensus\nUnified architecture synthesized."
        return "Claude Stage 1 Architecture Proposal.\n**Assumptions & Falsifiability:** Assumes <10ms RTT.\nGATE VERDICT: APPROVE"

    def codex_responder(messages: Sequence[Message], model: str | None, effort: EffortLevel) -> str:
        sys_txt = messages[0].content if messages else ""
        if "Stage 2 Blind Peer Review" in sys_txt or "Adversarial Red-Team" in sys_txt:
            return "Critique from Codex.\n\nFINAL RANKING:\n1. Proposal B\n2. Proposal A\n3. Proposal C\nGATE VERDICT: BLOCK"
        if "Chairman of the LLM Council" in sys_txt:
            return "## 1. High-Confidence Consensus\nCodex Auto-Chair Verdict."
        return "Codex Stage 1 Security-Hardened Proposal.\n**Assumptions & Falsifiability:** Zero-trust.\nGATE VERDICT: BLOCK"

    def agy_responder(messages: Sequence[Message], model: str | None, effort: EffortLevel) -> str:
        sys_txt = messages[0].content if messages else ""
        if "Stage 2 Blind Peer Review" in sys_txt or "Adversarial Red-Team" in sys_txt:
            return "Critique from Antigravity.\n\nFINAL RANKING:\n1. Proposal B\n2. Proposal A\n3. Proposal C\nGATE VERDICT: APPROVE"
        return "Antigravity Stage 1 Pragmatic Proposal.\n**Assumptions & Falsifiability:** Single-region.\nGATE VERDICT: APPROVE"

    reg.register("claude", MockProviderAdapter(claude_responder))
    reg.register("codex", MockProviderAdapter(codex_responder))
    reg.register("antigravity", MockProviderAdapter(agy_responder))
    return reg


async def test_peer_review_and_followup_continuation(tmp_path: Path) -> None:
    cfg = CouncilConfig(runs_dir=str(tmp_path / "runs"))
    reg = _build_test_registry(cfg)
    orchestrator = CouncilOrchestrator(cfg, registry=reg)

    req = CouncilRequest(
        prompt="Design a distributed rate limiter.",
        mode=DeliberationMode.PEER_REVIEW,
        seats=[
            parse_seat_spec("claude:opus@high#systems"),
            parse_seat_spec("codex@high#security"),
            parse_seat_spec("antigravity@high#simplicity"),
        ],
        chair="auto",
        cwd=str(tmp_path),
    )

    result = await orchestrator.run(req)
    assert result.synthesis.ok
    assert len(result.leaderboard) == 3
    assert result.leaderboard[0].anonymous_label == "Proposal B"
    assert result.saved_json_path and Path(result.saved_json_path).is_file()
    assert result.saved_markdown_path and Path(result.saved_markdown_path).is_file()

    # Follow-up session (`--continue`)
    followup_req = CouncilRequest(
        prompt="How should Proposal B handle Redis cluster failover?",
        continue_run_id=result.run_id,
        chair=parse_seat_spec("claude:opus@high"),
        cwd=str(tmp_path),
    )
    followup_res = await orchestrator.run(followup_req)
    assert followup_res.synthesis.ok
    assert "High-Confidence Consensus" in followup_res.synthesis.content


async def test_debate_early_stopping_on_unanimous_ranking(tmp_path: Path) -> None:
    cfg = CouncilConfig(runs_dir=str(tmp_path / "runs"))
    reg = _build_test_registry(cfg)
    orchestrator = CouncilOrchestrator(cfg, registry=reg)

    # All 3 critics rank Proposal B > Proposal A > Proposal C identically -> consensus_score == 1.0 -> early stop!
    req = CouncilRequest(
        prompt="Should we use event sourcing here?",
        mode=DeliberationMode.DEBATE,
        seats=[
            parse_seat_spec("claude@high"),
            parse_seat_spec("codex@high"),
            parse_seat_spec("antigravity@high"),
        ],
        save_run=False,
    )
    result = await orchestrator.run(req)
    assert result.early_stopped is True
    assert result.consensus_score == 1.0
    stages = {o.stage for o in result.stage_outputs}
    assert "stage2_red_team" in stages
    assert "stage3_rebuttal" not in stages


async def test_gate_mode_flags_blocking_defect(tmp_path: Path) -> None:
    plan_file = tmp_path / "plan.md"
    plan_file.write_text("# Draft Plan\nStore passwords in plaintext.", encoding="utf-8")

    cfg = CouncilConfig(runs_dir=str(tmp_path / "runs"))
    reg = _build_test_registry(cfg)
    orchestrator = CouncilOrchestrator(cfg, registry=reg)

    req = CouncilRequest(
        prompt="Audit draft security plan.",
        mode=DeliberationMode.GATE,
        seats=[parse_seat_spec("claude"), parse_seat_spec("codex"), parse_seat_spec("antigravity")],
        context_files=["plan.md"],
        cwd=str(tmp_path),
        save_run=False,
    )
    result = await orchestrator.run(req)
    assert result.gate_summary is not None
    assert result.gate_summary.overall_verdict == GateVerdict.BLOCK
    assert result.gate_summary.block_count >= 1


async def test_moa_mode_and_degraded_seat_fault_tolerance(tmp_path: Path) -> None:
    cfg = CouncilConfig(runs_dir=str(tmp_path / "runs"))
    reg = _build_test_registry(cfg)

    def failing_responder(messages: Sequence[Message], model: str | None, effort: EffortLevel) -> ProviderResponse:
        return ProviderResponse(
            provider="openrouter",
            model=model or "free-model",
            effort=effort,
            ok=False,
            error="HTTP 429 rate limit exceeded",
        )

    reg.register("openrouter", MockProviderAdapter(failing_responder))
    orchestrator = CouncilOrchestrator(cfg, registry=reg)

    req = CouncilRequest(
        prompt="Design a lock-free ring buffer.",
        mode=DeliberationMode.MOA,
        seats=[
            parse_seat_spec("openrouter:deepseek/deepseek-r1:free"),
            parse_seat_spec("claude"),
            parse_seat_spec("antigravity"),
        ],
        # Even if the preferred chair is the failing provider, fallback chair succeeds!
        chair=parse_seat_spec("openrouter:deepseek/deepseek-r1:free"),
        moa_layers=2,
        save_run=False,
    )
    result = await orchestrator.run(req)
    assert len(result.degraded_seats) == 1
    assert "429" in result.degraded_seats[0]
    assert result.synthesis.ok
    assert result.resolved_chair.provider in ("claude", "antigravity")


async def test_per_seat_live_progress_events_and_chair_fallback(tmp_path: Path) -> None:
    cfg = CouncilConfig(runs_dir=str(tmp_path / "runs"))
    reg = _build_test_registry(cfg)

    def failing_responder(messages: Sequence[Message], model: str | None, effort: EffortLevel) -> ProviderResponse:
        return ProviderResponse(
            provider="openrouter",
            model=model or "free-model",
            effort=effort,
            ok=False,
            error="HTTP 429 rate limit exceeded\nsecond line ignored",
            latency_sec=0.4,
        )

    reg.register("openrouter", MockProviderAdapter(failing_responder))

    events: list[tuple[str, str]] = []
    orchestrator = CouncilOrchestrator(cfg, registry=reg, on_event=lambda p, d: events.append((p, d)))

    req = CouncilRequest(
        prompt="Evaluate consensus protocols.",
        mode=DeliberationMode.PEER_REVIEW,
        seats=[
            parse_seat_spec("claude:opus@high#systems"),
            parse_seat_spec("codex@high#security"),
            parse_seat_spec("openrouter:deepseek/deepseek-r1:free"),
        ],
        chair=parse_seat_spec("openrouter:deepseek/deepseek-r1:free"),
        save_run=False,
    )
    result = await orchestrator.run(req)
    assert result.synthesis.ok

    seat_starts = [d for p, d in events if p == "seat_start"]
    seat_dones = [d for p, d in events if p == "seat_done"]
    seat_errors = [d for p, d in events if p == "seat_error"]

    # Stage 1: 3 seats started (2 done, 1 error)
    assert any("[Stage 1] Starting claude:opus@high#systems" in d for d in seat_starts)
    assert any("[Stage 1] (1/3)" in d for d in seat_dones + seat_errors)
    assert any("[Stage 1] (3/3)" in d for d in seat_dones + seat_errors)
    assert any("[Stage 1]" in d and "HTTP 429 rate limit exceeded" in d and "second line" not in d for d in seat_errors)

    # Stage 2: 2 healthy seats reviewed
    assert any("[Stage 2] (1/2)" in d for d in seat_dones)
    assert any("[Stage 2] (2/2)" in d for d in seat_dones)

    # Stage 3 Chair: preferred openrouter fails, then falls back cleanly
    assert any("[Stage 3 Chair] Starting openrouter:" in d for d in seat_starts)
    assert any("[Stage 3 Chair]" in d and "failed in" in d for d in seat_errors)
    assert any("[Stage 3 Chair] Falling back to" in d for d in seat_starts)
    assert any("[Stage 3 Chair]" in d and "finished in" in d for d in seat_dones)
