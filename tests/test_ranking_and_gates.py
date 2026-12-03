"""Tests for blind shuffling, ranking extraction, self-vote-excluded Borda scores, and Decision Gates."""

from __future__ import annotations

from llm_council.models import (
    EffortLevel,
    GateVerdict,
    ProviderResponse,
    SeatSpec,
    StageOutput,
)
from llm_council.ranking import (
    assign_anonymous_labels,
    calculate_aggregate_rankings,
    parse_gate_verdict,
    parse_ranking_from_text,
    select_auto_chair,
    summarize_gate_votes,
)


def _make_stage_output(seat_id: str, provider: str, content: str, anon: str | None = None) -> StageOutput:
    seat = SeatSpec(provider=provider, model="v1", effort=EffortLevel.HIGH, seat_id=seat_id)
    resp = ProviderResponse(provider=provider, model="v1", effort=EffortLevel.HIGH, content=content)
    return StageOutput(seat=seat, stage="stage1_proposal", anonymous_label=anon, response=resp)


def test_parse_ranking_from_text_handles_varied_formats() -> None:
    valid = ["Proposal A", "Proposal B", "Proposal C"]

    strict_txt = """
    Proposal B is strongest, while Proposal A misses backpressure.

    FINAL RANKING:
    1. Proposal B
    2. Proposal C
    3. Proposal A
    """
    assert parse_ranking_from_text(strict_txt, valid) == ["Proposal B", "Proposal C", "Proposal A"]

    bare_letters_txt = """
    Analysis complete.
    **FINAL RANKING:**
    1) **C**
    2) **A**
    3) **B**
    """
    assert parse_ranking_from_text(bare_letters_txt, valid) == ["Proposal C", "Proposal A", "Proposal B"]


def test_self_vote_exclusion_prevents_self_bias_in_leaderboard_and_auto_chair() -> None:
    # Suppose Seat 1 (Proposal A) ranks itself #1, while Seat 2 (Proposal B) and Seat 3 (Proposal C)
    # both rank Proposal B #1 (and Seat 2 ranks Proposal A #2, Proposal C #3, etc.)
    p_a = _make_stage_output("seat-1", "claude", "Design A", anon="Proposal A")
    p_b = _make_stage_output("seat-2", "codex", "Design B", anon="Proposal B")
    p_c = _make_stage_output("seat-3", "antigravity", "Design C", anon="Proposal C")
    proposals = [p_a, p_b, p_c]

    rev_1 = StageOutput(
        seat=p_a.seat,
        stage="stage2_peer_review",
        response=ProviderResponse(
            provider="claude",
            model="v1",
            effort=EffortLevel.HIGH,
            content="FINAL RANKING:\n1. Proposal A\n2. Proposal B\n3. Proposal C",
        ),
    )
    rev_2 = StageOutput(
        seat=p_b.seat,
        stage="stage2_peer_review",
        response=ProviderResponse(
            provider="codex",
            model="v1",
            effort=EffortLevel.HIGH,
            content="FINAL RANKING:\n1. Proposal B\n2. Proposal A\n3. Proposal C",
        ),
    )
    rev_3 = StageOutput(
        seat=p_c.seat,
        stage="stage2_peer_review",
        response=ProviderResponse(
            provider="antigravity",
            model="v1",
            effort=EffortLevel.HIGH,
            content="FINAL RANKING:\n1. Proposal B\n2. Proposal C\n3. Proposal A",
        ),
    )

    leaderboard, consensus = calculate_aggregate_rankings(proposals, [rev_1, rev_2, rev_3])
    assert leaderboard[0].anonymous_label == "Proposal B"
    assert leaderboard[0].seat_id == "seat-2"
    # Seat 2 received rank 2 from Seat 1 (2 pts) and rank 1 from Seat 3 (3 pts) -> 5.0 peer Borda points!
    assert leaderboard[0].peer_only_borda_points == 5.0
    # Seat 1's self-vote of #1 is excluded; peers gave it rank 2 (2 pts) and rank 3 (1 pt) -> 3.0 peer Borda points!
    seat1_row = next(r for r in leaderboard if r.seat_id == "seat-1")
    assert seat1_row.peer_only_borda_points == 3.0
    assert 0.0 <= consensus <= 1.0

    winner_chair = select_auto_chair(leaderboard, [p_a.seat, p_b.seat, p_c.seat])
    assert winner_chair.seat_id == "seat-2"


def test_assign_anonymous_labels_skips_failed_seats() -> None:
    ok_out = _make_stage_output("seat-1", "claude", "Valid content")
    bad_out = StageOutput(
        seat=SeatSpec(provider="codex", seat_id="seat-2"),
        stage="stage1_proposal",
        response=ProviderResponse(provider="codex", model="v1", effort=EffortLevel.HIGH, ok=False, error="429 quota"),
    )
    labeled, label_map = assign_anonymous_labels([ok_out, bad_out], seed=42)
    assert len(labeled) == 1
    assert "Proposal A" in label_map


def test_decision_gate_parsing_and_safety_first_tally() -> None:
    assert parse_gate_verdict("Looks clean.\nGATE VERDICT: APPROVE") == GateVerdict.APPROVE
    assert parse_gate_verdict("Needs auth check.\n**GATE VERDICT: APPROVE_WITH_CHANGES**") == GateVerdict.APPROVE_WITH_CHANGES
    assert parse_gate_verdict("SQL injection risk.\nVERDICT: `BLOCK`") == GateVerdict.BLOCK

    o1 = _make_stage_output("seat-1", "claude", "Solid.\nGATE VERDICT: APPROVE")
    o2 = _make_stage_output("seat-2", "codex", "Race condition in worker.\nGATE VERDICT: BLOCK")
    o3 = _make_stage_output("seat-3", "antigravity", "Minor nit.\nGATE VERDICT: APPROVE_WITH_CHANGES")

    summary, agree = summarize_gate_votes([o1, o2, o3])
    assert summary.overall_verdict == GateVerdict.BLOCK
    assert summary.approve_count == 1
    assert summary.approve_with_changes_count == 1
    assert summary.block_count == 1
    assert len(summary.blocking_seats) == 1
    assert round(agree, 2) == 0.33
