"""Blind anonymization, Borda-count ranking with self-vote exclusion, and Decision Gate tallying."""

from __future__ import annotations

import random
import re
import string
from typing import Sequence

from llm_council.models import (
    GateSummary,
    GateVerdict,
    RankedSeatScore,
    SeatSpec,
    StageOutput,
)


def index_to_letter(idx: int) -> str:
    """Convert 0-based index to A, B, ..., Z, AA, AB..."""
    letters = string.ascii_uppercase
    result = ""
    n = idx
    while True:
        n, rem = divmod(n, 26)
        result = letters[rem] + result
        if n == 0:
            break
        n -= 1
    return result


def assign_anonymous_labels(
    proposals: Sequence[StageOutput],
    seed: int | None = None,
) -> tuple[list[StageOutput], dict[str, StageOutput]]:
    """Shuffle valid Stage 1 proposals and assign neutral labels (`Proposal A`, `Proposal B`, ...)."""
    valid = [p for p in proposals if p.response.ok and p.response.content.strip()]
    rng = random.Random(seed)
    shuffled = list(valid)
    rng.shuffle(shuffled)

    labeled: list[StageOutput] = []
    label_map: dict[str, StageOutput] = {}
    for idx, item in enumerate(shuffled):
        anon = f"Proposal {index_to_letter(idx)}"
        updated = item.model_copy(update={"anonymous_label": anon})
        labeled.append(updated)
        label_map[anon] = updated
    return labeled, label_map


def parse_ranking_from_text(text: str, valid_labels: Sequence[str]) -> list[str]:
    """Extract ordered anonymous labels (e.g. `['Proposal B', 'Proposal A']`) from a peer-review response.

    Supports strict `FINAL RANKING:` blocks as well as common LLM formatting variations.
    """
    if not text or not valid_labels:
        return []

    letter_to_full: dict[str, str] = {}
    for lbl in valid_labels:
        parts = lbl.split()
        short = parts[-1].upper()
        letter_to_full[short] = lbl

    # Isolate the section starting at FINAL RANKING if present
    ranking_section = text
    header_match = re.search(r"FINAL\s+RANKING\s*:?", text, flags=re.IGNORECASE)
    if header_match:
        ranking_section = text[header_match.end() :]

    extracted: list[str] = []

    def _record(letter: str) -> None:
        canonical = letter_to_full.get(letter.upper())
        if canonical and canonical not in extracted:
            extracted.append(canonical)

    # Primary pattern: explicit "Proposal X" or "Response X" mentions in order inside the ranking section
    for match in re.finditer(r"\b(?:Proposal|Response|Option|Candidate)\s+([A-Z]{1,2})\b", ranking_section, flags=re.IGNORECASE):
        _record(match.group(1))

    # Secondary pattern inside FINAL RANKING block: numbered bare letters like `1. C` or `1) **B**`
    if header_match and len(extracted) < len(valid_labels):
        for line in ranking_section.splitlines()[: max(len(valid_labels) + 5, 10)]:
            m_line = re.match(
                r"^\s*(?:[-*]|\d+[.)])\s*\**(?:Proposal|Response|Option)?\s*([A-Z]{1,2})\**\b",
                line.strip(),
                flags=re.IGNORECASE,
            )
            if m_line:
                _record(m_line.group(1))

    return extracted


def calculate_aggregate_rankings(
    labeled_proposals: Sequence[StageOutput],
    reviews: Sequence[StageOutput],
) -> tuple[list[RankedSeatScore], float]:
    """Compute Borda count and average rank across peer reviews, explicitly excluding self-votes.

    Returns `(sorted_leaderboard, consensus_score)` where `consensus_score` is in `[0.0, 1.0]`.
    """
    n = len(labeled_proposals)
    if n == 0:
        return [], 0.0

    label_to_prop = {p.anonymous_label: p for p in labeled_proposals if p.anonymous_label}
    valid_labels = list(label_to_prop.keys())

    # Track ranks per proposal label: all votes vs peer-only votes (reviewer.seat_id != author.seat_id)
    all_ranks: dict[str, list[int]] = {lbl: [] for lbl in valid_labels}
    peer_ranks: dict[str, list[int]] = {lbl: [] for lbl in valid_labels}

    for rev in reviews:
        if not rev.response.ok:
            continue
        ranking = rev.parsed_ranking or parse_ranking_from_text(rev.response.content, valid_labels)
        if not ranking:
            continue

        # Append any unmentioned proposals tied at the bottom so partial rankings don't skew Borda math
        missing = [lbl for lbl in valid_labels if lbl not in ranking]
        complete_order = list(ranking) + missing
        reviewer_id = rev.seat.seat_id

        for pos_idx, lbl in enumerate(complete_order):
            rank_1based = pos_idx + 1
            if lbl not in all_ranks:
                continue
            all_ranks[lbl].append(rank_1based)
            author_id = label_to_prop[lbl].seat.seat_id
            if reviewer_id is None or author_id is None or reviewer_id != author_id:
                peer_ranks[lbl].append(rank_1based)

    scores: list[RankedSeatScore] = []
    for lbl, prop in label_to_prop.items():
        a_r = all_ranks[lbl]
        p_r = peer_ranks[lbl]

        borda_all = float(sum(n - r + 1 for r in a_r))
        borda_peer = float(sum(n - r + 1 for r in p_r))
        avg_all = sum(a_r) / len(a_r) if a_r else float(n)
        avg_peer = sum(p_r) / len(p_r) if p_r else avg_all
        first_peer = sum(1 for r in p_r if r == 1)

        scores.append(
            RankedSeatScore(
                seat_id=prop.seat.seat_id or lbl,
                seat_label=prop.seat.label(),
                anonymous_label=lbl,
                borda_points=round(borda_all, 2),
                peer_only_borda_points=round(borda_peer, 2),
                average_rank=round(avg_all, 3),
                peer_only_average_rank=round(avg_peer, 3),
                first_place_votes=first_peer,
                total_peer_votes=len(p_r),
            )
        )

    scores.sort(
        key=lambda s: (
            -s.peer_only_borda_points,
            s.peer_only_average_rank,
            -s.borda_points,
            s.anonymous_label,
        )
    )

    # Compute consensus score (Kendall's W over complete rankings, or top-1 agreement fallback)
    valid_review_orders = [
        rev.parsed_ranking or parse_ranking_from_text(rev.response.content, valid_labels)
        for rev in reviews
        if rev.response.ok
    ]
    valid_review_orders = [r for r in valid_review_orders if r]
    m_raters = len(valid_review_orders)

    if n <= 1 or m_raters == 0:
        consensus = 1.0 if n == 1 else 0.0
    elif m_raters == 1:
        consensus = 1.0
    else:
        rank_sums = [sum(all_ranks[lbl]) for lbl in valid_labels]
        mean_sum = m_raters * (n + 1) / 2.0
        s_dev = sum((rs - mean_sum) ** 2 for rs in rank_sums)
        denom = (m_raters**2) * (n**3 - n) / 12.0
        consensus = max(0.0, min(1.0, s_dev / denom)) if denom > 0 else 1.0

    return scores, round(consensus, 3)


def select_auto_chair(
    leaderboard: Sequence[RankedSeatScore],
    resolved_seats: Sequence[SeatSpec],
) -> SeatSpec:
    """Select the #1 peer-ranked seat to act as Chairman (falling back to the first seat)."""
    seat_by_id = {s.seat_id: s for s in resolved_seats if s.seat_id}
    for entry in leaderboard:
        winner = seat_by_id.get(entry.seat_id)
        if winner is not None:
            return winner
    return resolved_seats[0]


_GATE_PATTERNS: list[tuple[re.Pattern[str], GateVerdict]] = [
    (
        re.compile(
            r"(?:GATE\s+VERDICT|VERDICT|DECISION|VOTE)\s*:\s*\**`?(APPROVE_WITH_CHANGES|APPROVE\s+WITH\s+CHANGES|CONDITIONAL_PASS|CONDITIONAL|REVISE)`?\**",
            re.IGNORECASE,
        ),
        GateVerdict.APPROVE_WITH_CHANGES,
    ),
    (
        re.compile(
            r"(?:GATE\s+VERDICT|VERDICT|DECISION|VOTE)\s*:\s*\**`?(BLOCK|REJECT|HOLD|FAIL)`?\**",
            re.IGNORECASE,
        ),
        GateVerdict.BLOCK,
    ),
    (
        re.compile(
            r"(?:GATE\s+VERDICT|VERDICT|DECISION|VOTE)\s*:\s*\**`?(APPROVE|PASS|SHIP)`?\**",
            re.IGNORECASE,
        ),
        GateVerdict.APPROVE,
    ),
]


def parse_gate_verdict(text: str) -> GateVerdict | None:
    """Extract `APPROVE`, `APPROVE_WITH_CHANGES`, or `BLOCK` from a Decision Gate critique."""
    if not text:
        return None
    for pattern, verdict in _GATE_PATTERNS:
        if pattern.search(text):
            return verdict
    return None


def summarize_gate_votes(outputs: Sequence[StageOutput]) -> tuple[GateSummary, float]:
    """Aggregate individual council gate votes into a strict safety-first gate summary."""
    approve = 0
    with_changes = 0
    block = 0
    blockers: list[str] = []

    votes: list[GateVerdict] = []
    for out in outputs:
        if not out.response.ok:
            continue
        vote = out.gate_vote or parse_gate_verdict(out.response.content)
        if vote is None:
            continue
        votes.append(vote)
        if vote == GateVerdict.APPROVE:
            approve += 1
        elif vote == GateVerdict.APPROVE_WITH_CHANGES:
            with_changes += 1
        elif vote == GateVerdict.BLOCK:
            block += 1
            blockers.append(out.seat.label())

    if block > 0:
        overall = GateVerdict.BLOCK
    elif with_changes > 0:
        overall = GateVerdict.APPROVE_WITH_CHANGES
    else:
        overall = GateVerdict.APPROVE

    total = len(votes)
    agreement = (max(approve, with_changes, block) / total) if total > 0 else 0.0
    return (
        GateSummary(
            overall_verdict=overall,
            approve_count=approve,
            approve_with_changes_count=with_changes,
            block_count=block,
            blocking_seats=blockers,
        ),
        round(agreement, 3),
    )
