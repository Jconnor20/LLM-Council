"""Epistemic lenses, stage prompt builders, clarification triage, and clash-preserving synthesis rubrics."""

from __future__ import annotations

from typing import Sequence

from llm_council.clarification import format_clarifications_block
from llm_council.models import (
    CouncilRunResult,
    DeliberationMode,
    Message,
    RankedSeatScore,
    StageOutput,
)


LENS_DESCRIPTIONS: dict[str, str] = {
    "systems": (
        "Adopt a **Principal Systems & Distributed Architecture** lens: prioritize data flow, state ownership, "
        "concurrency, throughput/latency bounds, clean module boundaries, and evolvability."
    ),
    "security": (
        "Adopt a **Principal Security & Resilience** lens: prioritize trust boundaries, authn/authz, injection/abuse "
        "vectors, blast-radius containment, data integrity, and worst-case failure modes."
    ),
    "simplicity": (
        "Adopt a **Staff Pragmatic Simplifier** lens: ruthlessly challenge accidental complexity, premature abstraction, "
        "and over-engineering; champion the simplest architecture that genuinely solves the hard constraints."
    ),
    "product": (
        "Adopt a **Product Architect & Developer Experience (DX)** lens: prioritize user/developer ergonomics, "
        "API clarity, time-to-value, extensibility, and real-world adoption friction."
    ),
    "reliability": (
        "Adopt a **Production SRE & Operations** lens: prioritize observability, debuggability, idempotency, "
        "backpressure, graceful degradation, migration safety, and day-2 operational cost."
    ),
    "devil-advocate": (
        "Adopt an **Adversarial Red-Team / Devil's Advocate** lens: stress-test prevailing assumptions, expose "
        "hidden coupling, edge cases, scaling cliffs, and subtle flaws others overlook."
    ),
}

_BLOCKING_QUESTIONS_DIRECTIVE = (
    "\n\n### Optional Critical Blocker Escalation\n"
    "If you uncover a **critical unresolved ambiguity or contradiction** that materially blocks a sound final decision "
    "(beyond minor assumptions you can state normally), you may optionally append a section at the very end titled "
    "`BLOCKING_QUESTIONS:` containing a fenced `json` array of up to 2 objects:\n"
    "```json\n"
    '[{"question": "...", "why_it_matters": "...", "default_assumption": "...", "suggested_options": ["..."]}]\n'
    "```\n"
    "Omit `BLOCKING_QUESTIONS:` entirely if no critical blocker exists."
)


def get_lens_instruction(lens: str | None) -> str:
    if not lens:
        return "Provide an independent, rigorous, first-principles technical analysis."
    clean = lens.strip().lower()
    if clean in LENS_DESCRIPTIONS:
        return LENS_DESCRIPTIONS[clean]
    return f"Adopt a specialized **{lens}** perspective throughout your analysis."


def build_clarification_check_messages(
    prompt: str,
    mode: DeliberationMode,
    lens: str | None = None,
    context_bundle: str = "",
) -> list[Message]:
    """Pre-Stage 1 fast ambiguity triage pass — auto-skips when the request is already clear."""
    lens_text = get_lens_instruction(lens)

    system_content = (
        "You are conducting a fast **Pre-Deliberation Ambiguity Triage** for an engineering & architecture LLM Council.\n"
        f"{lens_text}\n\n"
        f"Target deliberation mode: `{mode.value}`.\n"
        "Your job is ONLY to check whether the problem statement and provided context contain **material, "
        "decision-changing ambiguities** that would force substantially different architectures, scopes, or verdicts "
        "if guessed wrongly.\n\n"
        "Strict rules:\n"
        "1. **Bias strongly toward proceeding.** If the request is already clear, or if standard engineering defaults "
        "suffice, return `needs_clarification: false` with an empty `questions` array.\n"
        "2. Do NOT ask trivial, academic, or implementation-detail questions.\n"
        "3. Ask at most **3** concise, high-leverage questions that only the user/owner can settle (e.g. hard product "
        "scope, deployment/trust boundary, compliance/budget ceiling, target scale, or conflicting constraints).\n"
        "4. Do NOT solve the problem yet.\n\n"
        "Respond ONLY with a single fenced `json` object matching this exact schema:\n"
        "```json\n"
        "{\n"
        '  "needs_clarification": false,\n'
        '  "questions": [\n'
        "    {\n"
        '      "question": "Concise question?",\n'
        '      "why_it_matters": "What design choice changes based on the answer.",\n'
        '      "default_assumption": "What the council will assume if unanswered.",\n'
        '      "suggested_options": ["Option A", "Option B"]\n'
        "    }\n"
        "  ]\n"
        "}\n"
        "```"
    )

    user_content = f"## Problem / Request\n{prompt.strip()}"
    if context_bundle:
        user_content += f"\n\n## Workspace Context & Artifacts\n{context_bundle}"

    return [
        Message(role="system", content=system_content),
        Message(role="user", content=user_content),
    ]


def build_stage1_messages(
    prompt: str,
    mode: DeliberationMode,
    lens: str | None = None,
    context_bundle: str = "",
    clarifications_block: str = "",
    allow_blocking_questions: bool = False,
) -> list[Message]:
    lens_text = get_lens_instruction(lens)

    mode_directives = {
        DeliberationMode.PEER_REVIEW: (
            "Propose a complete, concrete, well-reasoned solution. Justify key design choices and trade-offs."
        ),
        DeliberationMode.QUICK: (
            "Provide a clear, high-signal, actionable architectural or technical recommendation."
        ),
        DeliberationMode.DEBATE: (
            "Advance a strong, defensible technical thesis with concrete mechanisms and explicit trade-offs."
        ),
        DeliberationMode.RFC: (
            "Draft a rigorous Architecture / Product Proposal covering: (1) Core Architecture & Data Flow, "
            "(2) Component Boundaries & Interfaces, (3) Key Trade-offs Rejected, and (4) Failure Modes & Mitigations."
        ),
        DeliberationMode.ASSESS: (
            "Perform a structured comparative trade-off benchmark across the candidate options: define explicit "
            "evaluation criteria, score/compare each option concretely, and state when each option wins or loses."
        ),
        DeliberationMode.GATE: (
            "Audit the provided plan, design, or diff as a pre-implementation Quality Gate. Identify concrete bugs, "
            "architectural hazards, security/edge-case gaps, and required changes.\n"
            "End your response with an explicit line formatted exactly as one of:\n"
            "`GATE VERDICT: APPROVE`\n"
            "`GATE VERDICT: APPROVE_WITH_CHANGES`\n"
            "`GATE VERDICT: BLOCK`"
        ),
        DeliberationMode.MOA: (
            "Generate a thorough, high-precision initial solution exposing all reasoning steps and concrete design details."
        ),
    }

    falsifiability_clause = (
        "\n\nTo prevent groupthink, include a brief section titled **Assumptions & Falsifiability** stating "
        "the critical assumptions your answer relies on and what evidence or constraint change would invalidate it."
    )

    blocking_clause = _BLOCKING_QUESTIONS_DIRECTIVE if allow_blocking_questions else ""

    system_content = (
        "You are an independent member of a high-rigor engineering & architecture LLM Council.\n"
        f"{lens_text}\n\n"
        f"{mode_directives[mode]}"
        f"{falsifiability_clause}"
        f"{blocking_clause}"
    )

    user_parts = [f"## Problem / Request\n{prompt.strip()}"]
    if clarifications_block:
        user_parts.append(f"## Confirmed Clarifications (Q&A)\n{clarifications_block}")
    if context_bundle:
        user_parts.append(f"## Workspace Context & Artifacts\n{context_bundle}")

    return [
        Message(role="system", content=system_content),
        Message(role="user", content="\n\n".join(user_parts)),
    ]


def build_peer_review_messages(
    prompt: str,
    mode: DeliberationMode,
    labeled_proposals: Sequence[StageOutput],
    lens: str | None = None,
    context_bundle: str = "",
    clarifications_block: str = "",
    allow_blocking_questions: bool = False,
) -> list[Message]:
    lens_text = get_lens_instruction(lens)
    labels = [p.anonymous_label for p in labeled_proposals if p.anonymous_label]
    example_rank = "\n".join(f"{i + 1}. {lbl}" for i, lbl in enumerate(labels))

    proposals_block = "\n\n---\n\n".join(
        f"### {p.anonymous_label}\n{p.response.content}"
        for p in labeled_proposals
        if p.anonymous_label
    )

    gate_extra = ""
    if mode == DeliberationMode.GATE:
        gate_extra = (
            "\nAfter ranking the reviews, also state your own updated gate decision on the underlying artifact "
            "as `GATE VERDICT: APPROVE`, `GATE VERDICT: APPROVE_WITH_CHANGES`, or `GATE VERDICT: BLOCK`.\n"
        )

    blocking_clause = _BLOCKING_QUESTIONS_DIRECTIVE if allow_blocking_questions else ""

    system_content = (
        "You are conducting **Stage 2 Blind Peer Review** on an engineering LLM Council.\n"
        f"{lens_text}\n\n"
        "Candidate proposals have been anonymized to eliminate model/author bias. Every council member's full "
        "proposal is included below—evaluate ALL of them on equal footing. Do NOT reward verbosity or surface "
        "polish—judge strictly on technical correctness, architectural soundness, edge-case coverage, and pragmatism.\n\n"
        "For each proposal:\n"
        "1. Identify its strongest non-obvious insights.\n"
        "2. Expose concrete flaws, blind spots, unstated assumptions, or over-engineering.\n\n"
        f"{gate_extra}"
        "You MUST conclude your response with a strict `FINAL RANKING:` section listing every proposal from best (1) "
        "to worst, using their exact anonymous labels:\n\n"
        "FINAL RANKING:\n"
        f"{example_rank}"
        f"{blocking_clause}"
    )

    # Put proposals BEFORE bulky reference context so every sibling proposal always has priority visibility.
    manifest = f"Total Anonymized Proposals Provided: {len(labels)} ({', '.join(labels)})"
    user_parts = [f"## Original Problem\n{prompt.strip()}"]
    if clarifications_block:
        user_parts.append(f"## Confirmed Clarifications (Q&A)\n{clarifications_block}")
    user_parts.append(f"## Anonymized Council Proposals\n{manifest}\n\n{proposals_block}")
    if context_bundle:
        user_parts.append(f"## Reference Context\n{context_bundle}")

    return [
        Message(role="system", content=system_content),
        Message(role="user", content="\n\n".join(user_parts)),
    ]


def build_red_team_messages(
    prompt: str,
    labeled_proposals: Sequence[StageOutput],
    context_bundle: str = "",
    clarifications_block: str = "",
    allow_blocking_questions: bool = False,
) -> list[Message]:
    proposals_block = "\n\n---\n\n".join(
        f"### {p.anonymous_label}\n{p.response.content}"
        for p in labeled_proposals
        if p.anonymous_label
    )
    labels = [p.anonymous_label for p in labeled_proposals if p.anonymous_label]
    example_rank = "\n".join(f"{i + 1}. {lbl}" for i, lbl in enumerate(labels))
    blocking_clause = _BLOCKING_QUESTIONS_DIRECTIVE if allow_blocking_questions else ""

    system_content = (
        "You are the **Adversarial Red-Team Critic / Devil's Advocate** for an LLM Council.\n"
        "Rigorously attack every anonymized proposal below (all council members' full proposals are provided): "
        "find failure modes under load, race conditions, security gaps, hidden operational costs, and false "
        "assumptions. Do not nitpick style—focus on high-severity architectural and logical vulnerabilities.\n\n"
        "Conclude with a `FINAL RANKING:` block ordering the proposals from most resilient (1) to weakest:\n\n"
        "FINAL RANKING:\n"
        f"{example_rank}"
        f"{blocking_clause}"
    )

    manifest = f"Total Proposals Under Audit: {len(labels)} ({', '.join(labels)})"
    user_parts = [f"## Problem Statement\n{prompt.strip()}"]
    if clarifications_block:
        user_parts.append(f"## Confirmed Clarifications (Q&A)\n{clarifications_block}")
    user_parts.append(f"## Proposals Under Red-Team Audit\n{manifest}\n\n{proposals_block}")
    if context_bundle:
        user_parts.append(f"## Reference Context\n{context_bundle}")

    return [
        Message(role="system", content=system_content),
        Message(role="user", content="\n\n".join(user_parts)),
    ]


def build_rebuttal_messages(
    prompt: str,
    own_proposal: StageOutput,
    all_proposals: Sequence[StageOutput],
    red_team_critiques: Sequence[StageOutput],
    lens: str | None = None,
    context_bundle: str = "",
    clarifications_block: str = "",
    allow_blocking_questions: bool = False,
) -> list[Message]:
    lens_text = get_lens_instruction(lens)

    # Exclude own_proposal from competing proposals so we never duplicate it or crowd out sibling proposals.
    own_key = (own_proposal.seat.seat_id, own_proposal.anonymous_label)
    competing = [
        p
        for p in all_proposals
        if p.anonymous_label and (p.seat.seat_id, p.anonymous_label) != own_key
    ]
    competing_labels = [p.anonymous_label for p in competing if p.anonymous_label]
    competing_text = "\n\n---\n\n".join(
        f"### {p.anonymous_label}\n{p.response.content}" for p in competing
    )
    critiques_text = "\n\n---\n\n".join(
        f"### Critique {idx + 1}\n{c.response.content}"
        for idx, c in enumerate(red_team_critiques)
        if c.response.ok
    )
    blocking_clause = _BLOCKING_QUESTIONS_DIRECTIVE if allow_blocking_questions else ""

    system_content = (
        "You are in **Stage 3 Adversarial Rebuttal & Refinement**.\n"
        f"{lens_text}\n\n"
        "Review all competing council proposals (provided in full) and the Red-Team critiques:\n"
        "- Do NOT cave sycophantically if a critique is flawed—defend sound choices with evidence.\n"
        "- Where the Red-Team exposed genuine flaws or another proposal has a strictly superior mechanism, "
        "incorporate those fixes into a hardened, upgraded proposal."
        f"{blocking_clause}"
    )

    user_parts = [f"## Problem Statement\n{prompt.strip()}"]
    if clarifications_block:
        user_parts.append(f"## Confirmed Clarifications (Q&A)\n{clarifications_block}")
    if critiques_text:
        user_parts.append(f"## Red-Team Critiques\n\n{critiques_text}")
    if competing_text:
        manifest = f"Competing Proposals Included ({len(competing_labels)}): {', '.join(competing_labels)}"
        user_parts.append(f"## Competing Council Proposals\n{manifest}\n\n{competing_text}")
    user_parts.append(f"## Your Initial Proposal ({own_proposal.anonymous_label})\n{own_proposal.response.content}")
    if context_bundle:
        user_parts.append(f"## Reference Context\n{context_bundle}")

    return [
        Message(role="system", content=system_content),
        Message(role="user", content="\n\n".join(user_parts)),
    ]


def build_moa_refinement_messages(
    prompt: str,
    prior_layer_outputs: Sequence[StageOutput],
    layer_index: int,
    lens: str | None = None,
    context_bundle: str = "",
    clarifications_block: str = "",
    allow_blocking_questions: bool = False,
) -> list[Message]:
    lens_text = get_lens_instruction(lens)
    valid_drafts = [out for out in prior_layer_outputs if out.response.ok]
    drafts = "\n\n---\n\n".join(
        f"### Draft {idx + 1}\n{out.response.content}"
        for idx, out in enumerate(valid_drafts)
    )
    blocking_clause = _BLOCKING_QUESTIONS_DIRECTIVE if allow_blocking_questions else ""

    system_content = (
        f"You are operating in **Mixture-of-Agents (MoA) Refinement Layer {layer_index}**.\n"
        f"{lens_text}\n\n"
        "You are given multiple independent full drafts from the previous layer. Critically verify every claim, "
        "discard hallucinations or weak abstractions, combine complementary strengths, and produce a single "
        "strictly stronger, deeper, and cleaner response than any individual draft."
        f"{blocking_clause}"
    )

    user_parts = [f"## Problem / Request\n{prompt.strip()}"]
    if clarifications_block:
        user_parts.append(f"## Confirmed Clarifications (Q&A)\n{clarifications_block}")
    user_parts.append(f"## Previous Layer Drafts ({len(valid_drafts)} total)\n\n{drafts}")
    if context_bundle:
        user_parts.append(f"## Workspace Context\n{context_bundle}")

    return [
        Message(role="system", content=system_content),
        Message(role="user", content="\n\n".join(user_parts)),
    ]


def build_chair_synthesis_messages(
    prompt: str,
    mode: DeliberationMode,
    proposals: Sequence[StageOutput],
    critiques_or_rebuttals: Sequence[StageOutput],
    leaderboard: Sequence[RankedSeatScore],
    gate_summary_text: str = "",
    context_bundle: str = "",
    clarifications_block: str = "",
) -> list[Message]:
    valid_proposals = [p for p in proposals if p.response.ok]
    proposal_labels = [p.anonymous_label or p.seat.label() for p in valid_proposals]
    proposals_block = "\n\n---\n\n".join(
        f"### {p.anonymous_label or p.seat.label()} ({p.seat.label()})\n{p.response.content}"
        for p in valid_proposals
    )

    valid_secondary = [c for c in critiques_or_rebuttals if c.response.ok]
    secondary_block = "\n\n---\n\n".join(
        f"### {c.stage} — {c.seat.label()}\n{c.response.content}"
        for c in valid_secondary
    )

    leaderboard_block = ""
    if leaderboard:
        lines = [
            "| Rank | Proposal | Seat | Peer Borda | Peer Avg Rank | #1 Votes |",
            "| :--- | :--- | :--- | :---: | :---: | :---: |",
        ]
        for idx, row in enumerate(leaderboard, 1):
            lines.append(
                f"| {idx} | {row.anonymous_label} | `{row.seat_label}` | "
                f"{row.peer_only_borda_points} | {row.peer_only_average_rank:.2f} | {row.first_place_votes} |"
            )
        leaderboard_block = "\n".join(lines)

    mode_specific_section = ""
    if mode == DeliberationMode.RFC:
        mode_specific_section = (
            "Under **Final Actionable Verdict**, produce a complete **Architecture Decision Record (ADR) / RFC** "
            "including: Context & Constraints, Architecture Mermaid Diagram (`flowchart TD` or `sequenceDiagram`), "
            "Component Responsibilities, Trade-Off Matrix, Failure Modes & Mitigations, and Phased Implementation Plan."
        )
    elif mode == DeliberationMode.ASSESS:
        mode_specific_section = (
            "Under **Final Actionable Verdict**, include a **Weighted Comparison Matrix** scoring each option across "
            "the key engineering dimensions, followed by crisp 'Choose X if... / Choose Y if...' decision rules."
        )
    elif mode == DeliberationMode.GATE:
        mode_specific_section = (
            "Begin your output with the authoritative banner `OVERALL GATE VERDICT: APPROVE | APPROVE_WITH_CHANGES | BLOCK` "
            "(matching the Council's safety-first gate tally), followed by Blocking Defects (must fix before proceeding) "
            "and Non-Blocking Improvements."
        )

    system_content = (
        "You are the **Chairman of the LLM Council**.\n"
        "Your job is NOT to produce a bland committee average. Synthesize the strongest architecture/solution from "
        "ALL Council proposals, peer critiques, confirmed clarifications, and quantitative rankings while preserving "
        "sharp minority insights. Give equal, thorough consideration to EVERY council member's proposal—not just your own.\n\n"
        "Structure your response clearly into these four sections:\n"
        "1. **High-Confidence Consensus** — Where independent council members converged and why.\n"
        "2. **Genuine Technical Clashes & Trade-Offs** — Real architectural disagreements left un-smoothed, explaining "
        "the exact trade-off boundary.\n"
        "3. **Blind Spots Caught in Review** — Subtle bugs, scaling cliffs, security flaws, or false assumptions "
        "exposed during peer examination.\n"
        "4. **Final Actionable Verdict** — A decisive, concrete, implementation-ready recommendation.\n"
        f"{mode_specific_section}"
    )

    # Put proposals & critiques BEFORE bulky reference context so every council member's output is preserved in full.
    user_parts = [f"## Original Problem / Request\n{prompt.strip()}"]
    if clarifications_block:
        user_parts.append(f"## Confirmed Clarifications (Q&A)\n{clarifications_block}")
    if gate_summary_text:
        user_parts.append(f"## Council Gate Vote Tally\n{gate_summary_text}")
    if leaderboard_block:
        user_parts.append(f"## Peer-Review Leaderboard (Self-Votes Excluded)\n{leaderboard_block}")
    manifest = f"Total Council Proposals Included: {len(proposal_labels)} ({', '.join(proposal_labels)})"
    user_parts.append(f"## Stage 1 Council Proposals\n{manifest}\n\n{proposals_block}")
    if secondary_block:
        user_parts.append(f"## Peer Reviews / Rebuttals ({len(valid_secondary)} total)\n\n{secondary_block}")
    if context_bundle:
        user_parts.append(f"## Reference Context\n{context_bundle}")

    return [
        Message(role="system", content=system_content),
        Message(role="user", content="\n\n".join(user_parts)),
    ]


def build_followup_messages(
    prior_run: CouncilRunResult,
    followup_prompt: str,
    context_bundle: str = "",
) -> list[Message]:
    proposals_summary = "\n\n---\n\n".join(
        f"### {p.anonymous_label or p.seat.label()} ({p.seat.label()})\n{p.response.content}"
        for p in prior_run.stage_outputs
        if p.stage in ("stage1_proposal", "moa_layer_final") and p.response.ok
    )
    reviews_summary = "\n\n---\n\n".join(
        f"### {c.stage} — {c.seat.label()}\n{c.response.content}"
        for c in prior_run.stage_outputs
        if c.stage in ("stage2_peer_review", "stage2_red_team", "stage3_rebuttal") and c.response.ok
    )
    clarifications_text = format_clarifications_block(prior_run.clarifications)

    system_content = (
        "You are reconvening a follow-up session on a completed **LLM Council** deliberation.\n"
        "Use the full history of clarifications, individual proposals, peer reviews/critiques, and the prior "
        "Chairman Verdict to answer the user's follow-up deeply and concretely, referencing specific proposals "
        "or clashes where relevant."
    )

    user_parts = [f"## Prior Council Question (Run `{prior_run.run_id}`)\n{prior_run.request.prompt}"]
    if clarifications_text:
        user_parts.append(f"## Prior Confirmed Clarifications (Q&A)\n{clarifications_text}")
    if proposals_summary:
        user_parts.append(f"## Prior Proposals\n{proposals_summary}")
    if reviews_summary:
        user_parts.append(f"## Prior Peer Reviews & Critiques\n{reviews_summary}")
    user_parts.append(f"## Prior Chairman Synthesis\n{prior_run.synthesis.content}")
    if context_bundle:
        user_parts.append(f"## Additional Workspace Context\n{context_bundle}")
    user_parts.append(f"## Follow-Up Question\n{followup_prompt.strip()}")

    return [
        Message(role="system", content=system_content),
        Message(role="user", content="\n\n".join(user_parts)),
    ]
