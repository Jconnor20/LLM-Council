"""Async multi-mode deliberation orchestrator for LLM-Council."""

from __future__ import annotations

import asyncio
import inspect
import time
from pathlib import Path
from typing import Awaitable, Callable

from llm_council.clarification import (
    consolidate_questions,
    format_clarifications_block,
    parse_blocking_questions_from_text,
    parse_clarification_response,
)
from llm_council.config import CouncilConfig
from llm_council.context import build_context_bundle_with_meta
from llm_council.models import (
    ClarificationAnswer,
    ClarificationPhase,
    ClarificationQuestion,
    CouncilRequest,
    CouncilRunResult,
    DeliberationMode,
    EffortLevel,
    GateSummary,
    Message,
    ProviderResponse,
    RankedSeatScore,
    RunStatus,
    SeatSpec,
    StageOutput,
    expand_seats,
)
from llm_council.prompts import (
    build_chair_synthesis_messages,
    build_clarification_check_messages,
    build_followup_messages,
    build_moa_refinement_messages,
    build_peer_review_messages,
    build_rebuttal_messages,
    build_red_team_messages,
    build_stage1_messages,
)
from llm_council.providers.registry import ProviderRegistry
from llm_council.ranking import (
    assign_anonymous_labels,
    calculate_aggregate_rankings,
    parse_gate_verdict,
    parse_ranking_from_text,
    select_auto_chair,
    summarize_gate_votes,
)
from llm_council.storage import generate_run_id, load_saved_run, save_run_result


EventCallback = Callable[[str, str], None]
ClarifyCallback = Callable[
    [ClarificationPhase, list[ClarificationQuestion]],
    Awaitable[list[ClarificationAnswer]] | list[ClarificationAnswer],
]


def _truncate_error(error: str | None, max_len: int = 120) -> str:
    if not error:
        return "unknown error"
    first_line = error.strip().splitlines()[0].strip()
    if len(first_line) <= max_len:
        return first_line
    return first_line[: max_len - 3].rstrip() + "..."


def _paused_synthesis_placeholder(chair: SeatSpec, phase: ClarificationPhase) -> ProviderResponse:
    return ProviderResponse(
        provider=chair.provider,
        model=chair.model or "default",
        effort=chair.effort,
        content="",
        ok=True,
        metadata={"paused_for_clarification": True, "clarification_phase": phase.value},
    )


class CouncilOrchestrator:
    """Executes multi-stage council workflows across subscription CLIs and free/local HTTP models."""

    def __init__(
        self,
        config: CouncilConfig,
        registry: ProviderRegistry | None = None,
        on_event: EventCallback | None = None,
        on_clarify: ClarifyCallback | None = None,
    ) -> None:
        self.config = config
        self.registry = registry or ProviderRegistry(config)
        self.on_event = on_event
        self.on_clarify = on_clarify

    def _emit(self, phase: str, detail: str) -> None:
        if self.on_event is not None:
            self.on_event(phase, detail)

    async def _invoke_clarify_callback(
        self,
        phase: ClarificationPhase,
        questions: list[ClarificationQuestion],
    ) -> list[ClarificationAnswer] | None:
        if self.on_clarify is None:
            return None
        res = self.on_clarify(phase, questions)
        if inspect.isawaitable(res):
            return list(await res)
        return list(res)

    async def _call_seat(
        self,
        sem: asyncio.Semaphore,
        seat: SeatSpec,
        messages: list[Message],
        request: CouncilRequest,
        stage_name: str,
        *,
        stage_label: str | None = None,
        progress_state: list[int] | None = None,
        stage_total: int | None = None,
        start_prefix: str = "Starting",
    ) -> StageOutput:
        async with sem:
            if stage_label:
                self._emit("seat_start", f"[{stage_label}] {start_prefix} {seat.label()}...")
            t0 = time.perf_counter()
            adapter = self.registry.get(seat.provider)
            try:
                resp = await adapter.generate(
                    messages=messages,
                    model=seat.model,
                    effort=seat.effort,
                    repo_access=request.repo_access,
                    cwd=request.cwd,
                    timeout_sec=seat.timeout_sec,
                )
            except Exception as exc:
                resp = ProviderResponse(
                    provider=seat.provider,
                    model=seat.model or "default",
                    effort=seat.effort,
                    ok=False,
                    error=f"Unhandled adapter error: {exc}",
                    latency_sec=round(time.perf_counter() - t0, 3),
                )
            elapsed = resp.latency_sec if resp.latency_sec > 0 else (time.perf_counter() - t0)
            if stage_label:
                counter_str = ""
                if progress_state is not None and stage_total is not None:
                    progress_state[0] += 1
                    counter_str = f" ({progress_state[0]}/{stage_total})"
                if resp.ok:
                    self._emit(
                        "seat_done",
                        f"[{stage_label}]{counter_str} {seat.label()} finished in {elapsed:.1f}s",
                    )
                else:
                    self._emit(
                        "seat_error",
                        f"[{stage_label}]{counter_str} {seat.label()} failed in {elapsed:.1f}s: {_truncate_error(resp.error)}",
                    )
            return StageOutput(seat=seat, stage=stage_name, response=resp)

    async def _run_stage_seats(
        self,
        sem: asyncio.Semaphore,
        seat_messages: list[tuple[SeatSpec, list[Message]]],
        request: CouncilRequest,
        stage_name: str,
        stage_label: str,
    ) -> list[StageOutput]:
        total = len(seat_messages)
        progress_state = [0]
        tasks = [
            self._call_seat(
                sem=sem,
                seat=seat,
                messages=messages,
                request=request,
                stage_name=stage_name,
                stage_label=stage_label,
                progress_state=progress_state,
                stage_total=total,
            )
            for seat, messages in seat_messages
        ]
        return list(await asyncio.gather(*tasks))

    def _resolve_lineup(self, request: CouncilRequest) -> tuple[list[SeatSpec], SeatSpec | str]:
        if request.seats:
            base_seats = request.seats
            chair_spec: SeatSpec | str = request.chair
        else:
            _, base_seats, chair_spec = self.config.resolve_preset_seats(
                self.config.default_preset,
                effort_override=request.effort,
            )
            if request.chair != "auto":
                chair_spec = request.chair

        resolved_seats = expand_seats(base_seats, num_members=request.num_members)
        return resolved_seats, chair_spec

    async def _synthesize_with_fallback(
        self,
        sem: asyncio.Semaphore,
        preferred_chair: SeatSpec,
        fallback_seats: list[SeatSpec],
        messages: list[Message],
        request: CouncilRequest,
        *,
        stage_label: str = "Stage 3 Chair",
    ) -> tuple[SeatSpec, ProviderResponse]:
        candidates = [preferred_chair] + [
            s for s in fallback_seats if (s.provider, s.model) != (preferred_chair.provider, preferred_chair.model)
        ]
        last_resp: ProviderResponse | None = None
        for idx, candidate in enumerate(candidates):
            out = await self._call_seat(
                sem,
                candidate,
                messages,
                request,
                stage_name="stage3_chair_synthesis",
                stage_label=stage_label,
                start_prefix="Starting" if idx == 0 else "Falling back to",
            )
            last_resp = out.response
            if out.response.ok and out.response.content.strip():
                return candidate, out.response
        return preferred_chair, last_resp or ProviderResponse(
            provider=preferred_chair.provider,
            model=preferred_chair.model or "default",
            effort=preferred_chair.effort,
            ok=False,
            error="All Chair synthesis candidates failed.",
        )

    async def _run_pre_stage1_clarification(
        self,
        sem: asyncio.Semaphore,
        resolved_seats: list[SeatSpec],
        request: CouncilRequest,
        context_bundle: str,
    ) -> list[ClarificationQuestion]:
        """Fast LOW-effort parallel triage pass to surface material ambiguities before Stage 1."""
        self._emit(
            "clarify_start",
            f"Pre-Stage 1: Checking for material ambiguities across {len(resolved_seats)} council member(s)...",
        )
        triage_seats = [seat.model_copy(update={"effort": EffortLevel.LOW}) for seat in resolved_seats]
        triage_outputs = await self._run_stage_seats(
            sem=sem,
            seat_messages=[
                (
                    t_seat,
                    build_clarification_check_messages(
                        prompt=request.prompt,
                        mode=request.mode,
                        lens=orig_seat.lens,
                        context_bundle=context_bundle,
                    ),
                )
                for orig_seat, t_seat in zip(resolved_seats, triage_seats)
            ],
            request=request,
            stage_name="stage0_clarification",
            stage_label="Pre-Stage 1 Clarify",
        )

        raw_questions: list[ClarificationQuestion] = []
        for orig_seat, out in zip(resolved_seats, triage_outputs):
            if not out.response.ok or not out.response.content.strip():
                continue
            raw_questions.extend(
                parse_clarification_response(
                    out.response.content,
                    seat_label=orig_seat.label(),
                    phase=ClarificationPhase.PRE_STAGE1,
                )
            )

        return consolidate_questions(
            raw_questions,
            phase=ClarificationPhase.PRE_STAGE1,
            max_questions=5,
            start_index=1,
        )

    @staticmethod
    def _extract_pre_synthesis_blockers(
        stage_outputs: list[StageOutput],
        start_index: int,
    ) -> list[ClarificationQuestion]:
        """Parse optional `BLOCKING_QUESTIONS:` sections emitted during Stage 1/2 (zero extra LLM calls)."""
        raw_blockers: list[ClarificationQuestion] = []
        for out in stage_outputs:
            if not out.response.ok or not out.response.content.strip():
                continue
            raw_blockers.extend(
                parse_blocking_questions_from_text(
                    out.response.content,
                    seat_label=out.seat.label(),
                )
            )
        return consolidate_questions(
            raw_blockers,
            phase=ClarificationPhase.PRE_SYNTHESIS,
            max_questions=4,
            start_index=start_index,
        )

    async def run(self, request: CouncilRequest) -> CouncilRunResult:
        cwd = request.cwd or str(Path.cwd())
        sem = asyncio.Semaphore(request.max_concurrency or self.config.max_concurrency)

        # ------------------------------------------------------------------
        # Follow-up session mode (`--continue <run_id>`)
        # ------------------------------------------------------------------
        if request.continue_run_id:
            prior = load_saved_run(request.continue_run_id, self.config, cwd=cwd)
            max_ctx = request.max_context_chars or self.config.max_context_chars
            ctx_res = build_context_bundle_with_meta(
                context_files=request.context_files,
                cwd=cwd,
                include_git_diff=request.include_git_diff,
                staged_diff_only=request.staged_diff_only,
                max_total_chars=max_ctx,
            )
            for warn in ctx_res.warnings:
                self._emit("context_warning", warn)

            chair_seat = (
                prior.resolved_chair
                if request.chair == "auto"
                else (request.chair if isinstance(request.chair, SeatSpec) else prior.resolved_chair)
            )
            run_id = generate_run_id(request.prompt)
            self._emit("followup", f"Continuing run {prior.run_id} via Chair {chair_seat.label()}...")
            followup_msgs = build_followup_messages(prior, request.prompt, context_bundle=ctx_res.content)
            effective_chair, synth = await self._synthesize_with_fallback(
                sem,
                chair_seat,
                prior.resolved_seats,
                followup_msgs,
                request,
                stage_label="Follow-Up Chair",
            )
            result = CouncilRunResult(
                run_id=run_id,
                status=RunStatus.COMPLETED,
                request=request,
                resolved_seats=prior.resolved_seats,
                resolved_chair=effective_chair,
                stage_outputs=[],
                leaderboard=prior.leaderboard,
                consensus_score=prior.consensus_score,
                synthesis=synth,
                clarifications=prior.clarifications,
                clarification_rounds_completed=prior.clarification_rounds_completed,
                context_warnings=ctx_res.warnings,
            )
            return save_run_result(result, self.config, cwd=cwd) if request.save_run else result

        # ------------------------------------------------------------------
        # Checkpoint Resume Mode (`resume_run_id` after NEEDS_CLARIFICATION)
        # ------------------------------------------------------------------
        resuming_phase: ClarificationPhase | None = None
        prior_checkpoint: CouncilRunResult | None = None
        clarifications: list[ClarificationAnswer] = list(request.clarification_answers)
        clarification_rounds_completed = 0

        if request.resume_run_id:
            prior_checkpoint = load_saved_run(request.resume_run_id, self.config, cwd=cwd)
            if prior_checkpoint.status != RunStatus.NEEDS_CLARIFICATION:
                raise ValueError(
                    f"Run '{prior_checkpoint.run_id}' is already completed (status='{prior_checkpoint.status.value}'). "
                    "Use `council ask --continue` / `council_followup` to ask follow-up questions."
                )
            resuming_phase = prior_checkpoint.clarification_phase or ClarificationPhase.PRE_STAGE1
            run_id = prior_checkpoint.run_id
            clarifications = list(prior_checkpoint.clarifications) + list(request.clarification_answers)
            clarification_rounds_completed = prior_checkpoint.clarification_rounds_completed + 1
            effective_request = prior_checkpoint.request.model_copy(
                update={
                    "clarification_answers": clarifications,
                    "cwd": request.cwd or prior_checkpoint.request.cwd or cwd,
                    "save_run": request.save_run,
                    "resume_run_id": None,
                }
            )
            cwd = effective_request.cwd or cwd
            self._emit(
                "resume",
                f"Resuming run {run_id} after {resuming_phase.value} clarification ({len(request.clarification_answers)} answer(s))...",
            )
        else:
            effective_request = request
            run_id = generate_run_id(effective_request.prompt)

        max_ctx = effective_request.max_context_chars or self.config.max_context_chars
        ctx_res = build_context_bundle_with_meta(
            context_files=effective_request.context_files,
            cwd=cwd,
            include_git_diff=effective_request.include_git_diff,
            staged_diff_only=effective_request.staged_diff_only,
            max_total_chars=max_ctx,
        )
        context_bundle = ctx_res.content
        context_warnings = list(ctx_res.warnings)
        for warn in context_warnings:
            self._emit("context_warning", warn)

        if prior_checkpoint is not None:
            resolved_seats = list(prior_checkpoint.resolved_seats)
            chair_spec: SeatSpec | str = effective_request.chair
        else:
            resolved_seats, chair_spec = self._resolve_lineup(effective_request)

        # ------------------------------------------------------------------
        # Stage 0: Pre-Stage 1 Clarification Triage (on by default, auto-skips if clear)
        # ------------------------------------------------------------------
        should_run_pre_stage1 = (
            resuming_phase is None
            and effective_request.allow_questions
            and effective_request.max_clarification_rounds >= 1
            and not clarifications
        )
        if should_run_pre_stage1:
            pre_questions = await self._run_pre_stage1_clarification(
                sem=sem,
                resolved_seats=resolved_seats,
                request=effective_request,
                context_bundle=context_bundle,
            )
            if pre_questions:
                self._emit(
                    "clarify_questions",
                    f"Pre-Stage 1: Council raised {len(pre_questions)} clarifying question(s) before drafting proposals.",
                )
                answered = await self._invoke_clarify_callback(ClarificationPhase.PRE_STAGE1, pre_questions)
                if answered is None:
                    placeholder_chair = resolved_seats[0] if isinstance(chair_spec, str) else chair_spec
                    paused = CouncilRunResult(
                        run_id=run_id,
                        status=RunStatus.NEEDS_CLARIFICATION,
                        request=effective_request,
                        resolved_seats=resolved_seats,
                        resolved_chair=placeholder_chair,
                        stage_outputs=[],
                        synthesis=_paused_synthesis_placeholder(placeholder_chair, ClarificationPhase.PRE_STAGE1),
                        clarification_phase=ClarificationPhase.PRE_STAGE1,
                        pending_questions=pre_questions,
                        clarifications=clarifications,
                        clarification_rounds_completed=clarification_rounds_completed,
                        context_warnings=context_warnings,
                    )
                    return save_run_result(paused, self.config, cwd=cwd) if effective_request.save_run else paused

                clarifications.extend(answered)
                clarification_rounds_completed += 1
            else:
                self._emit("clarify_clear", "Pre-Stage 1: Prompt is clear — proceeding to Stage 1.")

        clarifications_block = format_clarifications_block(clarifications)
        can_raise_pre_synthesis_blockers = (
            effective_request.allow_questions
            and clarification_rounds_completed < effective_request.max_clarification_rounds
        )

        # ------------------------------------------------------------------
        # Stage 1 & Stage 2 (or restore directly from PRE_SYNTHESIS checkpoint!)
        # ------------------------------------------------------------------
        if resuming_phase == ClarificationPhase.PRE_SYNTHESIS and prior_checkpoint is not None:
            all_stage_outputs = list(prior_checkpoint.stage_outputs)
            degraded_seats = list(prior_checkpoint.degraded_seats)
            leaderboard = list(prior_checkpoint.leaderboard)
            consensus_score = prior_checkpoint.consensus_score
            early_stopped = prior_checkpoint.early_stopped
            gate_summary = prior_checkpoint.gate_summary

            labeled_proposals = [
                o for o in all_stage_outputs if o.stage == "stage1_proposal" and o.response.ok and o.anonymous_label
            ]
            healthy_seats = [p.seat for p in labeled_proposals] or resolved_seats
            if effective_request.mode == DeliberationMode.MOA:
                secondary_outputs = [
                    o for o in all_stage_outputs if o.stage == "moa_layer_final" and o.response.ok
                ] or [o for o in all_stage_outputs if o.stage.startswith("moa_layer_") and o.response.ok]
            elif effective_request.mode == DeliberationMode.DEBATE:
                secondary_outputs = [
                    o for o in all_stage_outputs if o.stage in ("stage2_red_team", "stage3_rebuttal") and o.response.ok
                ]
            else:
                secondary_outputs = [
                    o for o in all_stage_outputs if o.stage == "stage2_peer_review" and o.response.ok
                ]
        else:
            all_stage_outputs = []
            degraded_seats = []
            leaderboard = []
            consensus_score = None
            early_stopped = False
            gate_summary = None

            # --------------------------------------------------------------
            # Stage 1: Independent Parallel Proposals
            # --------------------------------------------------------------
            self._emit(
                "stage1",
                f"Stage 1 ({effective_request.mode.value}): Querying {len(resolved_seats)} council member(s) concurrently...",
            )
            raw_proposals = await self._run_stage_seats(
                sem=sem,
                seat_messages=[
                    (
                        seat,
                        build_stage1_messages(
                            prompt=effective_request.prompt,
                            mode=effective_request.mode,
                            lens=seat.lens,
                            context_bundle=context_bundle,
                            clarifications_block=clarifications_block,
                            allow_blocking_questions=can_raise_pre_synthesis_blockers,
                        ),
                    )
                    for seat in resolved_seats
                ],
                request=effective_request,
                stage_name="stage1_proposal",
                stage_label="Stage 1",
            )

            for out in raw_proposals:
                if effective_request.mode == DeliberationMode.GATE and out.response.ok:
                    out.gate_vote = parse_gate_verdict(out.response.content)
                if not out.response.ok:
                    degraded_seats.append(f"{out.seat.label()} ({out.response.error or 'failed'})")

            labeled_proposals, label_map = assign_anonymous_labels(raw_proposals)
            valid_labels = list(label_map.keys())
            failed_stage1 = [p for p in raw_proposals if not p.response.ok]
            all_stage_outputs.extend(labeled_proposals)
            all_stage_outputs.extend(failed_stage1)

            if not labeled_proposals:
                err_detail = "; ".join(degraded_seats) or "No council seat returned a valid response."
                fallback_chair = resolved_seats[0] if isinstance(chair_spec, str) else chair_spec
                empty_res = CouncilRunResult(
                    run_id=run_id,
                    status=RunStatus.COMPLETED,
                    request=effective_request,
                    resolved_seats=resolved_seats,
                    resolved_chair=fallback_chair,
                    stage_outputs=all_stage_outputs,
                    degraded_seats=degraded_seats,
                    clarifications=clarifications,
                    clarification_rounds_completed=clarification_rounds_completed,
                    context_warnings=context_warnings,
                    synthesis=ProviderResponse(
                        provider=fallback_chair.provider,
                        model=fallback_chair.model or "default",
                        effort=fallback_chair.effort,
                        ok=False,
                        error=f"All Stage 1 council seats failed: {err_detail}",
                    ),
                )
                return save_run_result(empty_res, self.config, cwd=cwd) if effective_request.save_run else empty_res

            healthy_seats = [p.seat for p in labeled_proposals]
            secondary_outputs = []

            # --------------------------------------------------------------
            # Mode Branching: QUICK vs MOA vs DEBATE vs PEER_REVIEW/RFC/ASSESS/GATE
            # --------------------------------------------------------------
            if effective_request.mode == DeliberationMode.QUICK or len(labeled_proposals) == 1:
                if len(labeled_proposals) == 1 and effective_request.mode == DeliberationMode.GATE:
                    gate_summary, consensus_score = summarize_gate_votes(labeled_proposals)

            elif effective_request.mode == DeliberationMode.MOA:
                current_layer = labeled_proposals
                total_layers = max(2, effective_request.moa_layers)
                for layer_num in range(2, total_layers + 1):
                    self._emit("moa", f"MoA Layer {layer_num}/{total_layers}: Refining across {len(healthy_seats)} seat(s)...")
                    layer_stage = "moa_layer_final" if layer_num == total_layers else f"moa_layer_{layer_num}"
                    layer_outputs = await self._run_stage_seats(
                        sem=sem,
                        seat_messages=[
                            (
                                seat,
                                build_moa_refinement_messages(
                                    prompt=effective_request.prompt,
                                    prior_layer_outputs=current_layer,
                                    layer_index=layer_num,
                                    lens=seat.lens,
                                    context_bundle=context_bundle,
                                    clarifications_block=clarifications_block,
                                    allow_blocking_questions=can_raise_pre_synthesis_blockers and (layer_num == total_layers),
                                ),
                            )
                            for seat in healthy_seats
                        ],
                        request=effective_request,
                        stage_name=layer_stage,
                        stage_label=f"MoA Layer {layer_num}/{total_layers}",
                    )
                    layer_res = [r for r in layer_outputs if r.response.ok]
                    if layer_res:
                        all_stage_outputs.extend(layer_res)
                        secondary_outputs = layer_res
                        current_layer = layer_res

            elif effective_request.mode == DeliberationMode.DEBATE:
                critics = [s for s in healthy_seats if s.lens and "devil" in s.lens.lower()]
                if not critics:
                    critics = healthy_seats

                self._emit("debate_redteam", f"Stage 2 (Red-Team): Running {len(critics)} adversarial critique(s)...")
                rt_outputs = await self._run_stage_seats(
                    sem=sem,
                    seat_messages=[
                        (
                            critic,
                            build_red_team_messages(
                                prompt=effective_request.prompt,
                                labeled_proposals=labeled_proposals,
                                context_bundle=context_bundle,
                                clarifications_block=clarifications_block,
                                allow_blocking_questions=can_raise_pre_synthesis_blockers,
                            ),
                        )
                        for critic in critics
                    ],
                    request=effective_request,
                    stage_name="stage2_red_team",
                    stage_label="Stage 2 Red-Team",
                )
                for r in rt_outputs:
                    if r.response.ok:
                        r.parsed_ranking = parse_ranking_from_text(r.response.content, valid_labels)

                all_stage_outputs.extend(rt_outputs)
                leaderboard, consensus_score = calculate_aggregate_rankings(labeled_proposals, rt_outputs)

                valid_rt = [r for r in rt_outputs if r.response.ok]
                if len(valid_rt) >= 2 and consensus_score is not None and consensus_score >= 0.90:
                    early_stopped = True
                    secondary_outputs = valid_rt
                    self._emit("early_stop", f"High consensus ({consensus_score:.2f}) reached; skipping rebuttal round.")
                else:
                    self._emit("debate_rebuttal", f"Stage 3 (Rebuttal): {len(labeled_proposals)} proposer(s) hardening designs...")
                    rebuttal_outputs = await self._run_stage_seats(
                        sem=sem,
                        seat_messages=[
                            (
                                prop.seat,
                                build_rebuttal_messages(
                                    prompt=effective_request.prompt,
                                    own_proposal=prop,
                                    all_proposals=labeled_proposals,
                                    red_team_critiques=valid_rt,
                                    lens=prop.seat.lens,
                                    context_bundle=context_bundle,
                                    clarifications_block=clarifications_block,
                                    allow_blocking_questions=can_raise_pre_synthesis_blockers,
                                ),
                            )
                            for prop in labeled_proposals
                        ],
                        request=effective_request,
                        stage_name="stage3_rebuttal",
                        stage_label="Stage 3 Rebuttal",
                    )
                    rebuttals = [r for r in rebuttal_outputs if r.response.ok]
                    all_stage_outputs.extend(rebuttals)
                    secondary_outputs = valid_rt + rebuttals

            else:
                if effective_request.mode == DeliberationMode.GATE:
                    initial_gate, initial_agree = summarize_gate_votes(labeled_proposals)
                    _ = initial_gate, initial_agree

                self._emit("stage2", f"Stage 2: Running blind peer review across {len(healthy_seats)} council member(s)...")
                reviews = await self._run_stage_seats(
                    sem=sem,
                    seat_messages=[
                        (
                            seat,
                            build_peer_review_messages(
                                prompt=effective_request.prompt,
                                mode=effective_request.mode,
                                labeled_proposals=labeled_proposals,
                                lens=seat.lens,
                                context_bundle=context_bundle,
                                clarifications_block=clarifications_block,
                                allow_blocking_questions=can_raise_pre_synthesis_blockers,
                            ),
                        )
                        for seat in healthy_seats
                    ],
                    request=effective_request,
                    stage_name="stage2_peer_review",
                    stage_label="Stage 2",
                )
                for rev in reviews:
                    if rev.response.ok:
                        rev.parsed_ranking = parse_ranking_from_text(rev.response.content, valid_labels)
                        if effective_request.mode == DeliberationMode.GATE:
                            rev.gate_vote = parse_gate_verdict(rev.response.content)

                all_stage_outputs.extend(reviews)
                secondary_outputs = [r for r in reviews if r.response.ok]
                leaderboard, consensus_score = calculate_aggregate_rankings(labeled_proposals, secondary_outputs)

                if effective_request.mode == DeliberationMode.GATE:
                    vote_sources = [r for r in secondary_outputs if r.gate_vote is not None] or labeled_proposals
                    gate_summary, gate_agree = summarize_gate_votes(vote_sources)
                    if consensus_score is None:
                        consensus_score = gate_agree

            # --------------------------------------------------------------
            # Pre-Synthesis Critical Blocker Gate (zero extra LLM calls if none raised)
            # --------------------------------------------------------------
            if can_raise_pre_synthesis_blockers:
                blockers = self._extract_pre_synthesis_blockers(
                    labeled_proposals + secondary_outputs,
                    start_index=len(clarifications) + 1,
                )
                if blockers:
                    self._emit(
                        "clarify_questions",
                        f"Pre-Synthesis: Council flagged {len(blockers)} critical blocking question(s) before final verdict.",
                    )
                    answered_blockers = await self._invoke_clarify_callback(
                        ClarificationPhase.PRE_SYNTHESIS,
                        blockers,
                    )
                    if answered_blockers is None:
                        if isinstance(chair_spec, str) and chair_spec == "auto":
                            tentative_chair = select_auto_chair(leaderboard, healthy_seats)
                        elif isinstance(chair_spec, SeatSpec):
                            tentative_chair = chair_spec
                        else:
                            tentative_chair = healthy_seats[0]

                        paused = CouncilRunResult(
                            run_id=run_id,
                            status=RunStatus.NEEDS_CLARIFICATION,
                            request=effective_request,
                            resolved_seats=resolved_seats,
                            resolved_chair=tentative_chair,
                            stage_outputs=all_stage_outputs,
                            leaderboard=leaderboard,
                            consensus_score=consensus_score,
                            early_stopped=early_stopped,
                            gate_summary=gate_summary,
                            synthesis=_paused_synthesis_placeholder(tentative_chair, ClarificationPhase.PRE_SYNTHESIS),
                            degraded_seats=degraded_seats,
                            clarification_phase=ClarificationPhase.PRE_SYNTHESIS,
                            pending_questions=blockers,
                            clarifications=clarifications,
                            clarification_rounds_completed=clarification_rounds_completed,
                            context_warnings=context_warnings,
                        )
                        return save_run_result(paused, self.config, cwd=cwd) if effective_request.save_run else paused

                    clarifications.extend(answered_blockers)
                    clarification_rounds_completed += 1
                    clarifications_block = format_clarifications_block(clarifications)

        # ------------------------------------------------------------------
        # Stage 3: Resolve Chair (`auto` or explicit) & Synthesize Verdict
        # ------------------------------------------------------------------
        if isinstance(chair_spec, str) and chair_spec == "auto":
            preferred_chair = select_auto_chair(leaderboard, healthy_seats)
        elif isinstance(chair_spec, SeatSpec):
            preferred_chair = chair_spec
        else:
            preferred_chair = healthy_seats[0]

        gate_text = ""
        if gate_summary is not None:
            gate_text = (
                f"Overall Gate Verdict: {gate_summary.overall_verdict.value} "
                f"(APPROVE={gate_summary.approve_count}, "
                f"APPROVE_WITH_CHANGES={gate_summary.approve_with_changes_count}, "
                f"BLOCK={gate_summary.block_count})"
            )

        self._emit("stage3", f"Stage 3: Synthesizing final verdict via Chair ({preferred_chair.label()})...")
        chair_msgs = build_chair_synthesis_messages(
            prompt=effective_request.prompt,
            mode=effective_request.mode,
            proposals=labeled_proposals,
            critiques_or_rebuttals=secondary_outputs,
            leaderboard=leaderboard,
            gate_summary_text=gate_text,
            context_bundle=context_bundle,
            clarifications_block=clarifications_block,
        )
        effective_chair, synthesis_resp = await self._synthesize_with_fallback(
            sem=sem,
            preferred_chair=preferred_chair,
            fallback_seats=healthy_seats,
            messages=chair_msgs,
            request=effective_request,
        )

        result = CouncilRunResult(
            run_id=run_id,
            status=RunStatus.COMPLETED,
            request=effective_request,
            resolved_seats=resolved_seats,
            resolved_chair=effective_chair,
            stage_outputs=all_stage_outputs,
            leaderboard=leaderboard,
            consensus_score=consensus_score,
            early_stopped=early_stopped,
            gate_summary=gate_summary,
            synthesis=synthesis_resp,
            degraded_seats=degraded_seats,
            clarification_phase=None,
            pending_questions=[],
            clarifications=clarifications,
            clarification_rounds_completed=clarification_rounds_completed,
            context_warnings=context_warnings,
        )

        if effective_request.save_run:
            result = save_run_result(result, self.config, cwd=cwd)
        return result
