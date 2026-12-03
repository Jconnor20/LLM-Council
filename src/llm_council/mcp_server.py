"""FastMCP stdio server exposing LLM-Council tools to Claude, Antigravity, and Codex."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Annotated

try:
    from mcp.server.mcpserver import Context, MCPServer
except ImportError:  # pragma: no cover - mcp 1.x fallback
    from mcp.server.fastmcp import Context, FastMCP as MCPServer  # type: ignore[no-redef]

from llm_council.clarification import build_clarification_answers
from llm_council.config import (
    PresetConfig,
    delete_preset,
    get_preset_sources,
    load_config,
    set_default_preset,
    upsert_preset,
)
from llm_council.models import (
    CouncilRequest,
    CouncilRunResult,
    DeliberationMode,
    EffortLevel,
    RepoAccessMode,
    RunStatus,
    SeatSpec,
    parse_seat_spec,
)
from llm_council.orchestrator import CouncilOrchestrator
from llm_council.providers.registry import ProviderRegistry
from llm_council.storage import load_saved_run


mcp = MCPServer(
    "llm-council",
    instructions=(
        "Multi-model LLM Council combining subscription CLIs (Claude, Codex, Antigravity) "
        "and free/local models (Ollama, OpenRouter :free, Groq, Cerebras) for hard architecture, "
        "engineering, trade-off benchmarking, and pre-implementation Decision Gate reviews."
    ),
)


class _MCPProgressBridge:
    """Forwards synchronous orchestrator progress events to MCP log & progress notifications."""

    def __init__(self, ctx: Context | None) -> None:
        self._ctx = ctx
        self._step = 0
        self._tasks: list[asyncio.Task[object]] = []

    def on_event(self, phase: str, detail: str) -> None:
        if self._ctx is None:
            return
        self._step += 1
        step = self._step
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        self._tasks.append(loop.create_task(self._emit(phase, detail, step)))

    async def _emit(self, phase: str, detail: str, step: int) -> None:
        if self._ctx is None:
            return
        try:
            if phase == "seat_error":
                await self._ctx.warning(detail)
            else:
                await self._ctx.info(detail)
        except Exception:
            pass
        try:
            await self._ctx.report_progress(progress=float(step), message=detail)
        except Exception:
            pass

    async def flush(self) -> None:
        if self._tasks:
            await asyncio.gather(*self._tasks, return_exceptions=True)
            self._tasks.clear()


def _format_mcp_run_summary(result: CouncilRunResult, include_proposals: bool = False) -> str:
    parts: list[str] = [
        f"# Council Run `{result.run_id}`",
        f"- **Status:** `{result.status.value}`"
        + (f" (`{result.clarification_phase.value}`)" if result.clarification_phase else ""),
        f"- **Mode:** `{result.request.mode.value}` | **Chair:** `{result.resolved_chair.label()}`",
        "- **Seats:** " + ", ".join(f"`{s.label()}`" for s in result.resolved_seats),
    ]
    if result.consensus_score is not None:
        parts.append(f"- **Peer Consensus:** `{result.consensus_score:.2f}`")
    if result.early_stopped:
        parts.append("- **Early Stopped:** `True` (high consensus)")
    if result.degraded_seats:
        parts.append("- **Degraded Seats:** " + "; ".join(result.degraded_seats))
    if result.context_warnings:
        parts.append("- **Context Warnings:** " + "; ".join(result.context_warnings))
    if result.saved_markdown_path:
        parts.append(f"- **Full Transcript:** `{result.saved_markdown_path}`")

    if result.clarifications:
        parts.extend(["", "## Confirmed Clarifications (Q&A)"])
        for item in result.clarifications:
            parts.append(f"- **{item.question_id}:** {item.question} -> **{item.answer}**")

    if result.status == RunStatus.NEEDS_CLARIFICATION:
        phase_desc = (
            "before drafting Stage 1 proposals"
            if (result.clarification_phase and result.clarification_phase.value == "pre_stage1")
            else "before Stage 3 Chairman synthesis (Stage 1 & Stage 2 outputs are checkpointed and will NOT be re-run)"
        )
        parts.extend(
            [
                "",
                "## Action Required: Council Clarifying Questions",
                f"The Council paused {phase_desc} to resolve material ambiguities:",
                "",
            ]
        )
        for q in result.pending_questions:
            raised = f" *(raised by {', '.join(f'`{s}`' for s in q.raised_by)})*" if q.raised_by else ""
            parts.append(f"### {q.id}. {q.question}{raised}")
            if q.why_it_matters:
                parts.append(f"- **Why it matters:** {q.why_it_matters}")
            if q.suggested_options:
                parts.append("- **Suggested options:** " + " | ".join(q.suggested_options))
            if q.default_assumption:
                parts.append(f"- **Default assumption if unanswered:** {q.default_assumption}")
            parts.append("")

        parts.extend(
            [
                "### How to Resume",
                "Answer any repo-factual questions directly from workspace context and ask the user for any product/scope decisions, "
                "then call **`council_answer`**:",
                f'- `council_answer(run_id="{result.run_id}", answers={{"Q1": "...", ...}})`',
                f'- Or proceed immediately with the Council\'s default assumptions: `council_answer(run_id="{result.run_id}", use_defaults=True)`',
            ]
        )
        return "\n".join(parts)

    if result.gate_summary is not None:
        gs = result.gate_summary
        parts.extend(
            [
                "",
                f"## Gate Verdict: `{gs.overall_verdict.value}`",
                f"APPROVE: `{gs.approve_count}` | APPROVE_WITH_CHANGES: `{gs.approve_with_changes_count}` | BLOCK: `{gs.block_count}`",
            ]
        )
        if gs.blocking_seats:
            parts.append("Blocking seats: " + ", ".join(f"`{b}`" for b in gs.blocking_seats))

    if result.leaderboard:
        parts.extend(
            [
                "",
                "## Peer-Review Leaderboard (Self-Votes Excluded)",
                "| Rank | Proposal | Seat | Peer Borda | Peer Avg Rank | #1 Votes |",
                "| :---: | :--- | :--- | :---: | :---: | :---: |",
            ]
        )
        for idx, row in enumerate(result.leaderboard, 1):
            parts.append(
                f"| {idx} | {row.anonymous_label} | `{row.seat_label}` | "
                f"{row.peer_only_borda_points} | {row.peer_only_average_rank:.2f} | {row.first_place_votes} |"
            )

    parts.extend(
        [
            "",
            "## Chairman Synthesis",
            result.synthesis.content.strip() or f"[Synthesis failed: {result.synthesis.error}]",
        ]
    )

    if include_proposals:
        parts.extend(["", "## Individual Stage Outputs"])
        for out in result.stage_outputs:
            lbl = f" ({out.anonymous_label})" if out.anonymous_label else ""
            parts.append(f"\n### {out.stage} — `{out.seat.label()}`{lbl}")
            parts.append(out.response.content.strip() if out.response.ok else f"[Error: {out.response.error}]")

    return "\n".join(parts)


@mcp.tool()
async def council_deliberate(
    prompt: Annotated[str, "Problem statement, architecture question, or design challenge for the Council."],
    mode: Annotated[
        str,
        "Deliberation mode: 'peer-review' (default), 'rfc' (architecture ADR + Mermaid), 'assess' (trade-off matrix), 'debate' (red-team), 'gate' (approve/block), 'moa' (layered refinement), or 'quick'.",
    ] = "peer-review",
    num_members: Annotated[int | None, "Optional number of council seats (1-16). Scales or slices the model list."] = None,
    models: Annotated[
        str | None,
        "Comma-separated seat specs `provider[:model][@effort][#lens]`, e.g. 'claude:opus@high#systems,codex@high#security,antigravity@high#simplicity'. Uses preset if omitted.",
    ] = None,
    effort: Annotated[str | None, "Optional reasoning effort override: 'low', 'medium', 'high', 'xhigh', 'max', or 'ultra'."] = None,
    chair: Annotated[str, "Chairman spec (e.g. 'claude:opus@max') or 'auto' (#1 peer-ranked seat)."] = "auto",
    preset: Annotated[
        str | None,
        "Named preset ('flagship', 'architecture-rfc', 'plan-gate', 'red-team', 'hybrid-saver', 'free-moa', or custom).",
    ] = None,
    repo_access: Annotated[str, "Workspace access for CLI seats: 'none' (default) or 'read-only'."] = "none",
    context_files: Annotated[list[str] | None, "Optional file paths or globs relative to `cwd` to bundle into the prompt."] = None,
    include_git_diff: Annotated[bool, "Include `git diff` from `cwd` in the shared context."] = False,
    allow_questions: Annotated[
        bool,
        "Allow the Council to pause and ask clarifying questions before Stage 1 or final synthesis when material ambiguities exist (auto-skips if prompt is clear).",
    ] = True,
    max_clarification_rounds: Annotated[int, "Maximum clarification pause rounds (0-3, default 2)."] = 2,
    max_context_chars: Annotated[int | None, "Optional character budget override for bundled `context_files` (default 320,000)."] = None,
    cwd: Annotated[str | None, "Optional project directory path."] = None,
    ctx: Context | None = None,
) -> str:
    """Convene the multi-LLM Council to solve a complex problem or design an architecture."""
    work_dir = cwd or str(Path.cwd())
    cfg = load_config(cwd=work_dir)
    explicit_eff = EffortLevel(effort.strip().lower()) if effort else None
    fallback_eff = explicit_eff or EffortLevel.HIGH
    delib_mode = DeliberationMode(mode.strip().lower())
    access = RepoAccessMode(repo_access.strip().lower())

    seats: list[SeatSpec] = []
    resolved_chair: SeatSpec | str = "auto"

    if models:
        seats = [parse_seat_spec(item, default_effort=fallback_eff) for item in models.split(",") if item.strip()]
    elif preset:
        p_cfg, seats, resolved_chair = cfg.resolve_preset_seats(preset, effort_override=explicit_eff)
        if mode == "peer-review":
            delib_mode = p_cfg.mode
        if repo_access == "none" and p_cfg.repo_access != RepoAccessMode.NONE:
            access = p_cfg.repo_access
    else:
        p_cfg, seats, resolved_chair = cfg.resolve_preset_seats(cfg.default_preset, effort_override=explicit_eff)
        if mode == "peer-review":
            delib_mode = p_cfg.mode
        if repo_access == "none" and p_cfg.repo_access != RepoAccessMode.NONE:
            access = p_cfg.repo_access

    if chair.strip().lower() != "auto":
        resolved_chair = parse_seat_spec(chair, default_effort=fallback_eff)

    req = CouncilRequest(
        prompt=prompt,
        mode=delib_mode,
        num_members=num_members,
        seats=seats,
        chair=resolved_chair,  # type: ignore[arg-type]
        effort=fallback_eff,
        repo_access=access,
        context_files=context_files or [],
        include_git_diff=include_git_diff,
        allow_questions=allow_questions,
        max_clarification_rounds=max_clarification_rounds,
        max_context_chars=max_context_chars,
        cwd=work_dir,
    )

    bridge = _MCPProgressBridge(ctx)
    orchestrator = CouncilOrchestrator(cfg, on_event=bridge.on_event)
    try:
        result = await orchestrator.run(req)
    finally:
        await bridge.flush()
    return _format_mcp_run_summary(result, include_proposals=False)


@mcp.tool()
async def council_gate(
    review_focus: Annotated[str, "Instructions or focus areas for auditing the plan, RFC, or git diff."] = "Audit this plan/change for architectural flaws, missing edge cases, security issues, and accidental complexity.",
    context_files: Annotated[list[str] | None, "Plan/design files or code globs to audit (e.g. ['implementation_plan.md'])."] = None,
    include_git_diff: Annotated[bool, "Include current `git diff` changes."] = False,
    staged_only: Annotated[bool, "If `include_git_diff` is true, only include `git diff --staged`."] = False,
    num_members: Annotated[int | None, "Optional number of council reviewers."] = None,
    models: Annotated[str | None, "Optional comma-separated seat specs."] = None,
    effort: Annotated[str, "Reasoning effort: 'low', 'medium', 'high', or 'max'."] = "high",
    allow_questions: Annotated[
        bool,
        "Allow the Council to pause and ask clarifying questions before auditing or before final gate verdict (auto-skips if clear).",
    ] = True,
    max_clarification_rounds: Annotated[int, "Maximum clarification pause rounds (0-3, default 2)."] = 2,
    cwd: Annotated[str | None, "Optional project directory path."] = None,
    ctx: Context | None = None,
) -> str:
    """Run a strict pre-implementation Decision Gate (`APPROVE` | `APPROVE_WITH_CHANGES` | `BLOCK`) across multiple LLMs."""
    work_dir = cwd or str(Path.cwd())
    cfg = load_config(cwd=work_dir)
    eff = EffortLevel(effort.strip().lower())

    if models:
        seats = [parse_seat_spec(item, default_effort=eff) for item in models.split(",") if item.strip()]
        chair_spec: SeatSpec | str = "auto"
    else:
        _, seats, chair_spec = cfg.resolve_preset_seats("plan-gate", effort_override=eff)

    req = CouncilRequest(
        prompt=review_focus,
        mode=DeliberationMode.GATE,
        num_members=num_members,
        seats=seats,
        chair=chair_spec,  # type: ignore[arg-type]
        effort=eff,
        context_files=context_files or [],
        include_git_diff=include_git_diff,
        staged_diff_only=staged_only,
        allow_questions=allow_questions,
        max_clarification_rounds=max_clarification_rounds,
        cwd=work_dir,
    )
    bridge = _MCPProgressBridge(ctx)
    orchestrator = CouncilOrchestrator(cfg, on_event=bridge.on_event)
    try:
        result = await orchestrator.run(req)
    finally:
        await bridge.flush()
    return _format_mcp_run_summary(result, include_proposals=False)


@mcp.tool()
async def council_answer(
    run_id: Annotated[str, "Paused `run_id` (or 'latest') in `needs_clarification` status."] = "latest",
    answers: Annotated[
        dict[str, str] | str | None,
        "Answers keyed by question ID (e.g. {'Q1': 'Single-tenant local only', 'Q2': 'SQLite'}) or free-form text.",
    ] = None,
    use_defaults: Annotated[
        bool,
        "If true, accept the Council's default assumptions for any unanswered questions and resume immediately.",
    ] = False,
    cwd: Annotated[str | None, "Optional project directory path."] = None,
    ctx: Context | None = None,
) -> str:
    """Submit answers to a paused Council run's clarifying questions and resume deliberation from its checkpoint."""
    work_dir = cwd or str(Path.cwd())
    cfg = load_config(cwd=work_dir)
    prior = load_saved_run(run_id, cfg, cwd=work_dir)
    if prior.status != RunStatus.NEEDS_CLARIFICATION:
        raise ValueError(
            f"Run '{prior.run_id}' is not paused for clarification (status='{prior.status.value}'). "
            "Use `council_followup` for completed runs."
        )

    resolved_answers = build_clarification_answers(
        prior.pending_questions,
        raw_answers=answers,
        use_defaults=use_defaults,
    )
    req = CouncilRequest(
        prompt=prior.request.prompt,
        resume_run_id=prior.run_id,
        clarification_answers=resolved_answers,
        cwd=work_dir,
    )
    bridge = _MCPProgressBridge(ctx)
    orchestrator = CouncilOrchestrator(cfg, on_event=bridge.on_event)
    try:
        result = await orchestrator.run(req)
    finally:
        await bridge.flush()
    return _format_mcp_run_summary(result, include_proposals=False)


@mcp.tool()
async def council_followup(
    question: Annotated[str, "Follow-up question referencing a previous Council deliberation."],
    run_id: Annotated[str, "Previous `run_id` (or 'latest' for the most recent run)."] = "latest",
    chair: Annotated[str, "Optional override seat spec for answering the follow-up, or 'auto'."] = "auto",
    cwd: Annotated[str | None, "Optional project directory path."] = None,
    ctx: Context | None = None,
) -> str:
    """Ask a follow-up question on an existing Council run without re-running Stage 1 from scratch."""
    work_dir = cwd or str(Path.cwd())
    cfg = load_config(cwd=work_dir)
    resolved_chair = "auto" if chair.strip().lower() == "auto" else parse_seat_spec(chair)

    req = CouncilRequest(
        prompt=question,
        continue_run_id=run_id,
        chair=resolved_chair,  # type: ignore[arg-type]
        cwd=work_dir,
    )
    bridge = _MCPProgressBridge(ctx)
    orchestrator = CouncilOrchestrator(cfg, on_event=bridge.on_event)
    try:
        result = await orchestrator.run(req)
    finally:
        await bridge.flush()
    return _format_mcp_run_summary(result, include_proposals=False)


@mcp.tool()
async def council_read_run(
    run_id: Annotated[str, "Saved `run_id` (or 'latest')."] = "latest",
    include_raw_proposals: Annotated[bool, "Include every individual Stage 1 proposal and Stage 2 critique."] = True,
    cwd: Annotated[str | None, "Optional project directory path."] = None,
) -> str:
    """Inspect a saved Council deliberation, including raw individual proposals and peer critiques."""
    work_dir = cwd or str(Path.cwd())
    cfg = load_config(cwd=work_dir)
    result = load_saved_run(run_id, cfg, cwd=work_dir)
    return _format_mcp_run_summary(result, include_proposals=include_raw_proposals)


@mcp.tool()
async def council_status(
    cwd: Annotated[str | None, "Optional project directory path."] = None,
) -> str:
    """Check health of all subscription CLIs (Claude, Codex, Antigravity), local Ollama, free APIs, and presets."""
    cfg = load_config(cwd=cwd)
    registry = ProviderRegistry(cfg)
    statuses = await registry.check_all_health()

    lines = [
        "# LLM-Council Provider Status",
        "",
        "| Provider | Ready | Details | Sample Models |",
        "| :--- | :---: | :--- | :--- |",
    ]
    for st in statuses:
        icon = "YES" if st.available else "NO"
        samples = ", ".join(st.sample_models[:4]) if st.sample_models else "-"
        lines.append(f"| `{st.provider}` | {icon} | {st.detail} | {samples} |")

    lines.extend(["", "## Available Presets"])
    sources = get_preset_sources(cwd=cwd)
    for name, p in cfg.presets.items():
        default_tag = " *(default)*" if name == cfg.default_preset else ""
        src_tag = sources.get(name, "user")
        lines.append(
            f"- **`{name}`**{default_tag} [`{src_tag}`, `{p.mode.value}`]: {p.description} — Seats: `{', '.join(p.seats)}` (Chair: `{p.chair}`)"
        )

    return "\n".join(lines)


@mcp.tool()
async def council_save_preset(
    name: Annotated[str, "Preset name to create or update (e.g. 'deep-arch' or 'flagship')."],
    models: Annotated[
        str | None,
        "Comma-separated seat specs `provider[:model][@effort][#lens]`. Required for new presets; optional when editing an existing preset.",
    ] = None,
    mode: Annotated[str | None, "Deliberation mode ('peer-review', 'rfc', 'assess', 'debate', 'gate', 'moa', 'quick')."] = None,
    effort: Annotated[str | None, "Default preset effort ('low', 'medium', 'high', 'xhigh', 'max', 'ultra')."] = None,
    chair: Annotated[str | None, "Chair spec (e.g. 'claude:opus@max') or 'auto'."] = None,
    repo_access: Annotated[str | None, "Workspace access ('none' or 'read-only')."] = None,
    description: Annotated[str | None, "Human-readable description of the preset."] = None,
    set_default: Annotated[bool, "Make this preset the active default."] = False,
    local: Annotated[bool, "Save into project-local `<cwd>/council.toml` instead of global `~/.llm-council/config.toml`."] = False,
    cwd: Annotated[str | None, "Optional project directory path."] = None,
) -> str:
    """Create a new Council preset or edit an existing preset (supports partial field updates)."""
    work_dir = cwd or str(Path.cwd())
    cfg = load_config(cwd=work_dir)
    existing = cfg.presets.get(name.strip())

    if existing is None and not models:
        raise ValueError(f"Preset '{name}' does not exist yet; provide `models` (comma-separated seat specs) to create it.")

    seat_list = (
        [s.strip() for s in models.split(",") if s.strip()]
        if models is not None
        else list(existing.seats)  # type: ignore[union-attr]
    )
    resolved_preset = PresetConfig(
        description=description if description is not None else (existing.description if existing else f"Custom preset '{name}'"),
        mode=DeliberationMode(mode.strip().lower()) if mode else (existing.mode if existing else DeliberationMode.PEER_REVIEW),
        effort=EffortLevel(effort.strip().lower()) if effort else (existing.effort if existing else EffortLevel.HIGH),
        seats=seat_list,
        chair=chair.strip() if chair is not None else (existing.chair if existing else "auto"),
        repo_access=RepoAccessMode(repo_access.strip().lower()) if repo_access else (existing.repo_access if existing else RepoAccessMode.NONE),
    )

    saved_path = upsert_preset(name=name, preset=resolved_preset, set_default=set_default, local=local, cwd=work_dir)
    action_word = "Updated" if existing else "Created"
    default_msg = " (and set as default)" if set_default else ""
    return (
        f"{action_word} preset `{name.strip()}`{default_msg} in `{saved_path}`:\n"
        f"- **Mode:** `{resolved_preset.mode.value}` | **Effort:** `{resolved_preset.effort.value}` | **Chair:** `{resolved_preset.chair}`\n"
        f"- **Seats:** `{', '.join(resolved_preset.seats)}`"
    )


@mcp.tool()
async def council_delete_preset(
    name: Annotated[str, "Preset name to delete (or reset to built-in defaults if overriding a built-in preset)."],
    set_new_default: Annotated[str | None, "Optional preset name to set as the new `default_preset` instead."] = None,
    local: Annotated[bool, "Delete from `<cwd>/council.toml` instead of `~/.llm-council/config.toml`."] = False,
    cwd: Annotated[str | None, "Optional project directory path."] = None,
) -> str:
    """Delete a custom Council preset (or remove an override on a built-in preset)."""
    work_dir = cwd or str(Path.cwd())
    path, action = delete_preset(name=name, local=local, cwd=work_dir)
    if set_new_default:
        set_default_preset(set_new_default, local=local, cwd=work_dir)
    verb = "Reset built-in override for" if action == "reset_to_builtin" else "Deleted custom preset"
    return f"{verb} `{name.strip()}` in `{path}`."


@mcp.tool()
async def council_list_models(
    provider: Annotated[str | None, "Optional provider filter ('claude', 'codex', 'antigravity', 'ollama', 'openrouter', 'groq', 'cerebras')."] = None,
    cwd: Annotated[str | None, "Optional project directory path."] = None,
) -> str:
    """List live discovered model slugs and ergonomic family shorthands per provider."""
    cfg = load_config(cwd=cwd)
    registry = ProviderRegistry(cfg)
    targets = (
        [provider.strip().lower()]
        if provider
        else ["claude", "codex", "antigravity", "ollama", "openrouter", "groq", "cerebras"]
    )
    sections: list[str] = ["# Available Council Models"]
    for p in targets:
        models = await registry.get(p).list_models()
        sections.append(f"\n## `{p}`")
        if models:
            sections.extend(f"- `{m}`" for m in models)
        else:
            sections.append("- *(none discovered / API key unset)*")
    return "\n".join(sections)


def main() -> None:
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
