"""Rich terminal CLI (`council`) for running, gating, configuring, and integrating LLM-Council."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from typing import Annotated, Optional

import typer
from rich.console import Console
from rich.markdown import Markdown
from rich.markup import escape
from rich.panel import Panel
from rich.prompt import Confirm, Prompt
from rich.table import Table

from llm_council.clarification import build_clarification_answers
from llm_council.config import (
    PresetConfig,
    delete_preset,
    get_preset_sources,
    load_config,
    save_user_config,
    set_default_preset,
    upsert_preset,
    user_config_path,
)
from llm_council.integrations.installer import install_integrations
from llm_council.models import (
    ClarificationAnswer,
    ClarificationPhase,
    ClarificationQuestion,
    CouncilRequest,
    CouncilRunResult,
    DeliberationMode,
    EffortLevel,
    GateVerdict,
    RepoAccessMode,
    RunStatus,
    SeatSpec,
    parse_seat_spec,
)
from llm_council.orchestrator import CouncilOrchestrator
from llm_council.providers.registry import ProviderRegistry
from llm_council.storage import format_run_markdown, list_saved_runs, load_saved_run


if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
    except Exception:
        pass

app = typer.Typer(
    name="council",
    help="Multi-model LLM Council across Claude, Codex, Antigravity, Ollama, OpenRouter (:free), Groq, and Cerebras.",
    no_args_is_help=True,
)
preset_app = typer.Typer(
    name="preset",
    help="Add, edit, inspect, set default, or delete Council presets.",
    no_args_is_help=True,
)
app.add_typer(preset_app, name="preset")
console = Console()
err_console = Console(stderr=True)


def _render_result(result: CouncilRunResult, raw: bool = False, show_proposals: bool = False) -> None:
    if raw:
        sys.stdout.write(format_run_markdown(result) + "\n")
        return

    meta_lines = [
        f"[bold]Run ID:[/bold] `{result.run_id}`",
        f"[bold]Mode:[/bold] `{result.request.mode.value}`  |  [bold]Chair:[/bold] `{result.resolved_chair.label()}`",
        "[bold]Members:[/bold] " + ", ".join(f"`{s.label()}`" for s in result.resolved_seats),
    ]
    if result.consensus_score is not None:
        meta_lines.append(f"[bold]Peer Consensus Score:[/bold] `{result.consensus_score:.2f}`")
    if result.early_stopped:
        meta_lines.append("[green]Early Stopped:[/green] High peer consensus reached without extra rebuttal round.")
    if result.degraded_seats:
        meta_lines.append("[yellow]Degraded Seats:[/yellow] " + "; ".join(result.degraded_seats))
    if result.context_warnings:
        meta_lines.append("[yellow]Context Warnings:[/yellow] " + "; ".join(escape(w) for w in result.context_warnings))
    if result.saved_markdown_path:
        meta_lines.append(f"[dim]Saved Report:[/dim] {result.saved_markdown_path}")

    console.print(Panel("\n".join(meta_lines), title="LLM Council Summary", border_style="cyan"))

    if result.clarifications:
        qa_lines = [
            f"[bold]{escape(c.question_id)}:[/bold] {escape(c.question)}\n  [green]->[/green] {escape(c.answer)}"
            for c in result.clarifications
        ]
        console.print(Panel("\n".join(qa_lines), title="Confirmed Clarifications (Q&A)", border_style="blue"))

    if result.status == RunStatus.NEEDS_CLARIFICATION:
        phase_str = result.clarification_phase.value if result.clarification_phase else "clarification"
        q_lines: list[str] = [
            f"[bold yellow]Council paused ({phase_str}) to resolve ambiguity before continuing:[/bold yellow]",
            "",
        ]
        for q in result.pending_questions:
            raised = f" [dim]({', '.join(q.raised_by)})[/dim]" if q.raised_by else ""
            q_lines.append(f"[bold]{escape(q.id)}.[/bold] {escape(q.question)}{raised}")
            if q.why_it_matters:
                q_lines.append(f"   [dim]Why it matters:[/dim] {escape(q.why_it_matters)}")
            if q.suggested_options:
                q_lines.append("   [dim]Options:[/dim] " + " | ".join(escape(o) for o in q.suggested_options))
            if q.default_assumption:
                q_lines.append(f"   [dim]Default:[/dim] {escape(q.default_assumption)}")
            q_lines.append("")
        q_lines.append(f"[bold cyan]Resume with:[/bold cyan] `council answer {result.run_id}` (or `--use-defaults`)")
        console.print(Panel("\n".join(q_lines).rstrip(), title="Clarifying Questions Needed", border_style="yellow"))
        return

    if result.gate_summary is not None:
        gs = result.gate_summary
        color = {
            GateVerdict.APPROVE: "green",
            GateVerdict.APPROVE_WITH_CHANGES: "yellow",
            GateVerdict.BLOCK: "red",
        }[gs.overall_verdict]
        gate_body = (
            f"[bold {color}]OVERALL GATE VERDICT: {gs.overall_verdict.value}[/bold {color}]\n"
            f"APPROVE: {gs.approve_count}  |  APPROVE_WITH_CHANGES: {gs.approve_with_changes_count}  |  BLOCK: {gs.block_count}"
        )
        if gs.blocking_seats:
            gate_body += "\nBlocking Seats: " + ", ".join(gs.blocking_seats)
        console.print(Panel(gate_body, title="Decision Gate", border_style=color))

    if result.leaderboard:
        table = Table(title="Stage 2 Peer-Review Leaderboard (Self-Votes Excluded)", header_style="bold magenta")
        table.add_column("Rank", justify="center", width=6)
        table.add_column("Proposal", width=12)
        table.add_column("Seat", overflow="fold")
        table.add_column("Peer Borda", justify="right")
        table.add_column("Peer Avg Rank", justify="right")
        table.add_column("#1 Votes", justify="right")
        for idx, row in enumerate(result.leaderboard, 1):
            table.add_row(
                str(idx),
                row.anonymous_label,
                row.seat_label,
                f"{row.peer_only_borda_points:.1f}",
                f"{row.peer_only_average_rank:.2f}",
                str(row.first_place_votes),
            )
        console.print(table)

    if show_proposals:
        for out in result.stage_outputs:
            title = f"{out.stage} — {out.seat.label()}"
            if out.anonymous_label:
                title += f" ({out.anonymous_label})"
            title += f" [{out.response.latency_sec:.1f}s]"
            body = Markdown(out.response.content) if out.response.ok else f"[red]Error: {out.response.error}[/red]"
            console.print(Panel(body, title=title, border_style="blue"))

    synth_content = result.synthesis.content or f"**Synthesis Error:** {result.synthesis.error}"
    console.print(
        Panel(
            Markdown(synth_content),
            title=f"Chairman Verdict ({result.resolved_chair.label()})",
            border_style="green" if result.synthesis.ok else "red",
        )
    )


def _make_progress_callback(raw: bool):
    def _on_progress(phase: str, detail: str) -> None:
        if raw:
            return
        safe_detail = escape(detail)
        if phase == "seat_start":
            err_console.print(f"  [dim].. {safe_detail}[/dim]")
        elif phase == "seat_done":
            err_console.print(f"  [green]OK[/green] {safe_detail}")
        elif phase == "seat_error":
            err_console.print(f"  [red]FAIL[/red] {safe_detail}")
        elif phase == "context_warning":
            err_console.print(f"  [yellow]WARN[/yellow] {safe_detail}")
        elif phase in ("early_stop", "clarify_clear"):
            err_console.print(f"[green]>[/green] {safe_detail}")
        elif phase == "clarify_questions":
            err_console.print(f"[yellow]?[/yellow] [bold]{safe_detail}[/bold]")
        else:
            err_console.print(f"[cyan]>[/cyan] [bold]{safe_detail}[/bold]")

    return _on_progress


def _prompt_user_for_clarifications(
    phase: ClarificationPhase,
    questions: list[ClarificationQuestion],
) -> list[ClarificationAnswer]:
    """Interactively collect answers in the terminal (pressing Enter accepts the default assumption)."""
    phase_title = (
        "Pre-Stage 1 Clarifying Questions"
        if phase == ClarificationPhase.PRE_STAGE1
        else "Pre-Synthesis Critical Blocking Questions"
    )
    console.print(
        Panel(
            "Answer the Council's questions to remove ambiguity before continuing.\n"
            "[dim]Press Enter on any question to accept its default assumption, or enter 'defaults' to accept all remaining defaults.[/dim]",
            title=phase_title,
            border_style="yellow",
        )
    )

    answers: list[ClarificationAnswer] = []
    accept_remaining_defaults = False
    for q in questions:
        if accept_remaining_defaults:
            ans_text = (
                f"[Accepted default assumption] {q.default_assumption}"
                if q.default_assumption
                else "[No preference specified — use best engineering default]"
            )
            answers.append(ClarificationAnswer(question_id=q.id, question=q.question, answer=ans_text, phase=q.phase))
            continue

        raised = f" [dim](raised by {', '.join(q.raised_by)})[/dim]" if q.raised_by else ""
        console.print(f"\n[bold cyan]{escape(q.id)}.[/bold cyan] [bold]{escape(q.question)}[/bold]{raised}")
        if q.why_it_matters:
            console.print(f"   [dim]Why it matters:[/dim] {escape(q.why_it_matters)}")
        if q.suggested_options:
            for opt_idx, opt in enumerate(q.suggested_options, 1):
                console.print(f"   [dim]{opt_idx})[/dim] {escape(opt)}")
        if q.default_assumption:
            console.print(f"   [dim]Default if blank:[/dim] {escape(q.default_assumption)}")

        raw_val = Prompt.ask(f"   Answer for {q.id}", default="").strip()
        if raw_val.lower() in ("defaults", "default", "skip", "skip all"):
            accept_remaining_defaults = True
            raw_val = ""
        elif raw_val.isdigit() and q.suggested_options:
            opt_i = int(raw_val) - 1
            if 0 <= opt_i < len(q.suggested_options):
                raw_val = q.suggested_options[opt_i]

        if not raw_val:
            ans_text = (
                f"[Accepted default assumption] {q.default_assumption}"
                if q.default_assumption
                else "[No preference specified — use best engineering default]"
            )
        else:
            ans_text = raw_val

        answers.append(ClarificationAnswer(question_id=q.id, question=q.question, answer=ans_text, phase=q.phase))
    console.print("")
    return answers


@app.command("ask")
def ask_cmd(
    prompt: Annotated[Optional[str], typer.Argument(help="Problem, architecture RFC, or question (reads stdin if omitted).")] = None,
    mode: Annotated[DeliberationMode, typer.Option("--mode", "-m", help="Deliberation workflow topology.")] = DeliberationMode.PEER_REVIEW,
    members: Annotated[Optional[int], typer.Option("--members", "-n", min=1, max=16, help="Number of council seats.")] = None,
    models: Annotated[
        Optional[str],
        typer.Option(
            "--models",
            help="Comma-separated seat specs `provider[:model][@effort][#lens]` (e.g. 'claude:opus@high#systems,codex,antigravity').",
        ),
    ] = None,
    effort: Annotated[Optional[EffortLevel], typer.Option("--effort", "-e", help="Reasoning effort override across seats.")] = None,
    chair: Annotated[str, typer.Option("--chair", help="Chairman spec (e.g. 'claude:opus@max') or 'auto'.")] = "auto",
    preset: Annotated[Optional[str], typer.Option("--preset", "-p", help="Named council preset from config.")] = None,
    save_preset_name: Annotated[
        Optional[str],
        typer.Option("--save-preset", help="Save this run's model lineup, mode, effort, and chair as a reusable preset."),
    ] = None,
    repo_access: Annotated[RepoAccessMode, typer.Option("--repo-access", help="Workspace access for CLI agents.")] = RepoAccessMode.NONE,
    context: Annotated[Optional[list[str]], typer.Option("--context", "-c", help="Files or globs to bundle into prompt (repeatable).")] = None,
    git_diff: Annotated[bool, typer.Option("--git-diff", help="Bundle current `git diff` into context.")] = False,
    staged: Annotated[bool, typer.Option("--staged", help="When used with `--git-diff`, only bundle staged changes.")] = False,
    continue_run: Annotated[Optional[str], typer.Option("--continue", help="Follow up on a saved `run_id` (or 'latest').")] = None,
    clarify: Annotated[
        bool,
        typer.Option("--clarify/--no-clarify", help="Allow the Council to ask clarifying questions when material ambiguities exist (auto-skips if clear)."),
    ] = True,
    max_clarify_rounds: Annotated[
        int,
        typer.Option("--max-clarify-rounds", min=0, max=3, help="Max clarification rounds (pre-Stage 1 + pre-synthesis)."),
    ] = 2,
    max_context_chars: Annotated[
        Optional[int],
        typer.Option("--max-context-chars", min=10_000, max=2_000_000, help="Override shared character budget for bundled `--context` files."),
    ] = None,
    moa_layers: Annotated[int, typer.Option("--moa-layers", min=2, max=4, help="Number of layers in `moa` mode.")] = 2,
    show_proposals: Annotated[bool, typer.Option("--show-proposals", help="Print every individual proposal and critique.")] = False,
    no_save: Annotated[bool, typer.Option("--no-save", help="Do not persist run report to disk.")] = False,
    raw: Annotated[bool, typer.Option("--raw", help="Emit plain Markdown without Rich TUI borders.")] = False,
) -> None:
    """Convene the LLM Council on a complex problem or architecture design."""
    effective_prompt = prompt
    if not effective_prompt:
        if not sys.stdin.isatty():
            effective_prompt = sys.stdin.read().strip()
        if not effective_prompt:
            err_console.print("[red]Error:[/red] Provide a prompt argument or pipe text via stdin.")
            raise typer.Exit(code=1)

    cfg = load_config()
    effective_mode = mode
    effective_access = repo_access
    fallback_effort = effort or EffortLevel.HIGH
    seats: list[SeatSpec] = []
    resolved_chair: SeatSpec | str = "auto"

    try:
        if models:
            seats = [parse_seat_spec(s, default_effort=fallback_effort) for s in models.split(",") if s.strip()]
        elif preset:
            p_cfg, seats, resolved_chair = cfg.resolve_preset_seats(preset, effort_override=effort)
            if mode == DeliberationMode.PEER_REVIEW and p_cfg.mode != DeliberationMode.PEER_REVIEW:
                effective_mode = p_cfg.mode
            if repo_access == RepoAccessMode.NONE and p_cfg.repo_access != RepoAccessMode.NONE:
                effective_access = p_cfg.repo_access
        else:
            p_cfg, seats, resolved_chair = cfg.resolve_preset_seats(cfg.default_preset, effort_override=effort)
            if mode == DeliberationMode.PEER_REVIEW and p_cfg.mode != DeliberationMode.PEER_REVIEW:
                effective_mode = p_cfg.mode
            if repo_access == RepoAccessMode.NONE and p_cfg.repo_access != RepoAccessMode.NONE:
                effective_access = p_cfg.repo_access

        if chair.strip().lower() != "auto":
            resolved_chair = parse_seat_spec(chair, default_effort=fallback_effort)

        if save_preset_name:
            saved_p = PresetConfig(
                description=f"Saved from CLI ask ({effective_mode.value})",
                mode=effective_mode,
                effort=fallback_effort,
                seats=[s.label() for s in seats],
                chair="auto" if resolved_chair == "auto" else resolved_chair.label(),  # type: ignore[union-attr]
                repo_access=effective_access,
            )
            p_path = upsert_preset(save_preset_name, saved_p)
            if not raw:
                err_console.print(f"[green]Saved preset `{save_preset_name}` to {p_path}[/green]")
    except ValueError as exc:
        err_console.print(f"[red]Configuration Error:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    req = CouncilRequest(
        prompt=effective_prompt,
        mode=effective_mode,
        num_members=members,
        seats=seats,
        chair=resolved_chair,  # type: ignore[arg-type]
        effort=fallback_effort,
        repo_access=effective_access,
        context_files=context or [],
        include_git_diff=git_diff,
        staged_diff_only=staged,
        continue_run_id=continue_run,
        allow_questions=clarify,
        max_clarification_rounds=max_clarify_rounds,
        max_context_chars=max_context_chars,
        moa_layers=moa_layers,
        max_concurrency=cfg.max_concurrency,
        save_run=not no_save,
    )

    interactive_clarify = _prompt_user_for_clarifications if (sys.stdin.isatty() and not raw) else None
    orchestrator = CouncilOrchestrator(
        cfg,
        on_event=_make_progress_callback(raw=raw),
        on_clarify=interactive_clarify,
    )
    result = asyncio.run(orchestrator.run(req))
    _render_result(result, raw=raw, show_proposals=show_proposals)
    if result.status == RunStatus.COMPLETED and not result.synthesis.ok:
        raise typer.Exit(code=1)


@app.command("answer")
def answer_cmd(
    run_id: Annotated[str, typer.Argument(help="Paused `run_id` (or 'latest') awaiting clarification answers.")] = "latest",
    answers: Annotated[
        Optional[str],
        typer.Option("--answers", "-a", help="JSON object (e.g. '{\"Q1\": \"...\"}') or free-form answers string."),
    ] = None,
    use_defaults: Annotated[
        bool,
        typer.Option("--use-defaults", help="Accept the Council's default assumptions for any unanswered questions."),
    ] = False,
    show_proposals: Annotated[bool, typer.Option("--show-proposals", help="Print every individual proposal and critique.")] = False,
    raw: Annotated[bool, typer.Option("--raw", help="Emit plain Markdown without Rich TUI borders.")] = False,
) -> None:
    """Answer a paused Council run's clarifying questions and resume deliberation from its checkpoint."""
    cfg = load_config()
    try:
        prior = load_saved_run(run_id, cfg)
    except FileNotFoundError as exc:
        err_console.print(f"[red]Error:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    if prior.status != RunStatus.NEEDS_CLARIFICATION:
        err_console.print(
            f"[yellow]Run `{prior.run_id}` is already completed (status=`{prior.status.value}`).[/yellow]\n"
            f"Use `council ask --continue {prior.run_id} \"<question>\"` for follow-ups."
        )
        raise typer.Exit(code=1)

    if answers is not None or use_defaults:
        resolved_answers = build_clarification_answers(
            prior.pending_questions,
            raw_answers=answers,
            use_defaults=use_defaults,
        )
    elif sys.stdin.isatty() and not raw:
        resolved_answers = _prompt_user_for_clarifications(
            prior.clarification_phase or ClarificationPhase.PRE_STAGE1,
            prior.pending_questions,
        )
    else:
        err_console.print(
            "[red]Error:[/red] Non-interactive terminal: pass `--answers '{\"Q1\": \"...\"}'` or `--use-defaults`."
        )
        raise typer.Exit(code=1)

    req = CouncilRequest(
        prompt=prior.request.prompt,
        resume_run_id=prior.run_id,
        clarification_answers=resolved_answers,
        cwd=prior.request.cwd,
    )
    interactive_clarify = _prompt_user_for_clarifications if (sys.stdin.isatty() and not raw) else None
    orchestrator = CouncilOrchestrator(
        cfg,
        on_event=_make_progress_callback(raw=raw),
        on_clarify=interactive_clarify,
    )
    result = asyncio.run(orchestrator.run(req))
    _render_result(result, raw=raw, show_proposals=show_proposals)
    if result.status == RunStatus.COMPLETED and not result.synthesis.ok:
        raise typer.Exit(code=1)


@app.command("gate")
def gate_cmd(
    target_files: Annotated[Optional[list[str]], typer.Argument(help="Plan/RFC files or globs to audit (e.g. implementation_plan.md).")] = None,
    focus: Annotated[
        str,
        typer.Option("--focus", "-f", help="Specific review instructions for the Decision Gate."),
    ] = "Audit this plan/artifact for architectural flaws, missing edge cases, security risks, and accidental complexity.",
    git_diff: Annotated[bool, typer.Option("--git-diff", help="Include `git diff` in the gate audit.")] = False,
    staged: Annotated[bool, typer.Option("--staged", help="Audit `git diff --staged` only.")] = False,
    members: Annotated[Optional[int], typer.Option("--members", "-n", min=1, max=16)] = None,
    models: Annotated[Optional[str], typer.Option("--models", help="Comma-separated seat specs.")] = None,
    effort: Annotated[EffortLevel, typer.Option("--effort", "-e")] = EffortLevel.HIGH,
    clarify: Annotated[
        bool,
        typer.Option("--clarify/--no-clarify", help="Allow the Council to ask clarifying questions when material ambiguities exist."),
    ] = True,
    max_clarify_rounds: Annotated[int, typer.Option("--max-clarify-rounds", min=0, max=3)] = 2,
    strict: Annotated[bool, typer.Option("--strict", help="Exit with code 2 if gate verdict is BLOCK.")] = False,
    raw: Annotated[bool, typer.Option("--raw", help="Emit plain Markdown.")] = False,
) -> None:
    """Run a pre-implementation Decision Gate (`APPROVE` | `APPROVE_WITH_CHANGES` | `BLOCK`) on plans or diffs."""
    if not target_files and not git_diff and not staged:
        err_console.print("[red]Error:[/red] Provide one or more target files/globs or pass `--git-diff` / `--staged`.")
        raise typer.Exit(code=1)

    cfg = load_config()
    if models:
        seats = [parse_seat_spec(s, default_effort=effort) for s in models.split(",") if s.strip()]
        chair_spec: SeatSpec | str = "auto"
    else:
        _, seats, chair_spec = cfg.resolve_preset_seats("plan-gate", effort_override=effort)

    req = CouncilRequest(
        prompt=focus,
        mode=DeliberationMode.GATE,
        num_members=members,
        seats=seats,
        chair=chair_spec,  # type: ignore[arg-type]
        effort=effort,
        context_files=target_files or [],
        include_git_diff=git_diff or staged,
        staged_diff_only=staged,
        allow_questions=clarify,
        max_clarification_rounds=max_clarify_rounds,
    )

    interactive_clarify = _prompt_user_for_clarifications if (sys.stdin.isatty() and not raw) else None
    orchestrator = CouncilOrchestrator(
        cfg,
        on_event=_make_progress_callback(raw=raw),
        on_clarify=interactive_clarify,
    )
    result = asyncio.run(orchestrator.run(req))
    _render_result(result, raw=raw)

    if strict and result.gate_summary and result.gate_summary.overall_verdict == GateVerdict.BLOCK:
        raise typer.Exit(code=2)


@app.command("doctor")
def doctor_cmd() -> None:
    """Check health of subscription CLIs (Claude, Codex, Antigravity), local Ollama, and free API keys."""
    cfg = load_config()
    registry = ProviderRegistry(cfg)
    statuses = asyncio.run(registry.check_all_health())

    table = Table(title="LLM-Council Provider Healthcheck", header_style="bold cyan")
    table.add_column("Provider", style="bold")
    table.add_column("Status", justify="center")
    table.add_column("Details", overflow="fold")
    table.add_column("Sample / Discovered Models", overflow="fold")

    for st in statuses:
        badge = "[green]READY[/green]" if st.available else "[yellow]NOT READY[/yellow]"
        models_str = ", ".join(st.sample_models[:5]) if st.sample_models else "-"
        table.add_row(st.provider, badge, st.detail, models_str)

    console.print(table)
    console.print(f"[dim]Active config file:[/dim] {user_config_path()}  |  [dim]Default preset:[/dim] `{cfg.default_preset}`")


@app.command("models")
def models_cmd(
    provider: Annotated[
        Optional[str],
        typer.Argument(help="Optional provider filter ('claude', 'codex', 'antigravity', 'ollama', 'openrouter', 'groq', 'cerebras')."),
    ] = None,
) -> None:
    """List live discovered model slugs and shorthands across providers."""
    cfg = load_config()
    registry = ProviderRegistry(cfg)
    targets = (
        [provider.strip().lower()]
        if provider
        else ["claude", "codex", "antigravity", "ollama", "openrouter", "groq", "cerebras"]
    )

    async def _fetch() -> list[tuple[str, list[str]]]:
        return [(p, await registry.get(p).list_models()) for p in targets]

    results = asyncio.run(_fetch())
    for prov_name, items in results:
        body = "\n".join(f"• {escape(m)}" for m in items) if items else "[dim]No models discovered or configured.[/dim]"
        console.print(Panel(body, title=f"[bold cyan]{prov_name}[/bold cyan]", border_style="cyan"))


def _render_presets_table() -> None:
    cfg = load_config()
    sources = get_preset_sources()
    table = Table(title="LLM-Council Presets", header_style="bold magenta")
    table.add_column("Preset", style="bold", no_wrap=True)
    table.add_column("Source", no_wrap=True)
    table.add_column("Mode", no_wrap=True)
    table.add_column("Effort", no_wrap=True)
    table.add_column("Seats", overflow="fold")
    table.add_column("Chair", overflow="fold")
    table.add_column("Description", overflow="fold")

    for name, p in cfg.presets.items():
        label = f"{name} *" if name == cfg.default_preset else name
        src = sources.get(name, "user")
        table.add_row(label, src, p.mode.value, p.effort.value, ", ".join(p.seats), p.chair, p.description)

    console.print(table)


@app.command("presets")
def presets_cmd() -> None:
    """List all built-in and custom Council presets (alias for `council preset list`)."""
    _render_presets_table()


@preset_app.command("list")
def preset_list_cmd() -> None:
    """List all built-in, user, and project-local Council presets."""
    _render_presets_table()


@preset_app.command("show")
def preset_show_cmd(
    name: Annotated[str, typer.Argument(help="Preset name to inspect.")],
) -> None:
    """Show full configuration details for a single preset."""
    cfg = load_config()
    clean = name.strip()
    if clean not in cfg.presets:
        err_console.print(f"[red]Error:[/red] Unknown preset '{clean}'.")
        raise typer.Exit(code=1)
    p = cfg.presets[clean]
    src = get_preset_sources().get(clean, "user")
    is_def = " (ACTIVE DEFAULT)" if clean == cfg.default_preset else ""
    details = (
        f"[bold]Name:[/bold] `{clean}`{is_def}\n"
        f"[bold]Source:[/bold] `{src}`\n"
        f"[bold]Description:[/bold] {escape(p.description)}\n"
        f"[bold]Mode:[/bold] `{p.mode.value}`  |  [bold]Effort:[/bold] `{p.effort.value}`  |  [bold]Repo Access:[/bold] `{p.repo_access.value}`\n"
        f"[bold]Chair:[/bold] `{escape(p.chair)}`\n"
        "[bold]Seats:[/bold]\n" + "\n".join(f"  {i + 1}. `{escape(s)}`" for i, s in enumerate(p.seats))
    )
    console.print(Panel(details, title=f"Preset: {clean}", border_style="magenta"))


def _interactive_preset_prompt(name: str, existing: PresetConfig | None) -> PresetConfig:
    default_seats = ",".join(existing.seats) if existing else "claude:opus@high#systems,codex:sol@high#security,antigravity:neon@high#simplicity"
    seats_raw = Prompt.ask("Seats (`provider[:model][@effort][#lens]`, comma-separated)", default=default_seats)
    seat_list = [s.strip() for s in seats_raw.split(",") if s.strip()]

    mode_str = Prompt.ask(
        "Deliberation mode",
        choices=[m.value for m in DeliberationMode],
        default=existing.mode.value if existing else DeliberationMode.PEER_REVIEW.value,
    )
    effort_str = Prompt.ask(
        "Default effort",
        choices=[e.value for e in EffortLevel],
        default=existing.effort.value if existing else EffortLevel.HIGH.value,
    )
    chair_str = Prompt.ask(
        "Chair (`auto` or seat spec like `claude:opus@max`)",
        default=existing.chair if existing else "auto",
    )
    access_str = Prompt.ask(
        "Repo access",
        choices=[r.value for r in RepoAccessMode],
        default=existing.repo_access.value if existing else RepoAccessMode.NONE.value,
    )
    desc_str = Prompt.ask(
        "Description",
        default=existing.description if existing else f"Custom council preset '{name}'",
    )
    return PresetConfig(
        description=desc_str,
        mode=DeliberationMode(mode_str),
        effort=EffortLevel(effort_str),
        seats=seat_list,
        chair=chair_str,
        repo_access=RepoAccessMode(access_str),
    )


@preset_app.command("save")
def preset_save_cmd(
    name: Annotated[str, typer.Argument(help="Preset name to create or update (e.g. 'my-rfc' or 'flagship').")],
    models: Annotated[
        Optional[str],
        typer.Option("--models", "--seats", "-s", help="Comma-separated seat specs `provider[:model][@effort][#lens]`."),
    ] = None,
    mode: Annotated[Optional[DeliberationMode], typer.Option("--mode", "-m", help="Deliberation mode.")] = None,
    effort: Annotated[Optional[EffortLevel], typer.Option("--effort", "-e", help="Default effort level.")] = None,
    chair: Annotated[Optional[str], typer.Option("--chair", help="Chair spec or 'auto'.")] = None,
    repo_access: Annotated[Optional[RepoAccessMode], typer.Option("--repo-access", help="Workspace access ('none' or 'read-only').")] = None,
    description: Annotated[Optional[str], typer.Option("--description", "-d", help="Preset description.")] = None,
    set_default: Annotated[bool, typer.Option("--set-default", help="Set this preset as the active default.")] = False,
    local: Annotated[bool, typer.Option("--local", help="Save into `./council.toml` in the current repo instead of `~/.llm-council/config.toml`.")] = False,
) -> None:
    """Create a new preset or partially update an existing preset via CLI flags."""
    cfg = load_config()
    clean_name = name.strip()
    existing = cfg.presets.get(clean_name)

    no_flags_passed = all(x is None for x in (models, mode, effort, chair, repo_access, description))
    if existing is None and models is None:
        if sys.stdin.isatty():
            preset_obj = _interactive_preset_prompt(clean_name, existing=None)
        else:
            err_console.print(f"[red]Error:[/red] Preset '{clean_name}' does not exist yet; pass `--models` to create it.")
            raise typer.Exit(code=1)
    elif no_flags_passed and sys.stdin.isatty():
        preset_obj = _interactive_preset_prompt(clean_name, existing=existing)
    else:
        seat_list = [s.strip() for s in models.split(",") if s.strip()] if models is not None else list(existing.seats)  # type: ignore[union-attr]
        preset_obj = PresetConfig(
            description=description if description is not None else (existing.description if existing else f"Custom preset '{clean_name}'"),
            mode=mode if mode is not None else (existing.mode if existing else DeliberationMode.PEER_REVIEW),
            effort=effort if effort is not None else (existing.effort if existing else EffortLevel.HIGH),
            seats=seat_list,
            chair=chair.strip() if chair is not None else (existing.chair if existing else "auto"),
            repo_access=repo_access if repo_access is not None else (existing.repo_access if existing else RepoAccessMode.NONE),
        )

    try:
        saved_path = upsert_preset(clean_name, preset_obj, set_default=set_default, local=local)
    except ValueError as exc:
        err_console.print(f"[red]Validation Error:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    verb = "Updated" if existing else "Created"
    def_note = " and set as default" if set_default else ""
    console.print(f"[green]{verb} preset `{clean_name}`{def_note}[/green] -> {saved_path}")


@preset_app.command("edit")
def preset_edit_cmd(
    name: Annotated[str, typer.Argument(help="Preset name to edit interactively (or create if new).")],
    set_default: Annotated[bool, typer.Option("--set-default", help="Set as active default after editing.")] = False,
    local: Annotated[bool, typer.Option("--local", help="Save to project-local `./council.toml`.")] = False,
) -> None:
    """Interactively edit an existing preset (pre-filled with current settings) or create a new one."""
    cfg = load_config()
    clean_name = name.strip()
    existing = cfg.presets.get(clean_name)
    try:
        preset_obj = _interactive_preset_prompt(clean_name, existing=existing)
        saved_path = upsert_preset(clean_name, preset_obj, set_default=set_default, local=local)
    except ValueError as exc:
        err_console.print(f"[red]Validation Error:[/red] {exc}")
        raise typer.Exit(code=1) from exc
    console.print(f"[green]Saved preset `{clean_name}`[/green] -> {saved_path}")


@preset_app.command("use")
def preset_use_cmd(
    name: Annotated[str, typer.Argument(help="Preset name to make the active default.")],
    local: Annotated[bool, typer.Option("--local", help="Write default into `./council.toml` instead of user config.")] = False,
) -> None:
    """Set the active default Council preset."""
    try:
        saved_path = set_default_preset(name, local=local)
    except ValueError as exc:
        err_console.print(f"[red]Error:[/red] {exc}")
        raise typer.Exit(code=1) from exc
    console.print(f"[green]Default preset set to `{name.strip()}`[/green] in {saved_path}")


@preset_app.command("delete")
def preset_delete_cmd(
    name: Annotated[str, typer.Argument(help="Custom preset to delete (or built-in preset override to reset).")],
    local: Annotated[bool, typer.Option("--local", help="Delete from `./council.toml` instead of user config.")] = False,
) -> None:
    """Delete a custom preset, or reset an edited built-in preset back to factory defaults."""
    try:
        saved_path, action = delete_preset(name, local=local)
    except ValueError as exc:
        err_console.print(f"[red]Error:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    if action == "reset_to_builtin":
        console.print(f"[green]Reset `{name.strip()}` back to built-in defaults[/green] ({saved_path})")
    else:
        console.print(f"[green]Deleted preset `{name.strip()}`[/green] from {saved_path}")


@app.command("runs")
def runs_cmd(limit: Annotated[int, typer.Option("--limit", "-n")] = 15) -> None:
    """List saved Council run transcripts."""
    cfg = load_config()
    files = list_saved_runs(cfg, limit=limit)
    if not files:
        console.print("[yellow]No saved council runs found yet.[/yellow]")
        return

    table = Table(title="Saved Council Runs", header_style="bold cyan")
    table.add_column("Run ID", style="bold", overflow="fold")
    table.add_column("Status")
    table.add_column("Mode")
    table.add_column("Members", justify="right")
    table.add_column("Chair")
    table.add_column("Prompt Preview", overflow="fold")

    for path in files:
        try:
            run = CouncilRunResult.model_validate_json(path.read_text(encoding="utf-8"))
            preview = run.request.prompt.replace("\n", " ")[:70]
            status_badge = (
                "[yellow]needs_clarification[/yellow]"
                if run.status == RunStatus.NEEDS_CLARIFICATION
                else "[green]completed[/green]"
            )
            table.add_row(
                run.run_id,
                status_badge,
                run.request.mode.value,
                str(len(run.resolved_seats)),
                run.resolved_chair.label(),
                preview,
            )
        except Exception:
            continue
    console.print(table)


@app.command("show")
def show_cmd(
    run_id: Annotated[str, typer.Argument(help="Saved `run_id` (or 'latest').")] = "latest",
    proposals: Annotated[bool, typer.Option("--proposals", help="Display all raw Stage 1 & Stage 2 outputs.")] = False,
    raw: Annotated[bool, typer.Option("--raw", help="Emit plain Markdown.")] = False,
) -> None:
    """Display a previously saved Council deliberation."""
    cfg = load_config()
    try:
        run = load_saved_run(run_id, cfg)
    except FileNotFoundError as exc:
        err_console.print(f"[red]Error:[/red] {exc}")
        raise typer.Exit(code=1) from exc
    _render_result(run, raw=raw, show_proposals=proposals)


@app.command("configure")
def configure_cmd() -> None:
    """Interactive setup wizard writing `~/.llm-council/config.toml`."""
    cfg = load_config()
    registry = ProviderRegistry(cfg)
    statuses = asyncio.run(registry.check_all_health())
    ready_names = [s.provider for s in statuses if s.available]
    console.print(f"[cyan]Detected ready providers:[/cyan] {', '.join(ready_names) or 'none yet'}")

    preset_choices = list(cfg.presets.keys())
    cfg.default_preset = Prompt.ask(
        "Default Council preset",
        choices=preset_choices,
        default=cfg.default_preset,
    )

    if Confirm.ask("Configure optional free-tier API keys (OpenRouter / Groq / Cerebras) in user config?", default=False):
        for prov in ("openrouter", "groq", "cerebras"):
            val = Prompt.ask(f"  {prov} API key (leave blank to use env var `{cfg.providers[prov].api_key_env}`)", default="", password=True)
            if val.strip():
                cfg.providers[prov].api_key = val.strip()

    saved_path = save_user_config(cfg)
    console.print(f"[green]Saved configuration to[/green] {saved_path}")


@app.command("install-integrations")
def install_integrations_cmd(
    target: Annotated[
        str,
        typer.Option("--target", "-t", help="Comma-separated apps ('antigravity,claude,codex' or 'all')."),
    ] = "all",
    dry_run: Annotated[bool, typer.Option("--dry-run", help="Preview config & skill paths without writing files.")] = False,
) -> None:
    """Register the `llm-council` MCP server and `/council` skill across Antigravity, Claude Code, and Codex."""
    targets = {"antigravity", "claude", "codex"} if target.strip().lower() == "all" else {
        t.strip().lower() for t in target.split(",") if t.strip()
    }
    actions = install_integrations(targets=targets, dry_run=dry_run)

    title = "Integration Preview (Dry Run)" if dry_run else "Installed Cross-App Integrations"
    table = Table(title=title, header_style="bold green" if not dry_run else "bold yellow")
    table.add_column("App", style="bold")
    table.add_column("Type")
    table.add_column("Path", overflow="fold")
    table.add_column("Action", overflow="fold")

    for act in actions:
        table.add_row(act.target_app, act.kind, escape(act.path), escape(act.description))
    console.print(table)
    if dry_run:
        console.print("[yellow]Dry run complete — re-run without `--dry-run` to apply.[/yellow]")


if __name__ == "__main__":
    app()
