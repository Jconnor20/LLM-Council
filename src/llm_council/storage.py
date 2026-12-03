"""Persistence and Markdown report rendering for LLM-Council deliberations."""

from __future__ import annotations

import re
import secrets
from datetime import datetime
from pathlib import Path

from llm_council.config import CouncilConfig
from llm_council.models import CouncilRunResult, RunStatus


def slugify(text: str, max_len: int = 36) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "-", text.strip().lower()).strip("-")
    return (cleaned[:max_len].rstrip("-") or "council-run")


def generate_run_id(prompt: str) -> str:
    ts = datetime.now().strftime("%Y%m%d-%H%M%S")
    short = secrets.token_hex(2)
    return f"{ts}-{slugify(prompt)}-{short}"


def resolve_runs_dir(config: CouncilConfig, cwd: str | Path | None = None) -> Path:
    if config.runs_dir:
        return Path(config.runs_dir).expanduser().resolve()
    base = Path(cwd) if cwd else Path.cwd()
    if (base / ".git").exists() or (base / "council.toml").exists():
        return (base / ".council" / "runs").resolve()
    return (Path.home() / ".llm-council" / "runs").resolve()


def format_run_markdown(result: CouncilRunResult) -> str:
    lines: list[str] = [
        f"# LLM Council Report — `{result.run_id}`",
        "",
        f"- **Created:** `{result.created_at}`",
        f"- **Mode:** `{result.request.mode.value}`",
        f"- **Members ({len(result.resolved_seats)}):** "
        + ", ".join(f"`{s.label()}`" for s in result.resolved_seats),
        f"- **Chair:** `{result.resolved_chair.label()}` "
        + ("*(auto-selected #1 peer rank)*" if result.request.chair == "auto" else ""),
        f"- **Repo Access:** `{result.request.repo_access.value}`",
    ]
    if result.status != RunStatus.COMPLETED:
        lines.append(f"- **Status:** `{result.status.value}`" + (f" (`{result.clarification_phase.value}`)" if result.clarification_phase else ""))
    if result.consensus_score is not None:
        lines.append(f"- **Peer Consensus Score:** `{result.consensus_score:.2f}`")
    if result.early_stopped:
        lines.append("- **Early Stopped:** `True` *(high consensus reached without needing extra rounds)*")
    if result.degraded_seats:
        lines.append("- **Degraded / Skipped Seats:** " + ", ".join(f"`{d}`" for d in result.degraded_seats))
    if result.context_warnings:
        lines.append("- **Context Warnings:** " + "; ".join(result.context_warnings))

    lines.extend(["", "## Prompt", "", result.request.prompt.strip(), ""])

    if result.clarifications:
        lines.extend(["## Confirmed Clarifications (Q&A)", ""])
        for item in result.clarifications:
            lines.append(f"- **{item.question_id}:** {item.question}")
            lines.append(f"  - **Answer:** {item.answer}")
        lines.append("")

    if result.status == RunStatus.NEEDS_CLARIFICATION and result.pending_questions:
        phase_label = result.clarification_phase.value if result.clarification_phase else "clarification"
        lines.extend([f"## Pending Clarifying Questions (`{phase_label}`)", ""])
        for q in result.pending_questions:
            raised = f" *(raised by {', '.join(f'`{s}`' for s in q.raised_by)})*" if q.raised_by else ""
            lines.append(f"### {q.id}. {q.question}{raised}")
            if q.why_it_matters:
                lines.append(f"- **Why it matters:** {q.why_it_matters}")
            if q.suggested_options:
                lines.append("- **Options:** " + " | ".join(q.suggested_options))
            if q.default_assumption:
                lines.append(f"- **Default assumption if unanswered:** {q.default_assumption}")
            lines.append("")

    if result.gate_summary is not None:
        gs = result.gate_summary
        lines.extend(
            [
                "## Decision Gate Tally",
                "",
                f"- **Overall Gate Verdict:** **`{gs.overall_verdict.value}`**",
                f"- **Votes:** `{gs.approve_count}` APPROVE | `{gs.approve_with_changes_count}` APPROVE_WITH_CHANGES | `{gs.block_count}` BLOCK",
            ]
        )
        if gs.blocking_seats:
            lines.append("- **Blocking Seats:** " + ", ".join(f"`{b}`" for b in gs.blocking_seats))
        lines.append("")

    if result.leaderboard:
        lines.extend(
            [
                "## Stage 2 Peer-Review Leaderboard *(Self-Votes Excluded)*",
                "",
                "| Rank | Proposal | Seat | Peer Borda | Peer Avg Rank | #1 Votes |",
                "| :---: | :--- | :--- | :---: | :---: | :---: |",
            ]
        )
        for idx, row in enumerate(result.leaderboard, 1):
            lines.append(
                f"| {idx} | {row.anonymous_label} | `{row.seat_label}` | "
                f"{row.peer_only_borda_points} | {row.peer_only_average_rank:.2f} | {row.first_place_votes} |"
            )
        lines.append("")

    if result.status == RunStatus.NEEDS_CLARIFICATION:
        lines.extend(
            [
                "## Next Step",
                "",
                f"Run is paused awaiting clarification answers. Resume with `council answer {result.run_id}` "
                f"or MCP tool `council_answer(run_id=\"{result.run_id}\", answers=...)`.",
                "",
            ]
        )
    else:
        lines.extend(
            [
                "## Chairman Synthesis",
                "",
                result.synthesis.content.strip() or f"*[Synthesis failed: {result.synthesis.error}]*",
                "",
            ]
        )

    if result.stage_outputs:
        lines.extend(
            [
                "---",
                "",
                "## Appendix: Individual Council Outputs",
                "",
            ]
        )

    for out in result.stage_outputs:
        header = f"{out.stage} — {out.seat.label()}"
        if out.anonymous_label:
            header += f" ({out.anonymous_label})"
        header += f" [{out.response.latency_sec:.1f}s]"
        lines.append(f"<details>\n<summary><strong>{header}</strong></summary>\n")
        if out.response.ok:
            lines.append(out.response.content.strip())
        else:
            lines.append(f"> **Error:** {out.response.error}")
        lines.append("\n</details>\n")

    return "\n".join(lines)


def save_run_result(
    result: CouncilRunResult,
    config: CouncilConfig,
    cwd: str | Path | None = None,
) -> CouncilRunResult:
    runs_dir = resolve_runs_dir(config, cwd=cwd)
    runs_dir.mkdir(parents=True, exist_ok=True)

    md_path = runs_dir / f"{result.run_id}.md"
    json_path = runs_dir / f"{result.run_id}.json"

    updated = result.model_copy(
        update={
            "saved_markdown_path": str(md_path),
            "saved_json_path": str(json_path),
        }
    )
    md_path.write_text(format_run_markdown(updated), encoding="utf-8")
    json_path.write_text(updated.model_dump_json(indent=2), encoding="utf-8")
    return updated


def list_saved_runs(config: CouncilConfig, cwd: str | Path | None = None, limit: int = 20) -> list[Path]:
    dirs = [resolve_runs_dir(config, cwd=cwd), (Path.home() / ".llm-council" / "runs").resolve()]
    seen: set[Path] = set()
    json_files: list[Path] = []
    for d in dirs:
        if d.is_dir():
            for p in d.glob("*.json"):
                rp = p.resolve()
                if rp not in seen:
                    seen.add(rp)
                    json_files.append(rp)
    json_files.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return json_files[:limit]


def load_saved_run(
    run_id_or_prefix: str,
    config: CouncilConfig,
    cwd: str | Path | None = None,
) -> CouncilRunResult:
    candidates = list_saved_runs(config, cwd=cwd, limit=200)
    if not candidates:
        raise FileNotFoundError("No saved council runs found.")

    query = run_id_or_prefix.strip()
    if query.lower() == "latest":
        return CouncilRunResult.model_validate_json(candidates[0].read_text(encoding="utf-8"))

    # Exact stem match first, then prefix/substring match
    for path in candidates:
        if path.stem == query:
            return CouncilRunResult.model_validate_json(path.read_text(encoding="utf-8"))
    for path in candidates:
        if path.stem.startswith(query) or query in path.stem:
            return CouncilRunResult.model_validate_json(path.read_text(encoding="utf-8"))

    raise FileNotFoundError(f"Could not find saved council run matching '{run_id_or_prefix}'.")
