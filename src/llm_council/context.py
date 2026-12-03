"""Workspace context and git-diff bundler with deterministic size budgets."""

from __future__ import annotations

from dataclasses import dataclass, field
import glob
import subprocess
from pathlib import Path
from typing import Sequence

DEFAULT_MAX_CONTEXT_CHARS = 320_000


IGNORED_DIRS = {
    ".git",
    ".venv",
    "venv",
    "node_modules",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".council",
    "dist",
    "build",
    "target",
}


def _is_ignored(path: Path) -> bool:
    return any(part in IGNORED_DIRS for part in path.parts)


def resolve_context_files(patterns: Sequence[str], cwd: str | Path | None = None) -> list[Path]:
    """Expand file paths, directories, and glob patterns into sorted unique files."""
    base = Path(cwd) if cwd else Path.cwd()
    seen: set[Path] = set()
    ordered: list[Path] = []

    for pat in patterns:
        raw = pat.strip()
        if not raw:
            continue
        candidate = Path(raw)
        if candidate.is_file():
            resolved = candidate.resolve()
            if resolved not in seen:
                seen.add(resolved)
                ordered.append(resolved)
            continue

        rel_candidate = base / raw
        if rel_candidate.is_file():
            resolved = rel_candidate.resolve()
            if resolved not in seen:
                seen.add(resolved)
                ordered.append(resolved)
            continue

        if rel_candidate.is_dir():
            for child in sorted(rel_candidate.rglob("*")):
                if child.is_file() and not _is_ignored(child.relative_to(base)):
                    resolved = child.resolve()
                    if resolved not in seen:
                        seen.add(resolved)
                        ordered.append(resolved)
            continue

        glob_expr = str(base / raw) if not candidate.is_absolute() else raw
        for match_str in sorted(glob.glob(glob_expr, recursive=True)):
            m_path = Path(match_str)
            if m_path.is_file():
                try:
                    rel = m_path.resolve().relative_to(base.resolve())
                    if _is_ignored(rel):
                        continue
                except ValueError:
                    pass
                resolved = m_path.resolve()
                if resolved not in seen:
                    seen.add(resolved)
                    ordered.append(resolved)

    return ordered


def capture_git_diff(cwd: str | Path | None = None, staged_only: bool = False, max_chars: int = 80_000) -> str:
    """Capture `git diff` (or `git diff --staged`) safely from `cwd`."""
    work_dir = str(cwd) if cwd else str(Path.cwd())
    cmd = ["git", "diff", "--staged"] if staged_only else ["git", "diff", "HEAD"]
    try:
        proc = subprocess.run(
            cmd,
            cwd=work_dir,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=15,
            check=False,
        )
        diff_text = proc.stdout.strip()
        if not diff_text and not staged_only:
            proc2 = subprocess.run(
                ["git", "diff"],
                cwd=work_dir,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=15,
                check=False,
            )
            diff_text = proc2.stdout.strip()
        if len(diff_text) > max_chars:
            return diff_text[:max_chars] + f"\n\n... [git diff truncated at {max_chars} chars]"
        return diff_text
    except Exception as exc:
        return f"[Unable to capture git diff: {exc}]"


@dataclass
class ContextBundleResult:
    """Bundled workspace context plus explicit truncation telemetry (never silent)."""

    content: str = ""
    warnings: list[str] = field(default_factory=list)
    total_chars: int = 0
    truncated: bool = False


def _compute_fair_budgets(lengths: Sequence[int], total_budget: int) -> list[int]:
    """Water-filling fair allocation across items so one huge file never starves sibling files."""
    n = len(lengths)
    if n == 0:
        return []
    if sum(lengths) <= total_budget:
        return list(lengths)

    budgets = [0] * n
    remaining_budget = max(0, total_budget)
    indexed = sorted(enumerate(lengths), key=lambda pair: pair[1])
    remaining_items = n

    for idx, length in indexed:
        fair_share = remaining_budget // remaining_items if remaining_items > 0 else 0
        if length <= fair_share:
            budgets[idx] = length
            remaining_budget -= length
        else:
            budgets[idx] = fair_share
            remaining_budget -= fair_share
        remaining_items -= 1

    # Distribute any rounding remainder to items that were capped
    if remaining_budget > 0:
        for idx, length in indexed:
            if remaining_budget <= 0:
                break
            deficit = length - budgets[idx]
            if deficit > 0:
                add = min(deficit, remaining_budget)
                budgets[idx] += add
                remaining_budget -= add

    return budgets


def _trim_with_head_and_tail(text: str, budget: int, label: str) -> str:
    """Trim oversized text fairly, preserving both opening (75%) and closing (25%) sections when budget allows."""
    if len(text) <= budget:
        return text
    if budget <= 0:
        return f"... [{label} omitted due to context budget]"

    omitted = len(text) - budget
    marker = f"\n\n... [{label}: {omitted:,} chars omitted from middle due to context budget] ...\n\n"
    if budget >= 2000 and budget > len(marker) + 400:
        usable = budget - len(marker)
        head_len = int(usable * 0.75)
        tail_len = usable - head_len
        return text[:head_len] + marker + text[-tail_len:]

    tail_marker = f"\n... [{label} truncated at {budget:,} of {len(text):,} chars due to context budget]"
    keep = max(0, budget - len(tail_marker))
    return text[:keep] + tail_marker


def build_context_bundle_with_meta(
    context_files: Sequence[str] = (),
    cwd: str | Path | None = None,
    include_git_diff: bool = False,
    staged_diff_only: bool = False,
    max_total_chars: int = DEFAULT_MAX_CONTEXT_CHARS,
) -> ContextBundleResult:
    """Pack requested files and git diffs into a deterministic XML-delimited context block with fair multi-file budgeting."""
    base = (Path(cwd) if cwd else Path.cwd()).resolve()
    raw_items: list[tuple[str, str, str]] = []  # (kind, display_label, text)

    files = resolve_context_files(context_files, cwd=base)
    for fpath in files:
        try:
            raw_bytes = fpath.read_bytes()
            if b"\x00" in raw_bytes[:2048]:
                continue  # skip binary files
            text = raw_bytes.decode("utf-8", errors="replace")
        except Exception as exc:
            text = f"[Error reading file: {exc}]"

        try:
            display_path = fpath.relative_to(base).as_posix()
        except ValueError:
            display_path = fpath.as_posix()
        raw_items.append(("file", display_path, text))

    if include_git_diff:
        diff_cap = max(80_000, max_total_chars)
        diff_str = capture_git_diff(cwd=base, staged_only=staged_diff_only, max_chars=diff_cap)
        if diff_str:
            raw_items.append(("git_diff", "git diff", diff_str))

    if not raw_items:
        return ContextBundleResult(content="", warnings=[], total_chars=0, truncated=False)

    # Reserve wrapper tag overhead per item so fair allocation governs the actual payload bytes
    wrapper_overhead = sum(len(label) + 48 for _, label, _ in raw_items)
    content_budget = max(1_000, max_total_chars - wrapper_overhead)
    lengths = [len(text) for _, _, text in raw_items]
    budgets = _compute_fair_budgets(lengths, content_budget)

    sections: list[str] = []
    warnings: list[str] = []
    for (kind, label, text), budget in zip(raw_items, budgets):
        final_text = text
        if len(text) > budget:
            final_text = _trim_with_head_and_tail(text, budget, label=label)
            warnings.append(
                f"Context {kind} '{label}' truncated from {len(text):,} to {budget:,} chars "
                f"(shared context budget: {max_total_chars:,} chars)."
            )

        if kind == "git_diff":
            sections.append(f"<git_diff>\n{final_text}\n</git_diff>")
        else:
            sections.append(f'<context_file path="{label}">\n{final_text}\n</context_file>')

    content = "\n\n".join(sections)
    return ContextBundleResult(
        content=content,
        warnings=warnings,
        total_chars=len(content),
        truncated=bool(warnings),
    )


def build_context_bundle(
    context_files: Sequence[str] = (),
    cwd: str | Path | None = None,
    include_git_diff: bool = False,
    staged_diff_only: bool = False,
    max_total_chars: int = DEFAULT_MAX_CONTEXT_CHARS,
) -> str:
    """Pack requested files and git diffs into a deterministic XML-delimited context block."""
    return build_context_bundle_with_meta(
        context_files=context_files,
        cwd=cwd,
        include_git_diff=include_git_diff,
        staged_diff_only=staged_diff_only,
        max_total_chars=max_total_chars,
    ).content
