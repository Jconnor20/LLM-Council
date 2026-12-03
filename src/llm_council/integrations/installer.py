"""Cross-app installer registering the LLM-Council MCP server and `/council` skills across Antigravity, Claude Code, and Codex."""

from __future__ import annotations

import json
import os
import shutil
import tomllib
from pathlib import Path
from typing import Any

import tomli_w
from pydantic import BaseModel


COUNCIL_SKILL_MARKDOWN = """---
name: council
description: >-
  Convene the multi-LLM Council (Claude, Codex, Antigravity, Ollama, OpenRouter :free, Groq, Cerebras)
  to solve hard engineering problems, design product/system architectures (RFC/ADR), benchmark trade-offs,
  run adversarial red-team debates, or execute pre-implementation Decision Gates on plans and diffs.
  Activate when the user invokes /council or asks to consult, debate, or review with the LLM Council.
---

# LLM Council (`/council`)

Use the **LLM Council** to harness diverse frontier subscriptions (`claude`, `codex`, `antigravity`) alongside free/local models (`ollama`, `openrouter`, `groq`, `cerebras`) using blind peer review, Borda ranking, and clash-preserving synthesis.

## Preferred Invocation: MCP Tools (`llm-council`)

Whenever the `llm-council` MCP server tools are available in your toolset, call them directly (this avoids inner terminal sandbox restrictions):

1. **`council_deliberate`** — Primary deliberation tool:
   - `prompt`: Clear problem statement, constraints, and goals.
   - `mode`:
     - `"peer-review"` *(default)*: Independent proposals -> Blind peer critique & self-vote-excluded Borda ranking -> Chair synthesis.
     - `"rfc"`: System/product architecture design producing a full ADR/RFC with Mermaid diagrams, failure modes, and trade-offs.
     - `"assess"`: Weighted head-to-head technology/design comparison matrix.
     - `"debate"`: Proposers vs. Devil's Advocate red-team + rebuttals.
     - `"moa"`: Multi-layer Mixture-of-Agents iterative refinement (ideal for free/local open-weight lineups).
     - `"quick"`: 1-round parallel panel + synthesis (saves subscription quota).
   - `num_members`: Number of seats (e.g. `3`, `4`, `5`).
   - `models`: Optional comma-separated seat specs `provider[:model][@effort][#lens]`, e.g.:
     - `"claude:opus@high#systems,codex@high#security,antigravity@high#simplicity"`
     - `"openrouter:deepseek/deepseek-r1:free@high,groq:llama-3.3-70b-versatile@medium,ollama@medium"`
   - `effort`: `"low"`, `"medium"`, `"high"`, or `"max"`.
   - `chair`: `"auto"` (promotes #1 peer-ranked seat) or explicit seat like `"claude:opus@max"`.
   - `preset`: `"flagship"`, `"architecture-rfc"`, `"plan-gate"`, `"red-team"`, `"hybrid-saver"`, or `"free-moa"`.
   - `context_files`: Relevant repo file paths or globs (e.g. `["README.md", "src/core/*.py"]`).
   - `repo_access`: `"none"` (default) or `"read-only"`.
   - `allow_questions`: `true` (default) — lets the Council pause before Stage 1 or before final Chair synthesis to ask clarifying questions when material ambiguities exist (auto-skips when clear); pass `false` to bypass.
   - `cwd`: Current workspace root path.

2. **`council_answer`** — Submit answers to a paused `needs_clarification` run and resume from its checkpoint (without re-running completed stages):
   - If `council_deliberate` or `council_gate` returns `needs_clarification`, answer any repo-factual questions from context, ask the user for product/scope decisions, then call `council_answer(run_id="<id>", answers={"Q1": "...", ...})` (or `use_defaults=True`).

3. **`council_gate`** — Pre-implementation Quality Gate (`APPROVE` | `APPROVE_WITH_CHANGES` | `BLOCK`):
   - Pass `context_files=["implementation_plan.md"]` or `include_git_diff=True` before executing major changes.

4. **`council_followup`** & **`council_read_run`** — Continue questioning a completed run (`run_id="latest"`) or inspect individual raw proposals.

5. **`council_status`** & **`council_list_models`** — Check which subscription CLIs, live model slugs, local Ollama models, and presets are active.

6. **`council_save_preset`** & **`council_delete_preset`** — Create, partially edit, set as default, or remove custom/project presets.

## CLI Fallback

If MCP tools are not loaded in the current session, invoke the CLI directly (outside the sandbox if spawning sibling subscription CLIs):

```bash
council ask "<problem>" --mode rfc --members 4 --effort high
council ask "<problem>" --no-clarify
council answer latest
council gate implementation_plan.md
council doctor
```

## Presenting Results to the User

Always preserve the Council's **Peer-Review Leaderboard**, **Genuine Technical Clashes** (do not flatten minority dissent!), **Blind Spots Caught**, and **Final Actionable Verdict**.
"""


class IntegrationAction(BaseModel):
    target_app: str
    kind: str
    path: str
    description: str
    applied: bool = False


def resolve_mcp_command(repo_root: Path | None = None) -> tuple[str, list[str]]:
    """Determine the most reliable command + args to launch `council-mcp` on this machine."""
    exe = shutil.which("council-mcp")
    if exe:
        return exe, []

    local_bin = Path.home() / ".local" / "bin" / ("council-mcp.exe" if os.name == "nt" else "council-mcp")
    if local_bin.is_file():
        return str(local_bin), []

    root = (repo_root or Path(__file__).resolve().parents[3]).resolve()
    uv_bin = shutil.which("uv") or str(Path.home() / ".local" / "bin" / ("uv.exe" if os.name == "nt" else "uv"))
    return uv_bin, ["run", "--directory", str(root), "council-mcp"]


def _backup_if_exists(path: Path) -> None:
    if path.is_file():
        bak = path.with_suffix(path.suffix + ".bak")
        shutil.copy2(path, bak)


def _upsert_json_mcp_server(path: Path, server_name: str, command: str, args: list[str], dry_run: bool) -> None:
    if dry_run:
        return
    data: dict[str, Any] = {}
    if path.is_file():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            _backup_if_exists(path)
            data = {}
    else:
        path.parent.mkdir(parents=True, exist_ok=True)

    if path.is_file():
        _backup_if_exists(path)

    mcp_servers = data.setdefault("mcpServers", {})
    mcp_servers[server_name] = {
        "command": command,
        "args": args,
    }
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def _upsert_codex_toml_mcp_server(path: Path, server_name: str, command: str, args: list[str], dry_run: bool) -> None:
    if dry_run:
        return
    data: dict[str, Any] = {}
    if path.is_file():
        try:
            with path.open("rb") as f:
                data = tomllib.load(f)
        except Exception:
            _backup_if_exists(path)
            data = {}
    else:
        path.parent.mkdir(parents=True, exist_ok=True)

    if path.is_file():
        _backup_if_exists(path)

    mcp_servers = data.setdefault("mcp_servers", {})
    mcp_servers[server_name] = {
        "command": command,
        "args": args,
    }
    with path.open("wb") as f:
        tomli_w.dump(data, f)


def _write_skill_file(path: Path, dry_run: bool) -> None:
    if dry_run:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(COUNCIL_SKILL_MARKDOWN, encoding="utf-8")


def install_integrations(
    targets: set[str] | None = None,
    dry_run: bool = False,
    repo_root: Path | None = None,
    home_dir: Path | None = None,
) -> list[IntegrationAction]:
    """Register `llm-council` MCP server and `/council` skill across Antigravity, Claude Code, and Codex."""
    selected = {t.lower() for t in (targets or {"antigravity", "claude", "codex"})}
    home = home_dir or Path.home()
    cmd, args = resolve_mcp_command(repo_root=repo_root)
    cmd_preview = " ".join([cmd, *args])
    actions: list[IntegrationAction] = []

    if "antigravity" in selected:
        agy_mcp = home / ".gemini" / "config" / "mcp_config.json"
        agy_skill = home / ".gemini" / "config" / "skills" / "council" / "SKILL.md"
        _upsert_json_mcp_server(agy_mcp, "llm-council", cmd, args, dry_run=dry_run)
        _write_skill_file(agy_skill, dry_run=dry_run)
        actions.extend(
            [
                IntegrationAction(
                    target_app="antigravity",
                    kind="mcp",
                    path=str(agy_mcp),
                    description=f"Register `mcpServers.llm-council` -> `{cmd_preview}`",
                    applied=not dry_run,
                ),
                IntegrationAction(
                    target_app="antigravity",
                    kind="skill",
                    path=str(agy_skill),
                    description="Install global Antigravity `council` skill",
                    applied=not dry_run,
                ),
            ]
        )

    if "claude" in selected:
        claude_mcp = home / ".claude.json"
        claude_skill = home / ".claude" / "skills" / "council" / "SKILL.md"
        _upsert_json_mcp_server(claude_mcp, "llm-council", cmd, args, dry_run=dry_run)
        _write_skill_file(claude_skill, dry_run=dry_run)
        actions.extend(
            [
                IntegrationAction(
                    target_app="claude",
                    kind="mcp",
                    path=str(claude_mcp),
                    description=f"Register `mcpServers.llm-council` -> `{cmd_preview}`",
                    applied=not dry_run,
                ),
                IntegrationAction(
                    target_app="claude",
                    kind="skill",
                    path=str(claude_skill),
                    description="Install Claude Code `/council` skill",
                    applied=not dry_run,
                ),
            ]
        )

    if "codex" in selected:
        codex_mcp = home / ".codex" / "config.toml"
        codex_skill = home / ".codex" / "skills" / "council" / "SKILL.md"
        _upsert_codex_toml_mcp_server(codex_mcp, "llm_council", cmd, args, dry_run=dry_run)
        _write_skill_file(codex_skill, dry_run=dry_run)
        actions.extend(
            [
                IntegrationAction(
                    target_app="codex",
                    kind="mcp",
                    path=str(codex_mcp),
                    description=f"Register `[mcp_servers.llm_council]` -> `{cmd_preview}`",
                    applied=not dry_run,
                ),
                IntegrationAction(
                    target_app="codex",
                    kind="skill",
                    path=str(codex_skill),
                    description="Install Codex `council` skill",
                    applied=not dry_run,
                ),
            ]
        )

    return actions
