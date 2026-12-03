"""Claude Code CLI (`claude`) subscription provider adapter."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Sequence

from llm_council.config import ProviderSettings
from llm_council.models import EffortLevel, Message, ProviderResponse, RepoAccessMode
from llm_council.providers.base import (
    ProviderAdapter,
    ProviderHealth,
    format_messages_for_cli,
    locate_binary,
    run_cli_headless,
)


CLAUDE_EFFORT_MAP: dict[EffortLevel, str] = {
    EffortLevel.LOW: "low",
    EffortLevel.MEDIUM: "medium",
    EffortLevel.HIGH: "high",
    EffortLevel.XHIGH: "xhigh",
    EffortLevel.MAX: "max",
    EffortLevel.ULTRA: "max",
}

_CLAUDE_VERSION_SHORTHAND_RE = re.compile(
    r"^(opus|sonnet|haiku)-(\d+)[._-](\d+)$",
    re.IGNORECASE,
)


def resolve_claude_model_name(raw_model: str | None) -> str | None:
    """Resolve ergonomic shorthands like `opus-4.8` -> `claude-opus-4-8` while keeping aliases (`opus`, `sonnet`, `haiku`, `fable`) and full IDs intact."""
    if not raw_model:
        return None
    cleaned = raw_model.strip()
    m = _CLAUDE_VERSION_SHORTHAND_RE.match(cleaned)
    if m:
        family, major, minor = m.group(1).lower(), m.group(2), m.group(3)
        return f"claude-{family}-{major}-{minor}"
    return cleaned


class ClaudeCliAdapter(ProviderAdapter):
    name = "claude"

    def __init__(self, settings: ProviderSettings) -> None:
        super().__init__(settings)

    def _find_binary(self) -> str | None:
        appdata = Path(os.environ.get("APPDATA", ""))
        localappdata = Path(os.environ.get("LOCALAPPDATA", ""))
        fallbacks = [
            appdata / "npm" / "claude.cmd",
            localappdata / "Programs" / "claude" / "claude.exe",
            Path.home() / ".claude" / "local" / "claude.exe",
        ]
        return locate_binary(
            candidates=("claude.cmd", "claude") if os.name == "nt" else ("claude",),
            configured_path=self.settings.binary_path,
            windows_fallbacks=fallbacks,
        )

    def build_args(
        self,
        model: str | None,
        effort: EffortLevel,
        repo_access: RepoAccessMode,
        has_system_prompt: bool = False,
        system_prompt: str | None = None,
    ) -> list[str]:
        effective_model = resolve_claude_model_name(model or self.settings.default_model)
        args: list[str] = [
            "-p",
            "--no-session-persistence",
            "--output-format",
            "json",
            "--effort",
            CLAUDE_EFFORT_MAP[effort],
        ]
        if effective_model:
            args.extend(["--model", effective_model])

        if repo_access == RepoAccessMode.NONE:
            args.extend(["--tools", "", "--disable-slash-commands", "--strict-mcp-config"])
        else:
            args.extend(
                [
                    "--permission-mode",
                    "plan",
                    "--permission-prompts",
                    "none",
                    "--tools",
                    "Read,Glob,Grep",
                    "--disable-slash-commands",
                    "--strict-mcp-config",
                ]
            )

        # Keep system prompt out of argv if large to avoid Windows cmd.exe length limits
        if has_system_prompt and system_prompt and len(system_prompt) <= 1500:
            args.extend(["--append-system-prompt", system_prompt])

        args.extend(self.settings.extra_args)
        return args

    @staticmethod
    def _extract_json_result(raw_stdout: str) -> tuple[str, dict[str, Any]]:
        if not raw_stdout:
            return "", {}
        try:
            parsed = json.loads(raw_stdout)
            if isinstance(parsed, dict):
                text = str(parsed.get("result") or parsed.get("content") or "")
                meta = {
                    k: parsed[k]
                    for k in ("total_cost_usd", "duration_ms", "num_turns", "session_id", "is_error")
                    if k in parsed
                }
                return text.strip(), meta
            if isinstance(parsed, list):
                for item in reversed(parsed):
                    if isinstance(item, dict) and item.get("type") == "result":
                        return str(item.get("result", "")).strip(), item
        except json.JSONDecodeError:
            pass
        return raw_stdout.strip(), {}

    async def generate(
        self,
        messages: Sequence[Message],
        model: str | None = None,
        effort: EffortLevel = EffortLevel.HIGH,
        repo_access: RepoAccessMode = RepoAccessMode.NONE,
        cwd: str | Path | None = None,
        timeout_sec: float | None = None,
    ) -> ProviderResponse:
        effective_model = model or self.settings.default_model or "default"
        binary = self._find_binary()
        if not binary:
            return ProviderResponse(
                provider=self.name,
                model=effective_model,
                effort=effort,
                ok=False,
                error="Claude CLI ('claude') was not found on PATH.",
            )

        system_prompt, user_prompt = format_messages_for_cli(messages)
        # Never pass multiline prompts via Windows `.cmd`/`.bat` argv (`cmd.exe /c` truncates or mangles newlines/metachars)
        is_windows_batch = os.name == "nt" and binary.lower().endswith((".cmd", ".bat"))
        use_inline_sys = bool(
            system_prompt
            and len(system_prompt) <= 1500
            and not is_windows_batch
            and "\n" not in system_prompt
        )
        stdin_payload = (
            user_prompt
            if (use_inline_sys or not system_prompt)
            else f"<system_instructions>\n{system_prompt}\n</system_instructions>\n\n{user_prompt}"
        )

        args = self.build_args(
            model=model,
            effort=effort,
            repo_access=repo_access,
            has_system_prompt=use_inline_sys,
            system_prompt=system_prompt if use_inline_sys else None,
        )

        res = await run_cli_headless(
            binary=binary,
            args=args,
            stdin_text=stdin_payload,
            cwd=cwd if repo_access == RepoAccessMode.READ_ONLY else None,
            timeout_sec=timeout_sec or self.settings.timeout_sec,
        )

        content, meta = self._extract_json_result(res.stdout)
        is_err_flag = bool(meta.get("is_error"))
        if res.returncode != 0 or is_err_flag or not content:
            err_msg = content if is_err_flag and content else (res.stderr or res.stdout or f"Exit code {res.returncode}")
            return ProviderResponse(
                provider=self.name,
                model=effective_model,
                effort=effort,
                content=content if not is_err_flag else "",
                latency_sec=res.latency_sec,
                ok=False,
                error=err_msg[:1000],
                metadata=meta,
            )

        return ProviderResponse(
            provider=self.name,
            model=effective_model,
            effort=effort,
            content=content,
            latency_sec=res.latency_sec,
            ok=True,
            metadata=meta,
        )

    async def healthcheck(self) -> ProviderHealth:
        binary = self._find_binary()
        if not binary:
            return ProviderHealth(
                provider=self.name,
                available=False,
                detail="Claude CLI not found. Install Claude Code (`npm i -g @anthropic-ai/claude-code`).",
            )
        res = await run_cli_headless(binary=binary, args=["--version"], timeout_sec=15.0)
        version_str = res.stdout or res.stderr or "detected"
        ok = res.returncode == 0
        detail = f"Claude CLI ready ({version_str.splitlines()[0]})" if ok else f"Claude CLI error ({version_str.splitlines()[0]})"
        return ProviderHealth(
            provider=self.name,
            available=ok,
            detail=detail,
            binary_or_url=binary,
            sample_models=["opus (5.5)", "sonnet (5.5)", "haiku (5.5)", "fable", "opus-4.8", "sonnet-4.8"],
        )

    async def list_models(self) -> list[str]:
        return [
            "opus          (rolling latest -> Claude Opus 5.5)",
            "sonnet        (rolling latest -> Claude Sonnet 5.5)",
            "haiku         (rolling latest -> Claude Haiku 5.5)",
            "fable         (Claude Fable alias)",
            "opus-4.8      (shorthand -> claude-opus-4-8)",
            "sonnet-4.8    (shorthand -> claude-sonnet-4-8)",
            "haiku-4.8     (shorthand -> claude-haiku-4-8)",
        ]
