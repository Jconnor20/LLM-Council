"""Google Antigravity CLI (`agy`) subscription provider adapter."""

from __future__ import annotations

import json
import os
import re
import tempfile
from pathlib import Path
from typing import Any, Sequence

from llm_council.config import ProviderSettings
from llm_council.models import EffortLevel, Message, ProviderResponse, RepoAccessMode
from llm_council.providers.base import (
    ProviderAdapter,
    ProviderHealth,
    effort_reasoning_preamble,
    format_messages_for_cli,
    locate_binary,
    run_cli_headless,
)


AGY_EFFORT_MAP: dict[EffortLevel, str] = {
    EffortLevel.LOW: "low",
    EffortLevel.MEDIUM: "medium",
    EffortLevel.HIGH: "high",
    EffortLevel.XHIGH: "xhigh",
    EffortLevel.MAX: "max",
    EffortLevel.ULTRA: "max",
}

_BAKED_TIER_RE = re.compile(r"(\((low|medium|high|max|xhigh)\)|-(low|medium|high|max|xhigh)$)", re.IGNORECASE)

# Empirically, `agy --input-format stream-json` truncates single user messages around ~195-200 KB (~59K tokens).
# Payloads above AGY_INLINE_CHAR_LIMIT are staged into <=36 KB / <=600-line chunk files inside a temp directory
# (mounted via `--add-dir` when `repo_access=read-only`) so `agy` reads 100% of every member's output without loss.
AGY_INLINE_CHAR_LIMIT = 140_000
AGY_CHUNK_MAX_BYTES = 36_000
AGY_CHUNK_MAX_LINES = 600


def split_payload_chunks(
    text: str,
    max_bytes: int = AGY_CHUNK_MAX_BYTES,
    max_lines: int = AGY_CHUNK_MAX_LINES,
) -> list[str]:
    """Split a large UTF-8 payload cleanly on line boundaries so each chunk fits a single file-read call."""
    if not text:
        return []

    chunks: list[str] = []
    cur_lines: list[str] = []
    cur_bytes = 0

    for raw_line in text.splitlines(keepends=True):
        line_bytes = len(raw_line.encode("utf-8"))
        if line_bytes > max_bytes:
            # Flush current buffer first, then slice the overly long single line safely by chars
            if cur_lines:
                chunks.append("".join(cur_lines))
                cur_lines = []
                cur_bytes = 0
            step = max(1000, max_bytes // 2)
            for idx in range(0, len(raw_line), step):
                chunks.append(raw_line[idx : idx + step])
            continue

        if cur_lines and (cur_bytes + line_bytes > max_bytes or len(cur_lines) >= max_lines):
            chunks.append("".join(cur_lines))
            cur_lines = []
            cur_bytes = 0

        cur_lines.append(raw_line)
        cur_bytes += line_bytes

    if cur_lines:
        chunks.append("".join(cur_lines))
    return chunks


def model_has_baked_effort(model_name: str | None) -> bool:
    """Detect whether an Antigravity model ID already embeds an effort tier (e.g. 'gemini-4-neon-high' or 'Gemini 4 Carbon (Medium)')."""
    if not model_name:
        return False
    return bool(_BAKED_TIER_RE.search(model_name.strip()))


def resolve_antigravity_model(raw_model: str | None, effort: EffortLevel) -> str | None:
    """Resolve ergonomic Antigravity family shorthands (`neon`, `carbon`, `hydrogen`/`hydron`, `orchestrator*`)
    into exact `agy models` slugs paired with the requested effort tier, while passing full slugs straight through.
    """
    if not raw_model:
        return None

    cleaned = raw_model.strip()
    lower = cleaned.lower()

    # Tier mapping for Gemini 4 families that support xhigh (Neon, Hydrogen) vs cap at high (Carbon, Claude 5.5)
    tier_xhigh_capable = {
        EffortLevel.LOW: "low",
        EffortLevel.MEDIUM: "medium",
        EffortLevel.HIGH: "high",
        EffortLevel.XHIGH: "xhigh",
        EffortLevel.MAX: "xhigh",
        EffortLevel.ULTRA: "xhigh",
    }[effort]

    tier_high_capped = {
        EffortLevel.LOW: "low",
        EffortLevel.MEDIUM: "medium",
        EffortLevel.HIGH: "high",
        EffortLevel.XHIGH: "high",
        EffortLevel.MAX: "high",
        EffortLevel.ULTRA: "high",
    }[effort]

    if lower in ("neon", "gemini-4-neon"):
        return f"gemini-4-neon-{tier_xhigh_capable}"
    if lower in ("carbon", "gemini-4-carbon"):
        return f"gemini-4-carbon-{tier_high_capped}"
    if lower in ("hydrogen", "hydron", "gemini-4-hydrogen"):
        return f"gemini-4-hydrogen-{tier_xhigh_capable}"
    if lower in ("orchestrator", "orchestrator-carbon"):
        return "gemini-pro-orchestrator"
    if lower == "orchestrator-neon":
        return "gemini-pro-orchestrator-neon"
    if lower in ("orchestrator-argon", "argon"):
        return "gemini-pro-orchestrator-argon"
    if lower in ("claude-opus", "opus-5.5", "claude-opus-5-5"):
        return f"claude-opus-5-5-{tier_high_capped}"
    if lower in ("claude-sonnet", "sonnet-5.5", "claude-sonnet-5-5"):
        return f"claude-sonnet-5-5-{tier_high_capped}"

    return cleaned


class AntigravityCliAdapter(ProviderAdapter):
    name = "antigravity"

    def __init__(self, settings: ProviderSettings) -> None:
        super().__init__(settings)

    def _find_binary(self) -> str | None:
        localappdata = Path(os.environ.get("LOCALAPPDATA", ""))
        fallbacks = [
            localappdata / "agy" / "bin" / "agy.EXE",
            localappdata / "agy" / "bin" / "agy.exe",
            localappdata / "Programs" / "Antigravity" / "bin" / "agy.exe",
        ]
        return locate_binary(
            candidates=("agy.exe", "agy") if os.name == "nt" else ("agy",),
            configured_path=self.settings.binary_path,
            windows_fallbacks=fallbacks,
        )

    def build_args(
        self,
        model: str | None,
        effort: EffortLevel,
        prompt_arg: str | None = None,
        include_effort_flag: bool = True,
        add_dirs: Sequence[str | Path] = (),
    ) -> list[str]:
        effective_model = resolve_antigravity_model(model or self.settings.default_model, effort=effort)
        args: list[str] = [
            "--sandbox",
            "--disable-slash-commands",
            "--input-format",
            "stream-json",
            "--output-format",
            "stream-json",
        ]
        if effective_model:
            args.extend(["--model", effective_model])
        if include_effort_flag and not model_has_baked_effort(effective_model):
            args.extend(["--effort", AGY_EFFORT_MAP[effort]])
        for extra_dir in add_dirs:
            args.extend(["--add-dir", str(extra_dir)])
        args.extend(self.settings.extra_args)
        return args

    @staticmethod
    def _clean_output(raw_stdout: str) -> tuple[str, dict[str, Any]]:
        if not raw_stdout:
            return "", {}

        # Primary path: NDJSON stream emitted by `--output-format stream-json`
        result_meta: dict[str, Any] | None = None
        deltas: list[str] = []
        parsed_any_event = False
        for line in raw_stdout.splitlines():
            stripped = line.strip()
            if not stripped or not stripped.startswith("{"):
                continue
            try:
                obj = json.loads(stripped)
            except json.JSONDecodeError:
                continue
            if not isinstance(obj, dict):
                continue
            event = obj.get("event")
            if event == "result" and isinstance(obj.get("result"), dict):
                parsed_any_event = True
                result_meta = obj["result"]
            elif event == "step_update" and isinstance(obj.get("step_update"), dict):
                parsed_any_event = True
                step = obj["step_update"]
                if step.get("step_type") == "agent_response" and isinstance(step.get("text_delta"), str):
                    deltas.append(step["text_delta"])

        if parsed_any_event:
            meta = result_meta or {}
            response_text = str(meta.get("response") or "").strip()
            if not response_text and deltas:
                response_text = "".join(deltas).strip()
            return response_text, meta

        # Fallback: single JSON object or plain text
        try:
            parsed = json.loads(raw_stdout)
            if isinstance(parsed, dict):
                for key in ("result", "response", "content", "text"):
                    if key in parsed and parsed[key]:
                        return str(parsed[key]).strip(), parsed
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
        resolved_model = resolve_antigravity_model(model or self.settings.default_model, effort=effort)
        effective_label = resolved_model or "default"
        binary = self._find_binary()
        if not binary:
            return ProviderResponse(
                provider=self.name,
                model=effective_label,
                effort=effort,
                ok=False,
                error="Antigravity CLI ('agy') was not found on PATH.",
            )

        system_prompt, user_prompt = format_messages_for_cli(messages)
        if effort in (EffortLevel.MAX, EffortLevel.ULTRA):
            preamble = effort_reasoning_preamble(effort)
            system_prompt = f"{system_prompt}\n\n{preamble}" if system_prompt else preamble

        combined = (
            f"<system_instructions>\n{system_prompt}\n</system_instructions>\n\n{user_prompt}"
            if system_prompt
            else user_prompt
        )

        staged_file_count = 0
        with tempfile.TemporaryDirectory(prefix="council_agy_") as tmp_dir:
            exec_cwd = str(cwd or Path.cwd()) if repo_access == RepoAccessMode.READ_ONLY else tmp_dir
            add_dirs: list[str] = []

            if len(combined) > AGY_INLINE_CHAR_LIMIT:
                # Stage the full user payload into <=36 KB / <=600-line chunks so `agy` never hits its
                # ~195 KB single-message stream-json truncation ceiling and can read all parts in parallel.
                chunks = split_payload_chunks(user_prompt)
                staged_file_count = len(chunks)
                manifest_lines: list[str] = []
                for idx, chunk in enumerate(chunks, 1):
                    part_path = Path(tmp_dir) / f"council_input_{idx:02d}.md"
                    part_path.write_text(chunk, encoding="utf-8")
                    line_count = chunk.count("\n") + (0 if chunk.endswith("\n") else 1)
                    byte_count = len(chunk.encode("utf-8"))
                    manifest_lines.append(
                        f"- Part {idx}/{staged_file_count}: `{part_path}` ({line_count} lines, {byte_count:,} bytes)"
                    )

                if repo_access == RepoAccessMode.READ_ONLY:
                    add_dirs.append(tmp_dir)

                loader_body = (
                    "The complete council deliberation payload exceeds single-message inline limits, so 100% of it "
                    f"has been staged without truncation across {staged_file_count} sequential Markdown files:\n\n"
                    + "\n".join(manifest_lines)
                    + "\n\n**CRITICAL INSTRUCTIONS:**\n"
                    + f"1. Read ALL {staged_file_count} files completely (you may read them in parallel) BEFORE drafting your response.\n"
                    + "2. Do NOT skip any part—every council member's proposal, critique, and reference context is contained across these parts.\n"
                    + "3. Once you have read all parts in full, follow the system instructions and deliver your complete response directly."
                )
                effective_message = (
                    f"<system_instructions>\n{system_prompt}\n</system_instructions>\n\n{loader_body}"
                    if system_prompt
                    else loader_body
                )
            else:
                effective_message = combined

            # Always pass the prompt via stream-json NDJSON on stdin:
            # avoids Windows 32K argv limits and works reliably for council payloads.
            stdin_payload = (
                json.dumps(
                    {"event": "user", "message": {"role": "user", "content": effective_message}},
                    ensure_ascii=False,
                )
                + "\n"
            )

            args = self.build_args(model=model, effort=effort, include_effort_flag=True, add_dirs=add_dirs)
            res = await run_cli_headless(
                binary=binary,
                args=args,
                stdin_text=stdin_payload,
                cwd=exec_cwd,
                timeout_sec=timeout_sec or self.settings.timeout_sec,
            )

            # Graceful retry without --effort if a specific model/CLI build rejects --effort
            if res.returncode != 0 and "--effort" in args and "effort" in (res.stderr + res.stdout).lower():
                args_no_effort = self.build_args(
                    model=model,
                    effort=effort,
                    include_effort_flag=False,
                    add_dirs=add_dirs,
                )
                res = await run_cli_headless(
                    binary=binary,
                    args=args_no_effort,
                    stdin_text=stdin_payload,
                    cwd=exec_cwd,
                    timeout_sec=timeout_sec or self.settings.timeout_sec,
                )

        content, meta = self._clean_output(res.stdout)
        if staged_file_count:
            meta = {**meta, "staged_input_files": staged_file_count, "input_chars": len(combined)}
        stream_err = str(meta.get("error") or "").strip() if meta.get("status") == "ERROR" else ""
        if res.returncode != 0 or stream_err or not content:
            err_detail = (
                stream_err
                or res.stderr
                or res.stdout
                or f"Antigravity CLI exited with code {res.returncode}"
            )
            return ProviderResponse(
                provider=self.name,
                model=effective_label,
                effort=effort,
                latency_sec=res.latency_sec,
                ok=False,
                error=err_detail[:1000],
                metadata=meta,
            )

        return ProviderResponse(
            provider=self.name,
            model=effective_label,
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
                detail="Antigravity CLI ('agy') not found.",
            )
        res = await run_cli_headless(binary=binary, args=["--version"], timeout_sec=15.0)
        version_str = res.stdout or res.stderr or "detected"
        ok = res.returncode == 0
        detail = (
            f"Antigravity CLI ready ({version_str.splitlines()[0]})"
            if ok
            else f"Antigravity CLI error ({version_str.splitlines()[0]})"
        )
        return ProviderHealth(
            provider=self.name,
            available=ok,
            detail=detail,
            binary_or_url=binary,
            sample_models=["neon", "carbon", "hydrogen", "orchestrator-neon", "claude-opus-5-5-high"],
        )

    async def list_models(self) -> list[str]:
        binary = self._find_binary()
        if not binary:
            return []
        res = await run_cli_headless(binary=binary, args=["models"], timeout_sec=20.0)
        if res.returncode == 0 and res.stdout:
            lines: list[str] = []
            for ln in res.stdout.splitlines():
                stripped = ln.strip()
                if not stripped or stripped.startswith("#") or stripped.lower().startswith("fetching"):
                    continue
                if "\t" in stripped:
                    slug, disp = stripped.split("\t", 1)
                    lines.append(f"{slug:<30} ({disp})")
                else:
                    lines.append(stripped)
            if lines:
                return lines
        return [
            "neon                           (shorthand -> gemini-4-neon-{low|medium|high|xhigh})",
            "carbon                         (shorthand -> gemini-4-carbon-{low|medium|high})",
            "hydrogen / hydron              (shorthand -> gemini-4-hydrogen-{low|medium|high|xhigh})",
        ]
