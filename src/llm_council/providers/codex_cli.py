"""OpenAI Codex CLI (`codex`) subscription provider adapter."""

from __future__ import annotations

import json
import os
import tempfile
import tomllib
from pathlib import Path
from typing import Sequence

from llm_council.config import ProviderSettings
from llm_council.models import EffortLevel, Message, ProviderResponse, RepoAccessMode
from llm_council.providers.base import (
    ProviderAdapter,
    ProviderHealth,
    format_messages_for_cli,
    locate_binary,
    run_cli_headless,
)


CODEX_EFFORT_MAP: dict[EffortLevel, str] = {
    EffortLevel.LOW: "low",
    EffortLevel.MEDIUM: "medium",
    EffortLevel.HIGH: "high",
    EffortLevel.XHIGH: "xhigh",
    EffortLevel.MAX: "max",
    EffortLevel.ULTRA: "ultra",
}

_CODEX_FALLBACK_SHORTHANDS: dict[str, str] = {
    "sol": "gpt-6.2-sol",
    "astra": "gpt-6.2-astra",
    "terra": "gpt-6.1-terra",
    "luna": "gpt-6-luna",
    "reserve": "gpt-reserve",
}


def discover_codex_cached_models(codex_home: Path | None = None) -> list[tuple[str, str]]:
    """Read `(slug, display_name)` entries from `~/.codex/models_cache.json` when available."""
    home = codex_home or Path(os.environ.get("CODEX_HOME", str(Path.home() / ".codex")))
    cache_file = home / "models_cache.json"
    if not cache_file.is_file():
        return []
    try:
        raw = json.loads(cache_file.read_text(encoding="utf-8"))
        models = raw.get("models") or []
        out: list[tuple[str, str]] = []
        for m in models:
            slug = str(m.get("slug") or "").strip()
            disp = str(m.get("display_name") or slug).strip()
            if slug:
                out.append((slug, disp))
        return out
    except Exception:
        return []


def read_codex_default_model(codex_home: Path | None = None) -> str | None:
    """Read user's active `model = ...` from `~/.codex/config.toml` if present."""
    home = codex_home or Path(os.environ.get("CODEX_HOME", str(Path.home() / ".codex")))
    cfg_file = home / "config.toml"
    if not cfg_file.is_file():
        return None
    try:
        with cfg_file.open("rb") as f:
            data = tomllib.load(f)
        val = data.get("model")
        return str(val).strip() if val else None
    except Exception:
        return None


def resolve_codex_model_name(
    raw_model: str | None,
    cached_slugs: Sequence[str] = (),
) -> str | None:
    """Resolve ergonomic shorthands (`sol`, `astra`, `terra`, `6.1-sol`) against live Codex slugs, or pass full slugs straight through."""
    if not raw_model:
        return None
    cleaned = raw_model.strip()
    lower = cleaned.lower()

    # Exact match in cache -> return as-is
    for slug in cached_slugs:
        if slug.lower() == lower:
            return slug

    # Prefix/suffix match against cached slugs (newest models appear first in models_cache.json)
    # e.g. `sol` -> `gpt-6.2-sol`, `6.1-sol` -> `gpt-6.1-sol`, `terra` -> `gpt-6.1-terra`
    for slug in cached_slugs:
        s_low = slug.lower()
        if s_low.endswith(f"-{lower}") or s_low == f"gpt-{lower}":
            return slug

    if lower in _CODEX_FALLBACK_SHORTHANDS:
        return _CODEX_FALLBACK_SHORTHANDS[lower]
    if lower.startswith(("6.", "5.")) and not lower.startswith("gpt-"):
        return f"gpt-{lower}"
    return cleaned


class CodexCliAdapter(ProviderAdapter):
    name = "codex"

    def __init__(self, settings: ProviderSettings) -> None:
        super().__init__(settings)

    def _find_binary(self) -> str | None:
        localappdata = Path(os.environ.get("LOCALAPPDATA", ""))
        appdata = Path(os.environ.get("APPDATA", ""))
        fallbacks = [
            localappdata / "Programs" / "OpenAI" / "Codex" / "bin" / "codex.exe",
            appdata / "npm" / "codex.cmd",
        ]
        return locate_binary(
            candidates=("codex.exe", "codex.cmd", "codex") if os.name == "nt" else ("codex",),
            configured_path=self.settings.binary_path,
            windows_fallbacks=fallbacks,
        )

    def build_args(
        self,
        model: str | None,
        effort_value: str,
        output_file: Path | None = None,
        cached_slugs: Sequence[str] = (),
    ) -> list[str]:
        raw_target = model or self.settings.default_model
        effective_model = resolve_codex_model_name(raw_target, cached_slugs=cached_slugs)
        args: list[str] = [
            "exec",
            "--ephemeral",
            "--sandbox",
            "read-only",
            "--skip-git-repo-check",
            "-c",
            f'model_reasoning_effort="{effort_value}"',
        ]
        if effective_model:
            args.extend(["--model", effective_model])
        if output_file is not None:
            args.extend(["-o", str(output_file)])
        args.extend(self.settings.extra_args)
        args.append("-")
        return args

    async def generate(
        self,
        messages: Sequence[Message],
        model: str | None = None,
        effort: EffortLevel = EffortLevel.HIGH,
        repo_access: RepoAccessMode = RepoAccessMode.NONE,
        cwd: str | Path | None = None,
        timeout_sec: float | None = None,
    ) -> ProviderResponse:
        cached = [s for s, _ in discover_codex_cached_models()]
        resolved_model = resolve_codex_model_name(model or self.settings.default_model, cached_slugs=cached)
        effective_label = resolved_model or read_codex_default_model() or "default"

        binary = self._find_binary()
        if not binary:
            return ProviderResponse(
                provider=self.name,
                model=effective_label,
                effort=effort,
                ok=False,
                error="Codex CLI ('codex') was not found on PATH.",
            )

        system_prompt, user_prompt = format_messages_for_cli(messages)
        if repo_access == RepoAccessMode.NONE:
            guard = "Answer directly using the provided prompt context without running shell commands or scanning external files."
            system_prompt = f"{system_prompt}\n\n{guard}" if system_prompt else guard

        stdin_payload = (
            f"<system_instructions>\n{system_prompt}\n</system_instructions>\n\n{user_prompt}"
            if system_prompt
            else user_prompt
        )

        mapped_effort = CODEX_EFFORT_MAP[effort]

        with tempfile.TemporaryDirectory(prefix="council_codex_") as tmp_dir:
            out_path = Path(tmp_dir) / "last_message.txt"
            exec_cwd = str(cwd or Path.cwd()) if repo_access == RepoAccessMode.READ_ONLY else tmp_dir

            args = self.build_args(
                model=model,
                effort_value=mapped_effort,
                output_file=out_path,
                cached_slugs=cached,
            )
            res = await run_cli_headless(
                binary=binary,
                args=args,
                stdin_text=stdin_payload,
                cwd=exec_cwd,
                timeout_sec=timeout_sec or self.settings.timeout_sec,
            )

            # Fallback to `high` if an older/custom model rejects `xhigh`/`max`/`ultra`
            if (
                res.returncode != 0
                and mapped_effort in ("xhigh", "max", "ultra")
                and "reasoning_effort" in (res.stderr + res.stdout).lower()
            ):
                args_retry = self.build_args(
                    model=model,
                    effort_value="high",
                    output_file=out_path,
                    cached_slugs=cached,
                )
                res = await run_cli_headless(
                    binary=binary,
                    args=args_retry,
                    stdin_text=stdin_payload,
                    cwd=exec_cwd,
                    timeout_sec=timeout_sec or self.settings.timeout_sec,
                )

            file_text = out_path.read_text(encoding="utf-8", errors="replace").strip() if out_path.is_file() else ""
            content = file_text or res.stdout

        if res.returncode != 0 or not content:
            return ProviderResponse(
                provider=self.name,
                model=effective_label,
                effort=effort,
                latency_sec=res.latency_sec,
                ok=False,
                error=(res.stderr or res.stdout or f"Codex exited with code {res.returncode}")[:1000],
            )

        return ProviderResponse(
            provider=self.name,
            model=effective_label,
            effort=effort,
            content=content,
            latency_sec=res.latency_sec,
            ok=True,
        )

    async def healthcheck(self) -> ProviderHealth:
        binary = self._find_binary()
        if not binary:
            return ProviderHealth(
                provider=self.name,
                available=False,
                detail="Codex CLI not found. Install OpenAI Codex CLI.",
            )
        res = await run_cli_headless(binary=binary, args=["--version"], timeout_sec=15.0)
        version_str = res.stdout or res.stderr or "detected"
        ok = res.returncode == 0
        cfg_default = read_codex_default_model()
        default_note = f", default={cfg_default}" if cfg_default else ""
        detail = (
            f"Codex CLI ready ({version_str.splitlines()[0]}{default_note})"
            if ok
            else f"Codex CLI error ({version_str.splitlines()[0]})"
        )
        cached_slugs = [slug for slug, _ in discover_codex_cached_models()]
        samples = cached_slugs[:6] if cached_slugs else ["gpt-6.2-sol", "gpt-6.2-astra", "gpt-6.1-terra"]
        return ProviderHealth(
            provider=self.name,
            available=ok,
            detail=detail,
            binary_or_url=binary,
            sample_models=samples,
        )

    async def list_models(self) -> list[str]:
        cached = discover_codex_cached_models()
        if cached:
            return [f"{slug:<20} ({disp})" for slug, disp in cached]
        return [
            "gpt-6.2-sol          (shorthand: sol)",
            "gpt-6.2-astra        (shorthand: astra)",
            "gpt-6.1-terra        (shorthand: terra)",
            "gpt-6.1-sol          (shorthand: 6.1-sol)",
        ]
