"""Provider adapter interfaces and Windows-safe async subprocess utilities."""

from __future__ import annotations

import asyncio
import os
import shutil
import subprocess
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Sequence

from pydantic import BaseModel

from llm_council.config import ProviderSettings
from llm_council.models import EffortLevel, Message, ProviderResponse, RepoAccessMode


NESTED_ENV_VARS_TO_STRIP = (
    "CLAUDECODE",
    "CLAUDE_CODE_ENTRYPOINT",
    "CLAUDE_CODE_SSE_PORT",
    "CLAUDE_CODE_PARENT_SESSION_ID",
)


class ProviderHealth(BaseModel):
    provider: str
    available: bool
    detail: str
    binary_or_url: str | None = None
    sample_models: list[str] = []


def sanitize_subprocess_env(extra_env: dict[str, str] | None = None) -> dict[str, str]:
    """Copy `os.environ` while removing recursive agent session guards and enforcing UTF-8."""
    env = {k: v for k, v in os.environ.items() if k not in NESTED_ENV_VARS_TO_STRIP}
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    env["NO_COLOR"] = "1"
    if extra_env:
        env.update(extra_env)
    return env


def locate_binary(
    candidates: Sequence[str],
    configured_path: str | None = None,
    windows_fallbacks: Sequence[Path] = (),
) -> str | None:
    """Locate an executable via explicit config, `PATH`, or common Windows install locations."""
    if configured_path:
        expanded = Path(os.path.expandvars(configured_path)).expanduser()
        if expanded.is_file():
            return str(expanded)
        found_cfg = shutil.which(configured_path)
        if found_cfg:
            return found_cfg

    for name in candidates:
        found = shutil.which(name)
        if found:
            return found

    if os.name == "nt":
        for fb in windows_fallbacks:
            if fb.is_file():
                return str(fb)
    return None


def build_exec_argv(binary: str, args: Sequence[str]) -> list[str]:
    """Wrap `.cmd` / `.bat` shims safely on Windows so `create_subprocess_exec` can launch them."""
    if os.name == "nt" and binary.lower().endswith((".cmd", ".bat")):
        return ["cmd.exe", "/d", "/c", binary, *args]
    return [binary, *args]


async def _kill_process_tree(proc: asyncio.subprocess.Process) -> None:
    if proc.returncode is not None:
        return
    try:
        if os.name == "nt" and proc.pid:
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
                timeout=5,
            )
        else:
            proc.kill()
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass
    try:
        await asyncio.wait_for(proc.wait(), timeout=3.0)
    except Exception:
        pass


class SubprocessResult(BaseModel):
    returncode: int
    stdout: str
    stderr: str
    latency_sec: float
    timed_out: bool = False


async def run_cli_headless(
    binary: str,
    args: Sequence[str],
    stdin_text: str | None = None,
    cwd: str | Path | None = None,
    timeout_sec: float = 300.0,
    extra_env: dict[str, str] | None = None,
) -> SubprocessResult:
    """Execute a CLI binary headlessly with UTF-8 stdin piping and safe process-tree cleanup."""
    argv = build_exec_argv(binary, args)
    env = sanitize_subprocess_env(extra_env)
    start = time.perf_counter()

    try:
        proc = await asyncio.create_subprocess_exec(
            *argv,
            stdin=asyncio.subprocess.PIPE if stdin_text is not None else asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            cwd=str(cwd) if cwd else None,
            env=env,
        )
    except OSError as exc:
        elapsed = time.perf_counter() - start
        return SubprocessResult(
            returncode=-1,
            stdout="",
            stderr=f"Failed to launch '{binary}': {exc}",
            latency_sec=elapsed,
            timed_out=False,
        )

    stdin_bytes = stdin_text.encode("utf-8") if stdin_text is not None else None
    try:
        stdout_b, stderr_b = await asyncio.wait_for(
            proc.communicate(input=stdin_bytes),
            timeout=timeout_sec,
        )
        elapsed = time.perf_counter() - start
        return SubprocessResult(
            returncode=proc.returncode or 0,
            stdout=stdout_b.decode("utf-8", errors="replace").strip(),
            stderr=stderr_b.decode("utf-8", errors="replace").strip(),
            latency_sec=elapsed,
            timed_out=False,
        )
    except asyncio.TimeoutError:
        await _kill_process_tree(proc)
        elapsed = time.perf_counter() - start
        return SubprocessResult(
            returncode=-1,
            stdout="",
            stderr=f"Process timed out after {timeout_sec:.0f}s.",
            latency_sec=elapsed,
            timed_out=True,
        )
    except asyncio.CancelledError:
        await _kill_process_tree(proc)
        raise


def format_messages_for_cli(messages: Sequence[Message]) -> tuple[str | None, str]:
    """Extract optional system prompt and combine user/assistant messages into a clean transcript."""
    system_parts: list[str] = []
    convo_parts: list[str] = []

    for msg in messages:
        if msg.role == "system":
            system_parts.append(msg.content.strip())
        elif msg.role == "user":
            convo_parts.append(msg.content.strip())
        elif msg.role == "assistant":
            convo_parts.append(f"[Previous Assistant Output]\n{msg.content.strip()}")

    system_prompt = "\n\n".join(p for p in system_parts if p) or None
    if len(convo_parts) == 1:
        user_prompt = convo_parts[0]
    else:
        user_prompt = "\n\n---\n\n".join(p for p in convo_parts if p)
    return system_prompt, user_prompt


def effort_reasoning_preamble(effort: EffortLevel) -> str:
    """Prompt-level reasoning depth instructions for providers without native reasoning flags."""
    if effort == EffortLevel.LOW:
        return "Be direct, concise, and focus immediately on the highest-signal answer."
    if effort == EffortLevel.MEDIUM:
        return "Think methodically through requirements, trade-offs, and key failure modes before answering."
    if effort == EffortLevel.HIGH:
        return (
            "Apply deep architectural rigor: decompose constraints from first principles, evaluate "
            "competing designs, check edge cases and operational bottlenecks, then present a sharp analysis."
        )
    return (
        "Apply maximum first-principles rigor: systematically derive constraints, stress-test assumptions "
        "against scale/security/correctness failure modes, verify internal consistency, and surface non-obvious insights."
    )


class ProviderAdapter(ABC):
    """Base interface implemented by all subscription CLI and HTTP model providers."""

    name: str

    def __init__(self, settings: ProviderSettings) -> None:
        self.settings = settings

    @abstractmethod
    async def generate(
        self,
        messages: Sequence[Message],
        model: str | None = None,
        effort: EffortLevel = EffortLevel.HIGH,
        repo_access: RepoAccessMode = RepoAccessMode.NONE,
        cwd: str | Path | None = None,
        timeout_sec: float | None = None,
    ) -> ProviderResponse:
        """Generate a completion from the provider."""

    @abstractmethod
    async def healthcheck(self) -> ProviderHealth:
        """Check whether the provider is installed/configured and ready."""

    async def list_models(self) -> list[str]:
        """Return known or dynamically discovered model identifiers."""
        return []
