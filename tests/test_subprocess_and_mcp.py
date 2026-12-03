"""Tests for Windows stdin subprocess piping, env sanitization, context bundling, installer, and MCP tools."""

from __future__ import annotations

import json
import os
import sys
import tomllib
from pathlib import Path

import llm_council.mcp_server as mcp_mod
from llm_council.config import CouncilConfig, PresetConfig, save_user_config
from llm_council.context import build_context_bundle
from llm_council.integrations.installer import install_integrations
from llm_council.models import DeliberationMode, EffortLevel
from llm_council.providers.base import run_cli_headless, sanitize_subprocess_env


async def test_windows_stdin_large_payload_and_env_sanitization(monkeypatch) -> None:
    monkeypatch.setenv("CLAUDECODE", "1")
    monkeypatch.setenv("CLAUDE_CODE_ENTRYPOINT", "cli")

    clean_env = sanitize_subprocess_env()
    assert "CLAUDECODE" not in clean_env
    assert "CLAUDE_CODE_ENTRYPOINT" not in clean_env

    # Pipe a 30,000-character UTF-8 string via stdin (exceeds Windows 8,191 cmd.exe limit)
    large_prompt = "Architecture token unicode Δ — " * 1000
    script = (
        "import os, sys; data = sys.stdin.read(); "
        "print(f'LEN={len(data)}|CC={os.environ.get(\"CLAUDECODE\", \"NONE\")}')"
    )
    res = await run_cli_headless(
        binary=sys.executable,
        args=["-c", script],
        stdin_text=large_prompt,
        timeout_sec=15.0,
    )
    assert res.returncode == 0
    assert f"LEN={len(large_prompt)}|CC=NONE" in res.stdout


def test_context_bundler_packs_globs_and_skips_binaries(tmp_path: Path) -> None:
    src = tmp_path / "src"
    src.mkdir()
    (src / "app.py").write_text("def main():\n    return 42\n", encoding="utf-8")
    (src / "blob.bin").write_bytes(b"\x00\x01\x02\x03binary")

    bundle = build_context_bundle(context_files=["src/*"], cwd=tmp_path)
    assert 'path="src/app.py"' in bundle
    assert "return 42" in bundle
    assert "blob.bin" not in bundle


def test_cross_app_installer_creates_configs_backups_and_skills(tmp_path: Path) -> None:
    fake_home = tmp_path / "home"
    fake_home.mkdir()

    # Seed existing configs to verify non-destructive merge + .bak creation
    claude_cfg = fake_home / ".claude.json"
    claude_cfg.write_text(json.dumps({"existingKey": True, "mcpServers": {"other": {"command": "x"}}}), encoding="utf-8")

    codex_dir = fake_home / ".codex"
    codex_dir.mkdir()
    codex_cfg = codex_dir / "config.toml"
    codex_cfg.write_text('model = "o3"\n', encoding="utf-8")

    actions = install_integrations(home_dir=fake_home, dry_run=False)
    assert len(actions) == 6

    # Verify Antigravity MCP & Skill
    agy_mcp = json.loads((fake_home / ".gemini" / "config" / "mcp_config.json").read_text(encoding="utf-8"))
    assert "llm-council" in agy_mcp["mcpServers"]
    assert (fake_home / ".gemini" / "config" / "skills" / "council" / "SKILL.md").is_file()

    # Verify Claude MCP merge + backup + Skill
    assert (fake_home / ".claude.json.bak").is_file()
    merged_claude = json.loads(claude_cfg.read_text(encoding="utf-8"))
    assert merged_claude["existingKey"] is True
    assert "other" in merged_claude["mcpServers"]
    assert "llm-council" in merged_claude["mcpServers"]
    assert (fake_home / ".claude" / "skills" / "council" / "SKILL.md").is_file()

    # Verify Codex TOML merge + backup + Skill
    assert (codex_dir / "config.toml.bak").is_file()
    with codex_cfg.open("rb") as f:
        merged_codex = tomllib.load(f)
    assert merged_codex["model"] == "o3"
    assert "llm_council" in merged_codex["mcp_servers"]
    assert (codex_dir / "skills" / "council" / "SKILL.md").is_file()


async def test_mcp_server_tools_roundtrip_with_mock_provider(tmp_path: Path, monkeypatch) -> None:
    cfg_path = tmp_path / "config.toml"
    cfg = CouncilConfig(
        default_preset="mock-preset",
        runs_dir=str(tmp_path / "runs"),
        presets={
            "mock-preset": PresetConfig(
                description="Mock test council",
                mode=DeliberationMode.QUICK,
                effort=EffortLevel.LOW,
                seats=["mock:alpha@low#systems", "mock:beta@low#security"],
                chair="mock:chair@low",
            )
        },
    )
    save_user_config(cfg, path=cfg_path)
    monkeypatch.setenv("LLM_COUNCIL_CONFIG", str(cfg_path))

    class _FakeMCPContext:
        def __init__(self) -> None:
            self.infos: list[str] = []
            self.warnings: list[str] = []
            self.progress: list[tuple[float, str | None]] = []

        async def info(self, message: str) -> None:
            self.infos.append(message)

        async def warning(self, message: str) -> None:
            self.warnings.append(message)

        async def report_progress(self, progress: float, total: float | None = None, message: str | None = None) -> None:
            self.progress.append((progress, message))

    fake_ctx = _FakeMCPContext()
    delib_md = await mcp_mod.council_deliberate(
        prompt="Test MCP council tool execution",
        mode="quick",
        num_members=2,
        effort="low",
        cwd=str(tmp_path),
        ctx=fake_ctx,  # type: ignore[arg-type]
    )
    assert "# Council Run `" in delib_md
    assert "## Chairman Synthesis" in delib_md
    assert any("[Stage 1] (1/2)" in msg for msg in fake_ctx.infos)
    assert any("[Stage 1] (2/2)" in msg for msg in fake_ctx.infos)
    assert any("[Stage 3 Chair]" in msg for msg in fake_ctx.infos)
    assert len(fake_ctx.progress) >= 5

    read_md = await mcp_mod.council_read_run(run_id="latest", include_raw_proposals=True, cwd=str(tmp_path))
    assert "## Individual Stage Outputs" in read_md

    followup_md = await mcp_mod.council_followup(question="Clarify alpha point", run_id="latest", cwd=str(tmp_path))
    assert "## Chairman Synthesis" in followup_md


async def test_mcp_stdio_jsonrpc_handshake() -> None:
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "llm_council.mcp_server"],
        env={**os.environ, "PYTHONUTF8": "1"},
    )
    async with stdio_client(params) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()
            tools_res = await session.list_tools()
            tool_names = {t.name for t in tools_res.tools}
            assert {
                "council_deliberate",
                "council_answer",
                "council_gate",
                "council_followup",
                "council_read_run",
                "council_status",
            }.issubset(tool_names)
