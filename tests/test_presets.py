"""Tests for adding, editing, setting default, scoping, and deleting Council presets via CLI and MCP."""

from __future__ import annotations

from pathlib import Path

from typer.testing import CliRunner

import llm_council.mcp_server as mcp_mod
from llm_council.cli import app
from llm_council.config import get_preset_sources, load_config


runner = CliRunner()


def test_cli_preset_save_partial_edit_use_local_and_delete(tmp_path: Path, monkeypatch) -> None:
    user_cfg = tmp_path / "user_config.toml"
    monkeypatch.setenv("LLM_COUNCIL_CONFIG", str(user_cfg))
    monkeypatch.chdir(tmp_path)

    # 1. Create a new global preset and set as default
    res_create = runner.invoke(
        app,
        [
            "preset",
            "save",
            "my-trio",
            "--models",
            "claude:opus@max#systems,codex:astra@xhigh#security,antigravity:neon@xhigh#product",
            "--mode",
            "rfc",
            "--chair",
            "claude:opus@max",
            "--description",
            "Custom trio",
            "--set-default",
        ],
    )
    assert res_create.exit_code == 0, res_create.output

    cfg = load_config(cwd=tmp_path)
    assert cfg.default_preset == "my-trio"
    assert cfg.presets["my-trio"].mode.value == "rfc"
    assert cfg.presets["my-trio"].chair == "claude:opus@max"
    assert get_preset_sources(cwd=tmp_path)["my-trio"] == "user"

    # 2. Partial edit: change ONLY the chair and effort while preserving seats & mode!
    res_edit = runner.invoke(
        app,
        ["preset", "save", "my-trio", "--chair", "auto", "--effort", "xhigh"],
    )
    assert res_edit.exit_code == 0, res_edit.output
    cfg2 = load_config(cwd=tmp_path)
    assert cfg2.presets["my-trio"].chair == "auto"
    assert cfg2.presets["my-trio"].effort.value == "xhigh"
    assert cfg2.presets["my-trio"].mode.value == "rfc"
    assert len(cfg2.presets["my-trio"].seats) == 3

    # 3. Interactive `preset edit` via piped prompts
    interactive_inputs = "\n".join(
        [
            "claude:sonnet-4.8@high#simplicity,codex:6.1-terra@high#systems",  # seats
            "assess",       # mode
            "high",         # effort
            "auto",         # chair
            "read-only",    # repo_access
            "Edited interactively",  # description
        ]
    ) + "\n"
    res_inter = runner.invoke(app, ["preset", "edit", "my-trio"], input=interactive_inputs)
    assert res_inter.exit_code == 0, res_inter.output
    cfg3 = load_config(cwd=tmp_path)
    assert cfg3.presets["my-trio"].mode.value == "assess"
    assert cfg3.presets["my-trio"].repo_access.value == "read-only"
    assert cfg3.presets["my-trio"].description == "Edited interactively"

    # 4. Override a built-in preset (`flagship`), then reset it back to factory defaults via `delete`
    res_override = runner.invoke(app, ["preset", "save", "flagship", "--chair", "codex:sol@max"])
    assert res_override.exit_code == 0
    assert load_config(cwd=tmp_path).presets["flagship"].chair == "codex:sol@max"
    assert get_preset_sources(cwd=tmp_path)["flagship"] == "user (override)"

    res_reset = runner.invoke(app, ["preset", "delete", "flagship"])
    assert res_reset.exit_code == 0
    assert "Reset" in res_reset.stdout
    assert load_config(cwd=tmp_path).presets["flagship"].chair == "auto"
    assert get_preset_sources(cwd=tmp_path)["flagship"] == "built-in"

    # 5. Project-local `--local` preset saved in `./council.toml`
    res_local = runner.invoke(
        app,
        ["preset", "save", "repo-gate", "--models", "mock:a@low,mock:b@low", "--mode", "gate", "--local"],
    )
    assert res_local.exit_code == 0
    assert (tmp_path / "council.toml").is_file()
    assert get_preset_sources(cwd=tmp_path)["repo-gate"] == "local"

    # 6. `preset show` & `preset use` & `preset delete`
    assert runner.invoke(app, ["preset", "show", "my-trio"]).exit_code == 0
    assert runner.invoke(app, ["preset", "use", "flagship"]).exit_code == 0
    assert load_config(cwd=tmp_path).default_preset == "flagship"
    assert runner.invoke(app, ["preset", "delete", "my-trio"]).exit_code == 0
    assert "my-trio" not in load_config(cwd=tmp_path).presets


def test_ask_save_preset_flag(tmp_path: Path, monkeypatch) -> None:
    user_cfg = tmp_path / "user_config.toml"
    monkeypatch.setenv("LLM_COUNCIL_CONFIG", str(user_cfg))

    res = runner.invoke(
        app,
        [
            "ask",
            "Quick smoke prompt",
            "--mode",
            "quick",
            "--models",
            "mock:m1@low#systems,mock:m2@low#security",
            "--save-preset",
            "saved-from-ask",
            "--no-save",
            "--raw",
        ],
    )
    assert res.exit_code == 0, res.output
    cfg = load_config()
    assert "saved-from-ask" in cfg.presets
    assert cfg.presets["saved-from-ask"].mode.value == "quick"


async def test_mcp_save_and_delete_preset_tools(tmp_path: Path, monkeypatch) -> None:
    user_cfg = tmp_path / "user_config.toml"
    monkeypatch.setenv("LLM_COUNCIL_CONFIG", str(user_cfg))

    out = await mcp_mod.council_save_preset(
        name="mcp-arch",
        models="claude:opus@high#systems,codex:astra@xhigh#security",
        mode="rfc",
        set_default=True,
        cwd=str(tmp_path),
    )
    assert "Created preset `mcp-arch`" in out
    assert load_config(cwd=tmp_path).default_preset == "mcp-arch"

    out_edit = await mcp_mod.council_save_preset(
        name="mcp-arch",
        chair="claude:opus@max",
        cwd=str(tmp_path),
    )
    assert "Updated preset `mcp-arch`" in out_edit
    assert load_config(cwd=tmp_path).presets["mcp-arch"].chair == "claude:opus@max"

    out_del = await mcp_mod.council_delete_preset(
        name="mcp-arch",
        set_new_default="flagship",
        cwd=str(tmp_path),
    )
    assert "Deleted custom preset `mcp-arch`" in out_del
    assert "mcp-arch" not in load_config(cwd=tmp_path).presets
