"""CLI end-to-end tests using Typer's CliRunner."""

from __future__ import annotations

from pathlib import Path

from typer.testing import CliRunner

from llm_council.cli import app
from llm_council.config import CouncilConfig, save_user_config


runner = CliRunner()


def test_cli_presets_ask_runs_show_and_dry_run_install(tmp_path: Path, monkeypatch) -> None:
    cfg_path = tmp_path / "config.toml"
    cfg = CouncilConfig(runs_dir=str(tmp_path / "runs"))
    save_user_config(cfg, path=cfg_path)
    monkeypatch.setenv("LLM_COUNCIL_CONFIG", str(cfg_path))

    res_presets = runner.invoke(app, ["presets"])
    assert res_presets.exit_code == 0
    assert "flagship" in res_presets.stdout
    assert "architecture-rfc" in res_presets.stdout

    res_ask = runner.invoke(
        app,
        [
            "ask",
            "Design an idempotent webhook processor",
            "--mode",
            "peer-review",
            "--members",
            "3",
            "--models",
            "mock:m1@low#systems,mock:m2@low#security",
            "--chair",
            "auto",
            "--raw",
        ],
    )
    assert res_ask.exit_code == 0
    assert "# LLM Council Report" in res_ask.stdout
    assert "Stage 2 Peer-Review Leaderboard" in res_ask.stdout

    res_runs = runner.invoke(app, ["runs"])
    assert res_runs.exit_code == 0

    res_show = runner.invoke(app, ["show", "latest", "--proposals", "--raw"])
    assert res_show.exit_code == 0
    assert "Appendix: Individual Council Outputs" in res_show.stdout

    res_dry = runner.invoke(app, ["install-integrations", "--dry-run"])
    assert res_dry.exit_code == 0
    assert "Dry Run" in res_dry.stdout


def test_cli_ask_emits_per_seat_progress_without_raw(tmp_path: Path, monkeypatch) -> None:
    cfg_path = tmp_path / "config.toml"
    cfg = CouncilConfig(runs_dir=str(tmp_path / "runs"))
    save_user_config(cfg, path=cfg_path)
    monkeypatch.setenv("LLM_COUNCIL_CONFIG", str(cfg_path))

    res = runner.invoke(
        app,
        [
            "ask",
            "Design a retry policy",
            "--mode",
            "quick",
            "--models",
            "mock:m1@low#systems,mock:m2@low#security",
            "--no-save",
        ],
    )
    assert res.exit_code == 0
    combined = res.output
    assert "[Stage 1] Starting mock:m1@low#systems" in combined
    assert "[Stage 1] (1/2)" in combined
    assert "[Stage 1] (2/2)" in combined
    assert "[Stage 3 Chair]" in combined
