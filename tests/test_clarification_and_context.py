"""Tests for two-stage clarifying questions, checkpoint resume, fair context budgeting, and anti-truncation fixes."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

from typer.testing import CliRunner

import llm_council.mcp_server as mcp_mod
from llm_council.clarification import (
    build_clarification_answers,
    consolidate_questions,
    parse_blocking_questions_from_text,
    parse_clarification_response,
)
from llm_council.cli import app
from llm_council.config import CouncilConfig, PresetConfig, ProviderSettings, save_user_config
from llm_council.context import build_context_bundle_with_meta
from llm_council.models import (
    ClarificationAnswer,
    ClarificationPhase,
    CouncilRequest,
    DeliberationMode,
    EffortLevel,
    Message,
    ProviderResponse,
    RepoAccessMode,
    RunStatus,
    SeatSpec,
    StageOutput,
    parse_seat_spec,
)
from llm_council.orchestrator import CouncilOrchestrator
from llm_council.prompts import (
    build_chair_synthesis_messages,
    build_followup_messages,
    build_peer_review_messages,
    build_rebuttal_messages,
    build_red_team_messages,
)
from llm_council.providers.antigravity_cli import (
    AGY_CHUNK_MAX_BYTES,
    AGY_CHUNK_MAX_LINES,
    AGY_INLINE_CHAR_LIMIT,
    AntigravityCliAdapter,
    split_payload_chunks,
)
from llm_council.providers.base import SubprocessResult
from llm_council.providers.claude_cli import ClaudeCliAdapter
from llm_council.providers.registry import MockProviderAdapter, ProviderRegistry


runner = CliRunner()


def test_clarification_parser_dedup_and_answer_builder() -> None:
    resp_a = """```json
    {
      "needs_clarification": true,
      "questions": [
        {
          "question": "Should this deployment target single-tenant local SQLite or multi-tenant Postgres?",
          "why_it_matters": "Changes storage schema and auth boundaries.",
          "default_assumption": "Single-tenant local SQLite",
          "suggested_options": ["Local SQLite", "Multi-tenant Postgres"]
        },
        {
          "question": "What is the hard p95 latency budget for synchronous API writes?",
          "why_it_matters": "Determines whether LLM calls can sit on the hot path.",
          "default_assumption": "50ms p95"
        }
      ]
    }
    ```"""
    resp_b = json.dumps(
        {
            "needs_clarification": True,
            "questions": [
                {
                    "question": "Target single-tenant local SQLite or multi-tenant Postgres deployment?",
                    "why_it_matters": "Determines storage engine, migrations, and isolation.",
                    "default_assumption": "Local SQLite",
                    "suggested_options": ["Local SQLite", "Managed Postgres"],
                }
            ],
        }
    )

    qs_a = parse_clarification_response(resp_a, seat_label="claude:opus@high#systems")
    qs_b = parse_clarification_response(resp_b, seat_label="codex:sol@high#security")
    assert len(qs_a) == 2
    assert len(qs_b) == 1

    # Plain prose or needs_clarification=false returns empty list (no false positives)
    assert parse_clarification_response('{"needs_clarification": false, "questions": []}', "seat-3") == []
    assert parse_clarification_response("NO_QUESTIONS", "seat-3") == []
    assert parse_clarification_response("Everything looks clear, here is my proposal.", "seat-3") == []

    consolidated = consolidate_questions(qs_a + qs_b, phase=ClarificationPhase.PRE_STAGE1)
    assert len(consolidated) == 2
    # Consensus question raised by both seats is ranked Q1
    assert consolidated[0].id == "Q1"
    assert len(consolidated[0].raised_by) == 2
    assert "Local SQLite" in consolidated[0].suggested_options
    assert "Managed Postgres" in consolidated[0].suggested_options
    assert consolidated[1].id == "Q2"

    # BLOCKING_QUESTIONS parser
    stage_txt = (
        "Strong design overall.\n\nFINAL RANKING:\n1. Proposal A\n2. Proposal B\n\n"
        "BLOCKING_QUESTIONS:\n```json\n"
        '[{"question": "Can subscription CLIs run unattended on Windows?", "why_it_matters": "Blocks runner security model."}]\n'
        "```"
    )
    blockers = parse_blocking_questions_from_text(stage_txt, seat_label="codex:sol@high#security")
    assert len(blockers) == 1
    assert "unattended" in blockers[0].question

    # Answer builder supports dict, defaults, and numbered text
    ans_dict = build_clarification_answers(consolidated, raw_answers={"Q1": "Local SQLite"}, use_defaults=True)
    assert ans_dict[0].answer == "Local SQLite"
    assert "50ms p95" in ans_dict[1].answer

    ans_lines = build_clarification_answers(consolidated, raw_answers="Q1: Postgres\nQ2: 100ms")
    assert ans_lines[0].answer == "Postgres"
    assert ans_lines[1].answer == "100ms"


async def test_pre_stage1_clarification_pause_and_resume_injects_answers(tmp_path: Path) -> None:
    cfg = CouncilConfig(runs_dir=str(tmp_path / "runs"))
    reg = ProviderRegistry(cfg)
    seen_stage1_prompts: list[str] = []
    seen_stage2_prompts: list[str] = []
    seen_chair_prompts: list[str] = []

    def make_responder(tag: str):
        def _respond(messages: Sequence[Message], model: str | None, effort: EffortLevel) -> str:
            sys_txt = messages[0].content
            usr_txt = messages[-1].content
            if "Pre-Deliberation Ambiguity Triage" in sys_txt:
                return json.dumps(
                    {
                        "needs_clarification": True,
                        "questions": [
                            {
                                "question": "Is this single-user local or multi-tenant cloud?",
                                "why_it_matters": "Sets auth and DB topology.",
                                "default_assumption": "Single-user local",
                                "suggested_options": ["Single-user local", "Multi-tenant cloud"],
                            }
                        ],
                    }
                )
            if "Stage 2 Blind Peer Review" in sys_txt:
                seen_stage2_prompts.append(usr_txt)
                return f"Peer review from {tag}.\n\nFINAL RANKING:\n1. Proposal A\n2. Proposal B"
            if "Chairman of the LLM Council" in sys_txt:
                seen_chair_prompts.append(usr_txt)
                return "## 1. High-Confidence Consensus\nSingle-user local SQLite locked."
            seen_stage1_prompts.append(usr_txt)
            return f"Stage 1 proposal from {tag} respecting clarifications."

        return _respond

    reg.register("claude", MockProviderAdapter(make_responder("claude")))
    reg.register("codex", MockProviderAdapter(make_responder("codex")))

    orchestrator = CouncilOrchestrator(cfg, registry=reg)
    req = CouncilRequest(
        prompt="Design a sync engine for Kiro.",
        mode=DeliberationMode.PEER_REVIEW,
        seats=[parse_seat_spec("claude:opus@high#systems"), parse_seat_spec("codex:sol@high#security")],
        chair="auto",
        cwd=str(tmp_path),
    )

    paused = await orchestrator.run(req)
    assert paused.status == RunStatus.NEEDS_CLARIFICATION
    assert paused.clarification_phase == ClarificationPhase.PRE_STAGE1
    assert len(paused.pending_questions) == 1
    assert paused.pending_questions[0].id == "Q1"
    assert len(paused.pending_questions[0].raised_by) == 2  # deduplicated across both seats!
    assert paused.stage_outputs == []
    assert paused.saved_json_path and Path(paused.saved_json_path).is_file()

    # Now resume with user's answer
    resume_req = CouncilRequest(
        prompt=req.prompt,
        resume_run_id=paused.run_id,
        clarification_answers=[
            ClarificationAnswer(
                question_id="Q1",
                question=paused.pending_questions[0].question,
                answer="Single-user local with WAL SQLite",
                phase=ClarificationPhase.PRE_STAGE1,
            )
        ],
        cwd=str(tmp_path),
    )
    completed = await orchestrator.run(resume_req)
    assert completed.status == RunStatus.COMPLETED
    assert completed.run_id == paused.run_id  # Updated in-place cleanly!
    assert completed.synthesis.ok
    assert len(completed.clarifications) == 1
    assert completed.clarification_rounds_completed == 1
    assert all("Single-user local with WAL SQLite" in p for p in seen_stage1_prompts)
    assert all("Single-user local with WAL SQLite" in p for p in seen_stage2_prompts)
    assert all("Single-user local with WAL SQLite" in p for p in seen_chair_prompts)


async def test_pre_synthesis_blocking_questions_checkpoint_skips_stage1_and_stage2(tmp_path: Path) -> None:
    cfg = CouncilConfig(runs_dir=str(tmp_path / "runs"))
    reg = ProviderRegistry(cfg)
    counts = {"triage": 0, "stage1": 0, "stage2": 0, "chair": 0}
    chair_seen: list[str] = []

    def make_responder(tag: str, emit_blocker: bool = False):
        def _respond(messages: Sequence[Message], model: str | None, effort: EffortLevel) -> str:
            sys_txt = messages[0].content
            usr_txt = messages[-1].content
            if "Pre-Deliberation Ambiguity Triage" in sys_txt:
                counts["triage"] += 1
                return '{"needs_clarification": false, "questions": []}'
            if "Stage 2 Blind Peer Review" in sys_txt:
                counts["stage2"] += 1
                extra = ""
                if emit_blocker:
                    extra = (
                        "\n\nBLOCKING_QUESTIONS:\n```json\n"
                        '[{"question": "May we drop runtime adaptive learning from Phase 1?", '
                        '"why_it_matters": "Directly alters an explicit requirement.", '
                        '"default_assumption": "Defer to Phase 2+"}]\n```'
                    )
                return f"Review by {tag}.\n\nFINAL RANKING:\n1. Proposal A\n2. Proposal B{extra}"
            if "Chairman of the LLM Council" in sys_txt:
                counts["chair"] += 1
                chair_seen.append(usr_txt)
                return "## 4. Final Actionable Verdict\nFinal decision using confirmed owner ruling."
            counts["stage1"] += 1
            return f"Proposal by {tag}."

        return _respond

    reg.register("claude", MockProviderAdapter(make_responder("claude", emit_blocker=True)))
    reg.register("codex", MockProviderAdapter(make_responder("codex", emit_blocker=False)))

    orchestrator = CouncilOrchestrator(cfg, registry=reg)
    req = CouncilRequest(
        prompt="Review Kiro RFC and lock Phase 1 scope.",
        mode=DeliberationMode.PEER_REVIEW,
        seats=[parse_seat_spec("claude:opus@high#systems"), parse_seat_spec("codex:sol@high#security")],
        cwd=str(tmp_path),
    )

    paused = await orchestrator.run(req)
    assert paused.status == RunStatus.NEEDS_CLARIFICATION
    assert paused.clarification_phase == ClarificationPhase.PRE_SYNTHESIS
    assert len(paused.pending_questions) == 1
    assert "adaptive learning" in paused.pending_questions[0].question
    assert len(paused.stage_outputs) == 4  # 2 Stage 1 + 2 Stage 2 checkpointed!
    assert len(paused.leaderboard) == 2
    assert counts == {"triage": 2, "stage1": 2, "stage2": 2, "chair": 0}

    # Resume -> MUST skip triage, Stage 1, and Stage 2 completely and run ONLY Chair synthesis!
    resumed = await orchestrator.run(
        CouncilRequest(
            prompt=req.prompt,
            resume_run_id=paused.run_id,
            clarification_answers=[
                ClarificationAnswer(
                    question_id="Q1",
                    question=paused.pending_questions[0].question,
                    answer="Yes, defer runtime adaptive learning to Phase 2+.",
                    phase=ClarificationPhase.PRE_SYNTHESIS,
                )
            ],
            cwd=str(tmp_path),
        )
    )
    assert resumed.status == RunStatus.COMPLETED
    assert resumed.synthesis.ok
    assert counts == {"triage": 2, "stage1": 2, "stage2": 2, "chair": 1}
    assert len(chair_seen) == 1
    assert "Yes, defer runtime adaptive learning to Phase 2+." in chair_seen[0]


async def test_interactive_callback_and_no_clarify_flag(tmp_path: Path) -> None:
    cfg = CouncilConfig(runs_dir=str(tmp_path / "runs"))
    reg = ProviderRegistry(cfg)
    triage_calls = 0

    def responder(messages: Sequence[Message], model: str | None, effort: EffortLevel) -> str:
        nonlocal triage_calls
        sys_txt = messages[0].content
        if "Pre-Deliberation Ambiguity Triage" in sys_txt:
            triage_calls += 1
            return json.dumps(
                {
                    "needs_clarification": True,
                    "questions": [{"question": "Target OS platforms?", "default_assumption": "Windows + Linux"}],
                }
            )
        if "Chairman of the LLM Council" in sys_txt:
            return f"Final synthesis saw: {messages[-1].content[:200]}"
        return "Quick proposal."

    reg.register("claude", MockProviderAdapter(responder))

    # 1. With interactive callback, completes in one call
    asked_phases: list[ClarificationPhase] = []

    def on_clarify(phase, questions):
        asked_phases.append(phase)
        return [
            ClarificationAnswer(question_id=q.id, question=q.question, answer="Windows 11 primary", phase=phase)
            for q in questions
        ]

    orch = CouncilOrchestrator(cfg, registry=reg, on_clarify=on_clarify)
    res = await orch.run(
        CouncilRequest(
            prompt="Build runner.",
            mode=DeliberationMode.QUICK,
            seats=[parse_seat_spec("claude")],
            save_run=False,
        )
    )
    assert res.status == RunStatus.COMPLETED
    assert asked_phases == [ClarificationPhase.PRE_STAGE1]
    assert triage_calls == 1
    assert res.clarifications[0].answer == "Windows 11 primary"

    # 2. With allow_questions=False, skips triage completely
    triage_calls = 0
    orch_no_q = CouncilOrchestrator(cfg, registry=reg)
    res2 = await orch_no_q.run(
        CouncilRequest(
            prompt="Build runner.",
            mode=DeliberationMode.QUICK,
            seats=[parse_seat_spec("claude")],
            allow_questions=False,
            save_run=False,
        )
    )
    assert res2.status == RunStatus.COMPLETED
    assert triage_calls == 0


async def test_mcp_and_cli_answer_roundtrip(tmp_path: Path, monkeypatch) -> None:
    cfg_path = tmp_path / "config.toml"
    cfg = CouncilConfig(
        default_preset="clarify-mock",
        runs_dir=str(tmp_path / "runs"),
        presets={
            "clarify-mock": PresetConfig(
                description="Clarify mock preset",
                mode=DeliberationMode.QUICK,
                effort=EffortLevel.LOW,
                seats=["mock:alpha@low#systems"],
                chair="mock:alpha@low",
            )
        },
    )
    save_user_config(cfg, path=cfg_path)
    monkeypatch.setenv("LLM_COUNCIL_CONFIG", str(cfg_path))

    # Patch MockProviderAdapter.generate to trigger Pre-Stage 1 clarification on triage prompts
    orig_generate = MockProviderAdapter.generate

    async def fake_generate(self, messages, model=None, effort=EffortLevel.HIGH, repo_access=RepoAccessMode.NONE, cwd=None, timeout_sec=None):
        if messages and "Pre-Deliberation Ambiguity Triage" in messages[0].content:
            return ProviderResponse(
                provider="mock",
                model=model or "mock-v1",
                effort=effort,
                content=json.dumps(
                    {
                        "needs_clarification": True,
                        "questions": [
                            {
                                "question": "Offline-first required?",
                                "why_it_matters": "Sets local storage rules.",
                                "default_assumption": "Yes, offline-first.",
                            }
                        ],
                    }
                ),
            )
        return await orig_generate(self, messages, model=model, effort=effort, repo_access=repo_access, cwd=cwd, timeout_sec=timeout_sec)

    monkeypatch.setattr(MockProviderAdapter, "generate", fake_generate)

    # 1. MCP roundtrip: council_deliberate -> NEEDS_CLARIFICATION -> council_answer -> COMPLETED
    paused_md = await mcp_mod.council_deliberate(prompt="Design local app", cwd=str(tmp_path))
    assert "needs_clarification" in paused_md
    assert "Offline-first required?" in paused_md
    assert "council_answer" in paused_md

    resumed_md = await mcp_mod.council_answer(
        run_id="latest",
        answers={"Q1": "Yes, strictly offline-first"},
        cwd=str(tmp_path),
    )
    assert "`completed`" in resumed_md
    assert "## Chairman Synthesis" in resumed_md
    assert "Yes, strictly offline-first" in resumed_md


def test_cli_answer_roundtrip(tmp_path: Path, monkeypatch) -> None:
    cfg_path = tmp_path / "config.toml"
    cfg = CouncilConfig(
        default_preset="clarify-mock",
        runs_dir=str(tmp_path / "runs"),
        presets={
            "clarify-mock": PresetConfig(
                description="Clarify mock preset",
                mode=DeliberationMode.QUICK,
                effort=EffortLevel.LOW,
                seats=["mock:alpha@low#systems"],
                chair="mock:alpha@low",
            )
        },
    )
    save_user_config(cfg, path=cfg_path)
    monkeypatch.setenv("LLM_COUNCIL_CONFIG", str(cfg_path))

    orig_generate = MockProviderAdapter.generate

    async def fake_generate(self, messages, model=None, effort=EffortLevel.HIGH, repo_access=RepoAccessMode.NONE, cwd=None, timeout_sec=None):
        if messages and "Pre-Deliberation Ambiguity Triage" in messages[0].content:
            return ProviderResponse(
                provider="mock",
                model=model or "mock-v1",
                effort=effort,
                content=json.dumps(
                    {
                        "needs_clarification": True,
                        "questions": [
                            {
                                "question": "Offline-first required?",
                                "why_it_matters": "Sets local storage rules.",
                                "default_assumption": "Yes, offline-first.",
                            }
                        ],
                    }
                ),
            )
        return await orig_generate(self, messages, model=model, effort=effort, repo_access=repo_access, cwd=cwd, timeout_sec=timeout_sec)

    monkeypatch.setattr(MockProviderAdapter, "generate", fake_generate)

    # CLI roundtrip: council ask --raw -> pauses -> council answer latest --use-defaults --raw -> completes
    res_ask = runner.invoke(app, ["ask", "Design CLI cache", "--raw"])
    assert res_ask.exit_code == 0, res_ask.output
    assert "Pending Clarifying Questions" in res_ask.stdout

    res_ans = runner.invoke(app, ["answer", "latest", "--use-defaults", "--raw"])
    assert res_ans.exit_code == 0, res_ans.output
    assert "## Chairman Synthesis" in res_ans.stdout
    assert "Accepted default assumption" in res_ans.stdout


def test_fair_water_filling_context_bundle_and_zero_truncation_for_large_specs(tmp_path: Path) -> None:
    # 1. Realistic Kiro-sized pair (115KB + 122KB = 237KB) fits in full under default 320KB budget!
    rfc = tmp_path / "kiro-rfc.md"
    debate = tmp_path / "kiro-debate.md"
    rfc.write_text("RFC_HEAD\n" + ("R" * 115_000) + "\nRFC_TAIL", encoding="utf-8")
    debate.write_text("DEBATE_HEAD\n" + ("D" * 122_000) + "\nDEBATE_TAIL", encoding="utf-8")

    full_res = build_context_bundle_with_meta(context_files=["kiro-rfc.md", "kiro-debate.md"], cwd=tmp_path)
    assert full_res.truncated is False
    assert full_res.warnings == []
    assert "RFC_TAIL" in full_res.content
    assert "DEBATE_TAIL" in full_res.content

    # 2. When total genuinely exceeds budget, water-filling gives BOTH large files equal fair share
    #    and preserves both HEAD and TAIL of each file + emits explicit warnings!
    capped_res = build_context_bundle_with_meta(
        context_files=["kiro-rfc.md", "kiro-debate.md"],
        cwd=tmp_path,
        max_total_chars=80_000,
    )
    assert capped_res.truncated is True
    assert len(capped_res.warnings) == 2
    assert "kiro-rfc.md" in capped_res.warnings[0]
    assert "kiro-debate.md" in capped_res.warnings[1]
    assert "RFC_HEAD" in capped_res.content and "RFC_TAIL" in capped_res.content
    assert "DEBATE_HEAD" in capped_res.content and "DEBATE_TAIL" in capped_res.content


def test_prompts_prioritize_all_proposals_before_context_and_fix_rebuttal_duplication() -> None:
    seat_a = SeatSpec(provider="antigravity", model="neon", effort=EffortLevel.HIGH, seat_id="seat-1")
    seat_b = SeatSpec(provider="codex", model="sol", effort=EffortLevel.HIGH, seat_id="seat-2")
    seat_c = SeatSpec(provider="claude", model="opus", effort=EffortLevel.HIGH, seat_id="seat-3")

    p_a = StageOutput(seat=seat_a, stage="stage1_proposal", anonymous_label="Proposal A", response=ProviderResponse(provider="antigravity", model="neon", effort=EffortLevel.HIGH, content="UNIQUE_BODY_A"))
    p_b = StageOutput(seat=seat_b, stage="stage1_proposal", anonymous_label="Proposal B", response=ProviderResponse(provider="codex", model="sol", effort=EffortLevel.HIGH, content="UNIQUE_BODY_B"))
    p_c = StageOutput(seat=seat_c, stage="stage1_proposal", anonymous_label="Proposal C", response=ProviderResponse(provider="claude", model="opus", effort=EffortLevel.HIGH, content="UNIQUE_BODY_C"))
    rt = StageOutput(seat=seat_c, stage="stage2_red_team", response=ProviderResponse(provider="claude", model="opus", effort=EffortLevel.HIGH, content="RED_TEAM_CRITIQUE_CONTENT"))
    big_context = "<context_file path='huge.md'>BIG_REF_CONTEXT</context_file>"

    # Peer Review, Red-Team, and Chair Synthesis MUST place all proposals BEFORE Reference Context
    for msgs in (
        build_peer_review_messages("Problem", DeliberationMode.RFC, [p_a, p_b, p_c], context_bundle=big_context),
        build_red_team_messages("Problem", [p_a, p_b, p_c], context_bundle=big_context),
        build_chair_synthesis_messages("Problem", DeliberationMode.RFC, [p_a, p_b, p_c], [rt], [], context_bundle=big_context),
    ):
        user_txt = msgs[-1].content
        assert "UNIQUE_BODY_A" in user_txt
        assert "UNIQUE_BODY_B" in user_txt
        assert "UNIQUE_BODY_C" in user_txt
        assert user_txt.index("UNIQUE_BODY_C") < user_txt.index("BIG_REF_CONTEXT")

    # Rebuttal MUST include context_bundle, include peers in full, and NOT duplicate own_proposal!
    reb_msgs = build_rebuttal_messages(
        prompt="Problem",
        own_proposal=p_a,
        all_proposals=[p_a, p_b, p_c],
        red_team_critiques=[rt],
        context_bundle=big_context,
    )
    reb_user = reb_msgs[-1].content
    assert reb_user.count("UNIQUE_BODY_A") == 1
    assert reb_user.count("UNIQUE_BODY_B") == 1
    assert reb_user.count("UNIQUE_BODY_C") == 1
    assert "RED_TEAM_CRITIQUE_CONTENT" in reb_user
    assert "BIG_REF_CONTEXT" in reb_user
    assert reb_user.index("UNIQUE_BODY_B") < reb_user.index("BIG_REF_CONTEXT")

    # Follow-up MUST preserve Stage 2 reviews and clarifications
    from llm_council.models import CouncilRunResult

    prior_run = CouncilRunResult(
        run_id="test-run-1",
        request=CouncilRequest(prompt="Original Q"),
        resolved_seats=[seat_a, seat_b, seat_c],
        resolved_chair=seat_a,
        stage_outputs=[p_a, p_b, p_c, rt],
        clarifications=[ClarificationAnswer(question_id="Q1", question="DB?", answer="SQLite")],
        synthesis=ProviderResponse(provider="antigravity", model="neon", effort=EffortLevel.HIGH, content="SYNTH_BODY"),
    )
    fu_msgs = build_followup_messages(prior_run, "Follow-up Q")
    fu_user = fu_msgs[-1].content
    assert "RED_TEAM_CRITIQUE_CONTENT" in fu_user
    assert "SQLite" in fu_user
    assert "UNIQUE_BODY_C" in fu_user


async def test_antigravity_stages_oversized_payload_into_chunks_with_add_dir(tmp_path: Path, monkeypatch) -> None:
    # Build a 220,000-char payload (> AGY_INLINE_CHAR_LIMIT of 140,000) with distinct end markers
    lines = [f"Line {i:05d}: " + ("X" * 90) for i in range(2200)]
    lines.append("PROPOSAL_C_FINAL_LINE_MARKER")
    big_user_prompt = "\n".join(lines)
    assert len(big_user_prompt) > AGY_INLINE_CHAR_LIMIT

    # Verify lossless chunking constraints
    chunks = split_payload_chunks(big_user_prompt)
    assert len(chunks) >= 6
    assert "".join(chunks) == big_user_prompt
    for ch in chunks:
        assert len(ch.encode("utf-8")) <= AGY_CHUNK_MAX_BYTES
        assert len(ch.splitlines()) <= AGY_CHUNK_MAX_LINES

    captured: dict[str, Any] = {}

    async def fake_run_cli(binary, args, stdin_text=None, cwd=None, timeout_sec=300.0, extra_env=None):
        captured["args"] = list(args)
        captured["stdin_text"] = stdin_text or ""
        captured["cwd"] = cwd
        # Inspect the staged files while TemporaryDirectory is still alive!
        add_dir_idx = args.index("--add-dir")
        staged_dir = Path(args[add_dir_idx + 1])
        staged_files = sorted(staged_dir.glob("council_input_*.md"))
        captured["staged_count"] = len(staged_files)
        captured["staged_combined"] = "".join(f.read_text(encoding="utf-8") for f in staged_files)
        ndjson = json.dumps({"event": "result", "result": {"status": "SUCCESS", "response": "Synthesized all 3 proposals."}})
        return SubprocessResult(returncode=0, stdout=ndjson, stderr="", latency_sec=0.2)

    adapter = AntigravityCliAdapter(ProviderSettings())
    monkeypatch.setattr(adapter, "_find_binary", lambda: "agy.exe")
    monkeypatch.setattr("llm_council.providers.antigravity_cli.run_cli_headless", fake_run_cli)

    resp = await adapter.generate(
        messages=[
            Message(role="system", content="You are the Chairman."),
            Message(role="user", content=big_user_prompt),
        ],
        model="neon",
        effort=EffortLevel.HIGH,
        repo_access=RepoAccessMode.READ_ONLY,
        cwd=tmp_path,
    )
    assert resp.ok
    assert resp.metadata["staged_input_files"] == captured["staged_count"]
    assert captured["staged_count"] >= 6
    assert captured["staged_combined"] == big_user_prompt
    assert "PROPOSAL_C_FINAL_LINE_MARKER" in captured["staged_combined"]
    assert len(captured["stdin_text"]) < 5_000  # Compact inline pointer message, never hits 195KB cliff!
    assert "--add-dir" in captured["args"]
    assert captured["cwd"] == str(tmp_path)  # Repo cwd preserved, zero files written to repo!


async def test_claude_adapter_folds_multiline_system_prompt_into_stdin(monkeypatch) -> None:
    captured: dict[str, Any] = {}

    async def fake_run_cli(binary, args, stdin_text=None, cwd=None, timeout_sec=300.0, extra_env=None):
        captured["args"] = list(args)
        captured["stdin_text"] = stdin_text or ""
        return SubprocessResult(returncode=0, stdout=json.dumps({"result": "ok"}), stderr="", latency_sec=0.1)

    adapter = ClaudeCliAdapter(ProviderSettings())
    monkeypatch.setattr(adapter, "_find_binary", lambda: r"C:\Users\Jack\AppData\Roaming\npm\claude.cmd")
    monkeypatch.setattr("llm_council.providers.claude_cli.run_cli_headless", fake_run_cli)

    resp = await adapter.generate(
        messages=[
            Message(role="system", content="Line 1\nLine 2 with & | > metachars"),
            Message(role="user", content="Analyze architecture"),
        ],
        model="opus",
        effort=EffortLevel.HIGH,
    )
    assert resp.ok
    assert "--append-system-prompt" not in captured["args"]
    assert "<system_instructions>" in captured["stdin_text"]
    assert "Line 2 with & | > metachars" in captured["stdin_text"]
