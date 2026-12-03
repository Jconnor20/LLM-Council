---
name: council
description: >-
  Convene the multi-LLM Council (Claude, Codex, Antigravity, Ollama, OpenRouter :free, Groq, Cerebras)
  to solve hard engineering problems, design product/system architectures (RFC/ADR), benchmark trade-offs,
  run adversarial red-team debates, or execute pre-implementation Decision Gates on plans and diffs.
  Activate when the user invokes /council or asks to consult, debate, or review with the LLM Council.
---

# LLM Council (`/council`)

Use the **LLM Council** to harness diverse frontier subscriptions (`claude`, `codex`, `antigravity`) alongside free/local models (`ollama`, `openrouter`, `groq`, `cerebras`) using blind peer review, self-vote-excluded Borda ranking, and clash-preserving synthesis.

## Preferred Invocation: MCP Tools (`llm-council`)

Whenever the `llm-council` MCP server tools are available, call them directly:

1. **`council_deliberate`** — Primary deliberation tool:
   - `prompt`: Problem statement, constraints, and goals.
   - `mode`: `"peer-review"` (default), `"rfc"` (ADR + Mermaid diagrams), `"assess"` (trade-off matrix), `"debate"` (adversarial red-team), `"moa"` (Mixture-of-Agents refinement), `"gate"`, or `"quick"`.
   - `num_members`: Seat count (`1..16`).
   - `models`: Optional comma-separated seat specs `provider[:model][@effort][#lens]`, e.g. `"claude:opus@high#systems,codex@high#security,antigravity@high#simplicity"`.
   - `effort`: `"low"`, `"medium"`, `"high"`, or `"max"`.
   - `chair`: `"auto"` (#1 peer-ranked seat) or explicit seat spec.
   - `preset`: `"flagship"`, `"architecture-rfc"`, `"plan-gate"`, `"red-team"`, `"hybrid-saver"`, or `"free-moa"`.
   - `context_files`: Optional file paths/globs to bundle into shared context.
   - `repo_access`: `"none"` (default) or `"read-only"`.
   - `allow_questions`: `true` (default) — lets the Council pause before Stage 1 or before final synthesis to ask clarifying questions when material ambiguities exist (auto-skips if clear); pass `false` to bypass.
   - `cwd`: Current workspace root path.

2. **`council_answer`** — Resume a paused `needs_clarification` run from its checkpoint without re-running completed stages:
   - `run_id`: Paused `run_id` (or `"latest"`).
   - `answers`: Dict mapping `{"Q1": "...", "Q2": "..."}` (answer repo-factual questions from context and ask the user for product/scope decisions).
   - `use_defaults`: `true` to accept the Council's default assumptions and proceed immediately.

3. **`council_gate`** — Pre-implementation Quality Gate (`APPROVE` | `APPROVE_WITH_CHANGES` | `BLOCK`) on plans or diffs.
4. **`council_followup`** & **`council_read_run`** — Continue questioning a completed run (`run_id="latest"`) or inspect raw individual proposals.
5. **`council_status`** & **`council_list_models`** — Check active subscription CLIs, live model slugs, local Ollama models, and presets.
6. **`council_save_preset`** & **`council_delete_preset`** — Add, edit, set default, or remove Council presets.

## CLI Fallback

```bash
council ask "<problem>" --mode rfc --members 4 --effort high
council ask "<problem>" --no-clarify
council answer latest
council gate implementation_plan.md
council doctor
```
