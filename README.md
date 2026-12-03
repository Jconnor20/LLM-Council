# LLM-Council

Multi-model deliberation engine orchestrating your **existing AI subscriptions** (**Claude Code**, **OpenAI Codex**, **Google Antigravity**) alongside **free & local LLMs** (**Ollama**, **OpenRouter `:free`**, **Groq**, **Cerebras**) from both the **CLI** and directly inside **Claude, Antigravity, and Codex** via **MCP + `/council` skills**.

---

## Key Capabilities

- **Zero Extra API Spend on Subscriptions:** Drives official local CLIs (`claude -p`, `codex exec`, `agy -p`) safely over UTF-8 `stdin` with strict read-only guards and nested-session environment sanitization.
- **Free & Local Model Adapters:** Native async OpenAI-compatible support for local **Ollama**, **OpenRouter `:free`** models (with automatic 429 retry/backoff), **Groq**, and **Cerebras**.
- **Full Seat, Lens & Effort Control:** Configure `--members N`, exact models (via full model slugs or family shorthands), per-seat reasoning effort (`low | medium | high | xhigh | max | ultra`), and epistemic lenses (`#systems`, `#security`, `#simplicity`, `#product`, `#reliability`, `#devil-advocate`):
  ```text
  claude:opus@max#systems,codex:astra@xhigh#security,antigravity:neon@xhigh#product,openrouter:deepseek/deepseek-r1:free@high#simplicity
  ```
- **7 Deliberation Topologies:**
  - `peer-review` *(default)*: Independent Stage 1 proposals $\rightarrow$ Blind anonymized Stage 2 critique + **self-vote-excluded Borda ranking** $\rightarrow$ 4-part clash-preserving Chairman synthesis.
  - `rfc`: Produces a complete **Architecture Decision Record (ADR) / Product RFC** with Mermaid diagrams, failure modes, and trade-off matrices.
  - `assess`: Weighted head-to-head technology/architecture benchmarking.
  - `gate`: Pre-implementation **Decision Gate** (`APPROVE` | `APPROVE_WITH_CHANGES` | `BLOCK`) for `implementation_plan.md` files or `--git-diff`.
  - `debate`: Adversarial Red-Team / Devil's Advocate critique + proposer rebuttals (with automatic early-stopping when consensus $\ge 0.90$ to save subscription quota).
  - `moa`: Multi-layer **Mixture-of-Agents** iterative refinement—ideal for boosting 100% free/local model councils.
  - `quick`: Single-round parallel panel + Chair synthesis for low quota usage.
- **Two-Stage Clarifying Questions (Auto-Skip When Clear):** Enabled by default (`--clarify` / `allow_questions=True`; bypass with `--no-clarify`). Before Stage 1, a fast `low`-effort triage pass checks for material ambiguities across seats, deduplicates questions, and auto-skips if the prompt is already clear. Seats can also escalate critical `BLOCKING_QUESTIONS:` before Stage 3 Chair synthesis with full checkpointing so Stage 1 & Stage 2 are never re-run on resume (`council answer <run_id>` or MCP `council_answer`).
- **Full-Context Fidelity & Anti-Truncation Guarantees:** All council members receive every sibling proposal and critique in full before bulky reference files; debate rebuttals include workspace context without duplicating the author's own proposal; multi-file `--context` bundles use fair water-filling allocation (`320,000` char default) with explicit truncation warnings; and oversized Antigravity (`agy`) payloads (`>140 KB`) are automatically staged into `<=36 KB` chunk files mounted via `--add-dir` so no council member's response is ever silently cut off.
- **Dynamic Auto-Chair (`--chair auto`):** Automatically promotes the #1 peer-ranked council member from Stage 2 to synthesize the final verdict (or pin a specific Chair like `--chair claude:opus@max`).
- **Session Follow-Ups (`--continue`):** Interrogate a completed deliberation (`council ask --continue latest "Drill deeper into Proposal B's storage engine"`) with full Stage 1, Stage 2, and clarification history without re-running Stage 1.

---

## Epistemic Lenses

Attach a lens to any seat with `#<lens>` (e.g. `claude:opus@high#systems`) to steer how that council member frames proposals, critiques peers in Stage 2, writes rebuttals, and refines MoA layers:

| Lens | Persona | What It Focuses On |
| :--- | :--- | :--- |
| `#systems` | **Principal Systems & Distributed Architecture** | Data flow, state ownership, concurrency, throughput/latency bounds, clean module boundaries, and long-term evolvability. |
| `#security` | **Principal Security & Resilience** | Trust boundaries, authn/authz, injection and abuse vectors, blast-radius containment, data integrity, and worst-case failure modes. |
| `#simplicity` | **Staff Pragmatic Simplifier** | Challenging accidental complexity, premature abstraction, and over-engineering; championing the simplest design that meets the hard constraints. |
| `#product` | **Product Architect & Developer Experience (DX)** | User and developer ergonomics, API clarity, time-to-value, extensibility, and real-world adoption friction. |
| `#reliability` | **Production SRE & Operations** | Observability, debuggability, idempotency, backpressure, graceful degradation, migration safety, and day-2 operational cost. |
| `#devil-advocate` | **Adversarial Red-Team / Devil's Advocate** | Stress-testing prevailing assumptions and exposing hidden coupling, edge cases, scaling cliffs, and subtle flaws others overlook. In `debate` mode, seats with a `devil` lens are automatically selected as the Stage 2 Red-Team critics. |

- **Custom Lenses:** Any custom `#<name>` tag (e.g. `#cost`, `#compliance`, `#ml-infra`) is accepted and instructs that seat to adopt that specialized perspective throughout its analysis.
- **No Lens / Auto-Diversity:** Unlabeled single seats default to an independent, first-principles technical analysis. When `--members N` expands beyond the listed models (or repeats the same model), unlabeled seats automatically cycle through the 6 built-in lenses to prevent groupthink.

---

## Installation

```powershell
# Install dependencies in repo virtualenv
uv sync --extra dev

# Optional: Install `council` and `council-mcp` globally on your PATH
uv tool install -e .
```

Check detected CLIs, live available models, local Ollama models, and API keys:

```powershell
uv run council doctor
uv run council models
```

---

## CLI Usage

```powershell
# 1. Architecture RFC with 4 specific members and high/xhigh effort
council ask "Design a local-first sync engine for collaborative markdown docs" `
  --mode rfc `
  --members 4 `
  --models "claude:opus@high#systems,codex:astra@xhigh#security,antigravity:neon@xhigh#product,openrouter:deepseek/deepseek-r1:free@high#simplicity" `
  --chair auto

# 2. Run using a built-in preset (flagship, architecture-rfc, plan-gate, red-team, hybrid-saver, free-moa)
council ask "Compare Postgres + pgmq vs NATS JetStream for 10k jobs/sec" --preset flagship --mode assess

# 3. Pre-implementation Decision Gate on a plan file or git diff
council gate implementation_plan.md
council gate --git-diff --strict

# 4. Follow up on the latest run
council ask --continue latest "How should we handle schema migrations in the recommended design?"

# 5. Add, edit, set default, or delete presets (global or --local to repo)
council preset list
council preset save deep-6 `
  --models "claude:opus@max#systems,codex:astra@xhigh#security,antigravity:neon@xhigh#product" `
  --mode rfc `
  --chair "claude:opus@max" `
  --description "Max-rigor 3-subscription architecture council" `
  --set-default
council preset save deep-6 --chair auto   # Partial edit of just the Chair!
council preset edit deep-6                # Interactive step-by-step editor
council preset use flagship               # Switch active default preset
council preset delete deep-6              # Delete custom preset (or reset built-in override)

# 6. Browse past runs
council runs
council show latest --proposals
```

---

## Using Inside Claude, Antigravity, and Codex

Register the `llm-council` MCP server and `/council` skill across all three apps in one command:

```powershell
# Preview changes first
council install-integrations --dry-run

# Apply MCP + /council skill registrations (creates .bak backups of existing configs)
council install-integrations
```

Once installed, inside **Antigravity**, **Claude Code**, or **Codex**, simply type `/council` or ask:
> *"Convene a 4-member council at high effort in RFC mode to review our event bus architecture."*
