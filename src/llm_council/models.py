"""Core data models for LLM-Council requests, seats, rankings, and run transcripts."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field


class EffortLevel(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    XHIGH = "xhigh"
    MAX = "max"
    ULTRA = "ultra"


class DeliberationMode(str, Enum):
    PEER_REVIEW = "peer-review"
    DEBATE = "debate"
    RFC = "rfc"
    ASSESS = "assess"
    GATE = "gate"
    MOA = "moa"
    QUICK = "quick"


class RepoAccessMode(str, Enum):
    NONE = "none"
    READ_ONLY = "read-only"


class GateVerdict(str, Enum):
    APPROVE = "APPROVE"
    APPROVE_WITH_CHANGES = "APPROVE_WITH_CHANGES"
    BLOCK = "BLOCK"


class RunStatus(str, Enum):
    COMPLETED = "completed"
    NEEDS_CLARIFICATION = "needs_clarification"


class ClarificationPhase(str, Enum):
    PRE_STAGE1 = "pre_stage1"
    PRE_SYNTHESIS = "pre_synthesis"


class ClarificationQuestion(BaseModel):
    """A high-leverage clarifying question raised by one or more council seats."""

    id: str = Field(..., description="Short stable question ID (e.g. Q1, Q2)")
    question: str = Field(..., description="Concrete clarifying question to resolve ambiguity")
    why_it_matters: str = Field(default="", description="Decision or architectural fork affected by the answer")
    default_assumption: str = Field(default="", description="Assumption the council will use if left unanswered")
    suggested_options: list[str] = Field(default_factory=list, description="Optional concise answer choices")
    raised_by: list[str] = Field(default_factory=list, description="Seat labels that raised this question")
    phase: ClarificationPhase = Field(default=ClarificationPhase.PRE_STAGE1)


class ClarificationAnswer(BaseModel):
    """A user or agent answer to a council clarifying question."""

    question_id: str
    question: str
    answer: str
    phase: ClarificationPhase = Field(default=ClarificationPhase.PRE_STAGE1)


KNOWN_PROVIDERS = (
    "claude",
    "codex",
    "antigravity",
    "ollama",
    "openrouter",
    "groq",
    "cerebras",
    "mock",
)

DEFAULT_LENSES = (
    "systems",
    "security",
    "simplicity",
    "product",
    "reliability",
    "devil-advocate",
)


class SeatSpec(BaseModel):
    """Defines a single council member's provider, model, effort, and epistemic lens."""

    provider: str = Field(..., description="Provider ID (claude, codex, antigravity, ollama, openrouter, groq, cerebras)")
    model: str | None = Field(default=None, description="Optional provider-specific model name or alias")
    effort: EffortLevel = Field(default=EffortLevel.HIGH, description="Reasoning effort level")
    lens: str | None = Field(default=None, description="Optional specialist perspective lens")
    seat_id: str | None = Field(default=None, description="Unique seat identifier within a council run")
    timeout_sec: float = Field(default=300.0, ge=5.0, le=1800.0)

    def label(self) -> str:
        base = f"{self.provider}:{self.model}" if self.model else self.provider
        suffix = f"@{self.effort.value}"
        if self.lens:
            suffix += f"#{self.lens}"
        return f"{base}{suffix}"


def parse_seat_spec(raw: str, default_effort: EffortLevel = EffortLevel.HIGH) -> SeatSpec:
    """Parse compact seat specification: `provider[:model][@effort][#lens]`.

    Safely preserves colons inside model names such as `openrouter:deepseek/deepseek-r1:free@high#systems`
    or `ollama:qwen2.5-coder:14b@medium`.
    """
    spec = raw.strip()
    if not spec:
        raise ValueError("Empty seat specification.")

    lens: str | None = None
    if "#" in spec:
        spec, lens_part = spec.rsplit("#", 1)
        lens = lens_part.strip() or None

    effort = default_effort
    if "@" in spec:
        candidate_base, effort_part = spec.rsplit("@", 1)
        effort_clean = effort_part.strip().lower()
        try:
            effort = EffortLevel(effort_clean)
            spec = candidate_base
        except ValueError as exc:
            valid = ", ".join(e.value for e in EffortLevel)
            raise ValueError(f"Invalid effort '{effort_part}' in '{raw}'. Valid levels: {valid}") from exc

    if ":" in spec:
        provider_part, model_part = spec.split(":", 1)
        provider = provider_part.strip().lower()
        model = model_part.strip() or None
    else:
        provider = spec.strip().lower()
        model = None

    # Normalize common aliases
    alias_map = {
        "agy": "antigravity",
        "anthropic": "claude",
        "openai": "codex",
    }
    provider = alias_map.get(provider, provider)
    if provider not in KNOWN_PROVIDERS:
        valid_p = ", ".join(KNOWN_PROVIDERS[:-1])
        raise ValueError(f"Unknown provider '{provider}' in '{raw}'. Supported providers: {valid_p}")

    return SeatSpec(provider=provider, model=model, effort=effort, lens=lens)


def expand_seats(
    base_seats: list[SeatSpec],
    num_members: int | None = None,
    assign_diverse_lenses: bool = True,
) -> list[SeatSpec]:
    """Scale or slice `base_seats` to `num_members`, assigning unique `seat_id`s and diverse lenses when helpful."""
    if not base_seats:
        raise ValueError("At least one seat specification is required.")

    target_count = num_members if (num_members is not None and num_members > 0) else len(base_seats)
    expanded: list[SeatSpec] = []
    seen_provider_models: dict[tuple[str, str | None], int] = {}

    for idx in range(target_count):
        template = base_seats[idx % len(base_seats)]
        key = (template.provider, template.model)
        occurrence = seen_provider_models.get(key, 0)
        seen_provider_models[key] = occurrence + 1

        lens = template.lens
        if lens is None and (assign_diverse_lenses and (target_count > len(base_seats) or occurrence > 0)):
            lens = DEFAULT_LENSES[idx % len(DEFAULT_LENSES)]

        expanded.append(
            template.model_copy(
                update={
                    "seat_id": f"seat-{idx + 1}",
                    "lens": lens,
                }
            )
        )
    return expanded


class Message(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str


class ProviderResponse(BaseModel):
    provider: str
    model: str
    effort: EffortLevel
    content: str = ""
    latency_sec: float = 0.0
    ok: bool = True
    error: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class StageOutput(BaseModel):
    seat: SeatSpec
    stage: str
    anonymous_label: str | None = None
    response: ProviderResponse
    parsed_ranking: list[str] = Field(default_factory=list)
    gate_vote: GateVerdict | None = None


class RankedSeatScore(BaseModel):
    seat_id: str
    seat_label: str
    anonymous_label: str
    borda_points: float
    peer_only_borda_points: float
    average_rank: float
    peer_only_average_rank: float
    first_place_votes: int
    total_peer_votes: int


class GateSummary(BaseModel):
    overall_verdict: GateVerdict
    approve_count: int = 0
    approve_with_changes_count: int = 0
    block_count: int = 0
    blocking_seats: list[str] = Field(default_factory=list)


class CouncilRequest(BaseModel):
    prompt: str
    mode: DeliberationMode = DeliberationMode.PEER_REVIEW
    num_members: int | None = Field(default=None, ge=1, le=16)
    seats: list[SeatSpec] = Field(default_factory=list)
    chair: SeatSpec | Literal["auto"] = "auto"
    effort: EffortLevel = EffortLevel.HIGH
    repo_access: RepoAccessMode = RepoAccessMode.NONE
    context_files: list[str] = Field(default_factory=list)
    include_git_diff: bool = False
    staged_diff_only: bool = False
    cwd: str | None = None
    continue_run_id: str | None = None
    resume_run_id: str | None = None
    allow_questions: bool = True
    max_clarification_rounds: int = Field(default=2, ge=0, le=3)
    clarification_answers: list[ClarificationAnswer] = Field(default_factory=list)
    max_context_chars: int | None = Field(default=None, ge=10_000, le=2_000_000)
    moa_layers: int = Field(default=2, ge=1, le=4)
    max_concurrency: int = Field(default=5, ge=1, le=16)
    save_run: bool = True


class CouncilRunResult(BaseModel):
    run_id: str
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    status: RunStatus = RunStatus.COMPLETED
    request: CouncilRequest
    resolved_seats: list[SeatSpec]
    resolved_chair: SeatSpec
    stage_outputs: list[StageOutput] = Field(default_factory=list)
    leaderboard: list[RankedSeatScore] = Field(default_factory=list)
    consensus_score: float | None = Field(
        default=None,
        description="0.0 to 1.0 measure of ranking or gate agreement across peers",
    )
    early_stopped: bool = False
    gate_summary: GateSummary | None = None
    synthesis: ProviderResponse
    degraded_seats: list[str] = Field(default_factory=list)
    clarification_phase: ClarificationPhase | None = None
    pending_questions: list[ClarificationQuestion] = Field(default_factory=list)
    clarifications: list[ClarificationAnswer] = Field(default_factory=list)
    clarification_rounds_completed: int = 0
    context_warnings: list[str] = Field(default_factory=list)
    saved_markdown_path: str | None = None
    saved_json_path: str | None = None
