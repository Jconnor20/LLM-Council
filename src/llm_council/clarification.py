"""Clarifying question extraction, cross-seat deduplication, and Q&A formatting for LLM-Council."""

from __future__ import annotations

import json
import re
from typing import Any, Sequence

from llm_council.models import (
    ClarificationAnswer,
    ClarificationPhase,
    ClarificationQuestion,
)


_STOPWORDS = {
    "a",
    "an",
    "the",
    "is",
    "are",
    "was",
    "were",
    "be",
    "been",
    "being",
    "do",
    "does",
    "did",
    "should",
    "would",
    "could",
    "can",
    "will",
    "we",
    "you",
    "it",
    "this",
    "that",
    "these",
    "those",
    "for",
    "of",
    "to",
    "in",
    "on",
    "at",
    "by",
    "with",
    "from",
    "or",
    "and",
    "as",
    "if",
    "what",
    "which",
    "how",
    "when",
    "where",
    "there",
    "any",
    "need",
    "needs",
    "must",
    "use",
    "using",
}

_FENCED_JSON_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.IGNORECASE)
_BLOCKING_HEADER_RE = re.compile(r"(?:^|\n)#*\s*\**\s*BLOCKING_QUESTIONS\s*:?\s*\**\s*\n", re.IGNORECASE)
_NO_QUESTIONS_RE = re.compile(r"^\s*(?:NO[_\s-]?QUESTIONS|NONE|CLEAR)\b", re.IGNORECASE)


def _content_tokens(text: str) -> set[str]:
    words = re.findall(r"[a-z0-9]{2,}", text.lower())
    filtered = {w for w in words if w not in _STOPWORDS}
    return filtered or set(words)


def _question_similarity(a: str, b: str) -> float:
    ta = _content_tokens(a)
    tb = _content_tokens(b)
    if not ta or not tb:
        return 0.0
    inter = len(ta & tb)
    union = len(ta | tb)
    return inter / union if union else 0.0


def _try_parse_json_candidates(text: str) -> list[Any]:
    """Extract plausible JSON objects or arrays from fenced blocks or raw text."""
    candidates: list[Any] = []

    for match in _FENCED_JSON_RE.finditer(text):
        snippet = match.group(1).strip()
        if not snippet:
            continue
        try:
            candidates.append(json.loads(snippet))
        except json.JSONDecodeError:
            continue

    stripped = text.strip()
    if stripped.startswith(("{", "[")):
        try:
            candidates.append(json.loads(stripped))
        except json.JSONDecodeError:
            pass

    if not candidates:
        # Try finding outermost JSON object or array slice
        for open_ch, close_ch in (("{", "}"), ("[", "]")):
            start = stripped.find(open_ch)
            end = stripped.rfind(close_ch)
            if start != -1 and end > start:
                try:
                    candidates.append(json.loads(stripped[start : end + 1]))
                    break
                except json.JSONDecodeError:
                    continue

    return candidates


def _coerce_question_item(
    item: Any,
    seat_label: str,
    phase: ClarificationPhase,
) -> ClarificationQuestion | None:
    if isinstance(item, str):
        q_text = item.strip()
        if len(q_text) < 8:
            return None
        return ClarificationQuestion(
            id="",
            question=q_text,
            raised_by=[seat_label] if seat_label else [],
            phase=phase,
        )

    if not isinstance(item, dict):
        return None

    q_text = str(item.get("question") or item.get("text") or item.get("prompt") or "").strip()
    if len(q_text) < 8:
        return None

    why = str(item.get("why_it_matters") or item.get("reason") or item.get("impact") or "").strip()
    default_assump = str(item.get("default_assumption") or item.get("default") or "").strip()

    raw_opts = item.get("suggested_options") or item.get("options") or []
    options: list[str] = []
    if isinstance(raw_opts, list):
        for opt in raw_opts:
            opt_s = str(opt).strip()
            if opt_s and opt_s not in options:
                options.append(opt_s)

    return ClarificationQuestion(
        id="",
        question=q_text,
        why_it_matters=why,
        default_assumption=default_assump,
        suggested_options=options[:5],
        raised_by=[seat_label] if seat_label else [],
        phase=phase,
    )


def parse_clarification_response(
    text: str,
    seat_label: str,
    phase: ClarificationPhase = ClarificationPhase.PRE_STAGE1,
    max_per_seat: int = 3,
) -> list[ClarificationQuestion]:
    """Parse a seat's Pre-Stage 1 clarification triage output into structured questions.

    Biased against false positives: plain non-JSON prose without an explicit clarification JSON payload
    returns an empty list so clear prompts proceed smoothly without blocking.
    """
    if not text or not text.strip():
        return []
    if _NO_QUESTIONS_RE.match(text.strip()):
        return []

    parsed_items: list[ClarificationQuestion] = []
    for obj in _try_parse_json_candidates(text):
        if isinstance(obj, dict):
            needs = obj.get("needs_clarification")
            if needs is False:
                return []
            raw_qs = obj.get("questions")
            if isinstance(raw_qs, list):
                for entry in raw_qs:
                    coerced = _coerce_question_item(entry, seat_label=seat_label, phase=phase)
                    if coerced is not None:
                        parsed_items.append(coerced)
                if parsed_items or needs is True:
                    return parsed_items[:max_per_seat]
        elif isinstance(obj, list):
            for entry in obj:
                coerced = _coerce_question_item(entry, seat_label=seat_label, phase=phase)
                if coerced is not None:
                    parsed_items.append(coerced)
            if parsed_items:
                return parsed_items[:max_per_seat]

    return []


def parse_blocking_questions_from_text(
    text: str,
    seat_label: str,
    max_per_seat: int = 2,
) -> list[ClarificationQuestion]:
    """Extract optional `BLOCKING_QUESTIONS:` JSON payload emitted during Stage 1 or Stage 2."""
    if not text or "BLOCKING_QUESTIONS" not in text.upper():
        return []

    match = _BLOCKING_HEADER_RE.search(text)
    if not match:
        # Also allow inline `BLOCKING_QUESTIONS: [...]`
        idx = text.upper().find("BLOCKING_QUESTIONS")
        tail = text[idx + len("BLOCKING_QUESTIONS") :].lstrip(": \t\n")
    else:
        tail = text[match.end() :]

    if not tail.strip() or _NO_QUESTIONS_RE.match(tail.strip()):
        return []

    return parse_clarification_response(
        tail,
        seat_label=seat_label,
        phase=ClarificationPhase.PRE_SYNTHESIS,
        max_per_seat=max_per_seat,
    )


def consolidate_questions(
    raw_questions: Sequence[ClarificationQuestion],
    phase: ClarificationPhase,
    max_questions: int = 5,
    start_index: int = 1,
    similarity_threshold: float = 0.50,
) -> list[ClarificationQuestion]:
    """Deduplicate similar questions across seats, rank multi-seat consensus first, and assign Q1..Qn IDs."""
    merged: list[ClarificationQuestion] = []

    for q in raw_questions:
        matched_idx: int | None = None
        for idx, existing in enumerate(merged):
            if _question_similarity(existing.question, q.question) >= similarity_threshold:
                matched_idx = idx
                break

        if matched_idx is None:
            merged.append(q.model_copy(update={"phase": phase}))
            continue

        cur = merged[matched_idx]
        combined_seats = list(cur.raised_by)
        for s in q.raised_by:
            if s and s not in combined_seats:
                combined_seats.append(s)

        combined_opts = list(cur.suggested_options)
        for opt in q.suggested_options:
            if opt and opt not in combined_opts:
                combined_opts.append(opt)

        # Keep the richer explanation / default assumption
        why = cur.why_it_matters if len(cur.why_it_matters) >= len(q.why_it_matters) else q.why_it_matters
        default_a = cur.default_assumption or q.default_assumption
        merged[matched_idx] = cur.model_copy(
            update={
                "raised_by": combined_seats,
                "suggested_options": combined_opts[:5],
                "why_it_matters": why,
                "default_assumption": default_a,
            }
        )

    # Prioritize questions raised independently by multiple seats (strongest ambiguity signal)
    merged.sort(key=lambda item: (-len(item.raised_by), -int(bool(item.why_it_matters))))

    final: list[ClarificationQuestion] = []
    for offset, item in enumerate(merged[:max_questions]):
        qid = f"Q{start_index + offset}"
        final.append(item.model_copy(update={"id": qid, "phase": phase}))
    return final


def format_clarifications_block(answers: Sequence[ClarificationAnswer]) -> str:
    """Render confirmed clarification Q&A as a high-priority Markdown section for downstream prompts."""
    if not answers:
        return ""
    lines = [
        "The user/caller has answered the Council's clarifying questions. "
        "Treat these answers as authoritative requirements and constraints:"
    ]
    for ans in answers:
        lines.append(f"- **{ans.question_id}:** {ans.question}")
        lines.append(f"  - **Answer:** {ans.answer}")
    return "\n".join(lines)


def build_clarification_answers(
    questions: Sequence[ClarificationQuestion],
    raw_answers: dict[str, str] | str | None = None,
    use_defaults: bool = False,
) -> list[ClarificationAnswer]:
    """Convert structured dict, JSON string, free-form text, or defaults into `list[ClarificationAnswer]`."""
    answer_map: dict[str, str] = {}
    freeform_fallback: str = ""

    if isinstance(raw_answers, dict):
        answer_map = {str(k).strip().upper(): str(v).strip() for k, v in raw_answers.items() if str(v).strip()}
    elif isinstance(raw_answers, str) and raw_answers.strip():
        stripped = raw_answers.strip()
        parsed_json = None
        if stripped.startswith("{"):
            try:
                parsed_json = json.loads(stripped)
            except json.JSONDecodeError:
                parsed_json = None
        if isinstance(parsed_json, dict):
            answer_map = {str(k).strip().upper(): str(v).strip() for k, v in parsed_json.items() if str(v).strip()}
        else:
            # Parse lines like "Q1: ..." or "1. ..." if present, else store freeform response
            line_matches = re.findall(
                r"(?:^|\n)\s*(?:Q(\d+)\s*[:.)\-]?|(\d+)\s*[.):])\s*(.+?)(?=(?:\n\s*(?:Q\d+|\d+\s*[.):]))|\Z)",
                stripped,
                flags=re.IGNORECASE | re.DOTALL,
            )
            if line_matches:
                for q_num_a, q_num_b, ans_txt in line_matches:
                    num = q_num_a or q_num_b
                    if ans_txt.strip():
                        answer_map[f"Q{num}"] = ans_txt.strip()
            else:
                freeform_fallback = stripped

    resolved: list[ClarificationAnswer] = []
    for idx, q in enumerate(questions, 1):
        qid_upper = q.id.strip().upper()
        matched = (
            answer_map.get(qid_upper)
            or answer_map.get(str(idx))
            or answer_map.get(q.question.strip().upper())
            or ""
        )
        if not matched:
            if freeform_fallback and not use_defaults:
                matched = freeform_fallback
            elif q.default_assumption:
                matched = f"[Accepted default assumption] {q.default_assumption}"
            else:
                matched = "[No preference specified — use best engineering default]"

        resolved.append(
            ClarificationAnswer(
                question_id=q.id,
                question=q.question,
                answer=matched,
                phase=q.phase,
            )
        )
    return resolved
