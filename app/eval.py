"""Lightweight inline evaluation hooks.

These run synchronously in the request path and attach pass/fail-style
signals to the trace as span attributes, per the article's "Evaluation Hooks
Inside Traces" pattern. They are intentionally cheap heuristics, not a
model-graded judge — swap in an async LLM-judge span (`llm.eval`) if you need
higher-fidelity quality scoring without touching the call site shape.
"""

from __future__ import annotations

from dataclasses import dataclass

_REFUSAL_MARKERS = (
    "i don't know",
    "i do not know",
    "insufficient",
    "cannot answer",
    "can't answer",
    "not enough information",
)


@dataclass(frozen=True)
class EvalResult:
    passed: bool
    relevance_score: float
    refusal_detected: bool
    empty_response: bool


def evaluate_response(response_text: str, documents_used: int) -> EvalResult:
    normalized = response_text.strip().lower()
    empty = len(normalized) == 0
    refusal = any(marker in normalized for marker in _REFUSAL_MARKERS)

    # Cheap proxy for "did retrieval give the model anything to work with":
    # scales down when few or no documents were retrieved.
    relevance_score = min(1.0, documents_used / 3) if not empty else 0.0

    passed = not empty and not refusal

    return EvalResult(
        passed=passed,
        relevance_score=relevance_score,
        refusal_detected=refusal,
        empty_response=empty,
    )
