"""FastAPI application: one HTTP request -> one trace.

Span hierarchy per request:

    http.request                 (FastAPI auto-instrumentation, root span)
     |- rag.retrieval             vector-search stand-in
     |- llm.call                  prompt build + model invocation + usage/cost
     |   |- llm.prompt.build      (event on llm.call)
     |- llm.eval                  inline quality signals
     `- llm.postprocess           response shaping

Run: uvicorn app.main:app --reload
"""

from __future__ import annotations

import hashlib
import logging
import time

from fastapi import FastAPI
from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
from opentelemetry.trace import Status, StatusCode
from pydantic import BaseModel, Field

from app.config import settings
from app.eval import evaluate_response
from app.llm import call_llm
from app.rag import build_prompt, retrieve_documents
from app.telemetry import configure_telemetry, get_tracer

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Telemetry must be wired up before FastAPIInstrumentor patches the app,
# and before any route creates a span.
configure_telemetry()
tracer = get_tracer()

app = FastAPI(title="LLM Observability Demo")
FastAPIInstrumentor.instrument_app(app)


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, description="The user's question")
    top_k: int = Field(3, ge=1, le=10, description="Documents to retrieve")


class QueryResponse(BaseModel):
    answer: str
    model: str
    documents_used: int
    usage: dict
    eval: dict


def _hash(text: str) -> str:
    """Hash prompt/response text instead of storing it raw in span attributes."""
    return hashlib.sha256(text.encode()).hexdigest()


@app.post("/query", response_model=QueryResponse)
async def rag_query(payload: QueryRequest) -> QueryResponse:
    # FastAPI's auto-instrumentation already opened the root `http.request`-
    # equivalent span for this request; every span below attaches to it via
    # the ambient OTel context, giving one trace per user request.

    # --- Retrieval phase ---------------------------------------------
    with tracer.start_as_current_span("rag.retrieval") as retrieval_span:
        retrieval_span.set_attribute("rag.top_k", payload.top_k)
        documents = await retrieve_documents(payload.query, top_k=payload.top_k)
        retrieval_span.set_attribute("rag.documents_returned", len(documents))
        retrieval_span.set_attribute(
            "rag.document_ids", [d.id for d in documents]
        )

    # --- LLM invocation phase -----------------------------------------
    with tracer.start_as_current_span("llm.call") as llm_span:
        llm_span.set_attribute("llm.provider", "anthropic")
        llm_span.set_attribute("llm.model", settings.llm_model)
        llm_span.set_attribute("llm.max_tokens", settings.llm_max_tokens)
        llm_span.set_attribute("llm.prompt_template_id", "rag_v1")

        prompt = build_prompt(payload.query, documents)
        llm_span.set_attribute("llm.prompt_hash", _hash(prompt))
        llm_span.set_attribute("llm.prompt_length", len(prompt))
        llm_span.add_event("llm.prompt.build", {"length": len(prompt)})

        start = time.perf_counter()
        try:
            result = await call_llm(prompt)
        except Exception as exc:  # noqa: BLE001 - re-raised after recording
            llm_span.record_exception(exc)
            llm_span.set_status(Status(StatusCode.ERROR, str(exc)))
            raise
        latency_ms = (time.perf_counter() - start) * 1000

        llm_span.set_attribute("llm.latency_ms", latency_ms)
        llm_span.set_attribute("llm.stop_reason", result.stop_reason or "unknown")
        llm_span.set_attribute("llm.response_hash", _hash(result.text))

        llm_span.set_attribute("llm.usage.prompt_tokens", result.prompt_tokens)
        llm_span.set_attribute("llm.usage.completion_tokens", result.completion_tokens)
        llm_span.set_attribute("llm.usage.total_tokens", result.total_tokens)

        estimated_cost = (
            result.prompt_tokens * settings.llm_prompt_cost_per_token
            + result.completion_tokens * settings.llm_completion_cost_per_token
        )
        llm_span.set_attribute("llm.cost_estimated_usd", estimated_cost)

    # --- Evaluation phase -----------------------------------------------
    with tracer.start_as_current_span("llm.eval") as eval_span:
        eval_result = evaluate_response(result.text, documents_used=len(documents))
        eval_span.set_attribute("llm.eval.passed", eval_result.passed)
        eval_span.set_attribute("llm.eval.relevance_score", eval_result.relevance_score)
        eval_span.set_attribute("llm.eval.refusal_detected", eval_result.refusal_detected)
        eval_span.set_attribute("llm.eval.empty_response", eval_result.empty_response)

    # --- Post-processing phase ------------------------------------------
    with tracer.start_as_current_span("llm.postprocess") as post_span:
        answer = result.text.strip()
        post_span.set_attribute("llm.summary_length", len(answer))

    return QueryResponse(
        answer=answer,
        model=result.model,
        documents_used=len(documents),
        usage={
            "prompt_tokens": result.prompt_tokens,
            "completion_tokens": result.completion_tokens,
            "total_tokens": result.total_tokens,
            "estimated_cost_usd": round(estimated_cost, 8),
        },
        eval={
            "passed": eval_result.passed,
            "relevance_score": eval_result.relevance_score,
            "refusal_detected": eval_result.refusal_detected,
        },
    )


@app.get("/health")
async def health() -> dict:
    return {"status": "ok"}
