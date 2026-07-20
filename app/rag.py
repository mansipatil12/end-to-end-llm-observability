"""Retrieval and prompt-construction stages of the RAG pipeline.

Kept separate from the LLM call so each stage can be traced, tuned, and
debugged independently: if a response is bad, the trace tells you whether
retrieval returned weak context or the model mishandled good context.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass


@dataclass(frozen=True)
class Document:
    id: str
    text: str
    score: float


# Toy in-memory corpus standing in for a vector database. Swap
# retrieve_documents() for a real vector-store client without touching
# anything downstream — the span shape stays the same.
_CORPUS: list[Document] = [
    Document("doc-1", "FastAPI is a modern, high-performance Python web framework built on Starlette and Pydantic.", 0.0),
    Document("doc-2", "OpenTelemetry is a vendor-neutral standard for producing traces, metrics, and logs.", 0.0),
    Document("doc-3", "LLM observability requires tracing prompts, retrieved context, token usage, and model configuration.", 0.0),
    Document("doc-4", "Retrieval-augmented generation grounds model responses in retrieved documents to reduce hallucination.", 0.0),
    Document("doc-5", "Span attributes are key-value metadata attached to a unit of work within a distributed trace.", 0.0),
]


async def retrieve_documents(query: str, top_k: int = 3) -> list[Document]:
    """Simulate a vector-search lookup: naive keyword overlap scoring."""
    await asyncio.sleep(0.02)  # simulate I/O latency
    terms = set(query.lower().split())

    scored = [
        Document(d.id, d.text, score=len(terms & set(d.text.lower().split())))
        for d in _CORPUS
    ]
    scored.sort(key=lambda d: d.score, reverse=True)
    return scored[:top_k]


def build_prompt(query: str, documents: list[Document]) -> str:
    """Assemble the final prompt from retrieved context and the user query."""
    context = "\n".join(f"- {d.text}" for d in documents)
    return (
        "You are a concise assistant. Answer the question using only the "
        "context below. If the context is insufficient, say so.\n\n"
        f"Context:\n{context}\n\n"
        f"Question:\n{query}"
    )
