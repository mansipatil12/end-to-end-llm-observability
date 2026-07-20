# LLM Observability Demo (FastAPI + OpenTelemetry)

A working, code-first implementation of end-to-end LLM observability for a
retrieval-augmented generation (RAG) endpoint. One user request produces one
trace; each stage of the pipeline (retrieval, prompt build, model call,
evaluation, post-processing) is its own child span with semantic attributes
for cost, latency, and quality analysis.

```
http.request
 ├── rag.retrieval        (documents retrieved, top_k)
 ├── llm.call             (model, tokens, cost, prompt/response hashes)
 ├── llm.eval             (pass/fail, relevance score, refusal detection)
 └── llm.postprocess      (response shaping)
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# edit .env and set ANTHROPIC_API_KEY
```

## Run

```bash
uvicorn app.main:app --reload
```

By default (`OTEL_EXPORTER=console`) spans print to stdout as each request
completes — no extra infrastructure needed to see tracing working.

```bash
curl -s -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "What is OpenTelemetry?"}' | jq
```

## Viewing traces in Jaeger instead of the console

```bash
docker compose up -d       # starts Jaeger with the OTLP HTTP receiver on :4318
```

Then in `.env`:

```
OTEL_EXPORTER=otlp
OTEL_EXPORTER_OTLP_ENDPOINT=http://localhost:4318/v1/traces
```

Restart uvicorn, send a few requests, and open http://localhost:16686 —
search for the `llm-observability-demo` service to see the full span tree,
including `llm.usage.*`, `llm.cost_estimated_usd`, and `llm.eval.*`
attributes on each trace.

## Project layout

| File | Responsibility |
|---|---|
| `app/config.py` | Settings loaded from `.env` |
| `app/telemetry.py` | TracerProvider, Resource, exporter selection |
| `app/rag.py` | Retrieval (mock vector search) + prompt construction |
| `app/llm.py` | Anthropic API call, wrapped to return usage/model metadata |
| `app/eval.py` | Inline evaluation hooks (refusal detection, relevance proxy) |
| `app/main.py` | FastAPI route wiring the span hierarchy together |

## Notes

- Prompts and responses are **hashed**, not stored raw, as span attributes —
  this lets you correlate repeated inputs/outputs across traces without
  putting potentially sensitive content into your tracing backend.
- Swap `app/rag.py`'s in-memory corpus for a real vector DB client; the span
  shape (`rag.retrieval` with `rag.documents_returned`) doesn't need to change.
- Swap the console exporter for OTLP to point at Jaeger, Grafana Tempo, or an
  LLM-specific platform like Arize Phoenix — instrumentation code is
  vendor-neutral and doesn't change.
- Cost estimation in `.env` uses placeholder per-token rates — replace with
  your model's published pricing.
