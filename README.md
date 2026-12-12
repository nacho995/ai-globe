# chatbot-ia

A chatbot built from scratch to learn **applied AI engineering** end to end: a
Python/FastAPI backend that talks to a large language model, growing one
milestone at a time from a single chat turn to a retrieval-augmented, tool-using
agent with evaluations and cost observability.

The project is built behind a **provider port** (`app/llm/base.py`): the app
depends on an abstract `LLMProvider`, and a concrete adapter sits behind it. It
ships with a deterministic, offline `FakeProvider` so everything runs and tests
for free; a real Anthropic adapter drops in behind the same port later.

## Milestones

| # | What it adds | AI concept |
|---|---|---|
| **M0** | One real chat turn (`POST /chat`) + token/cost metering | LLM APIs, roles, tokens, cost |
| M1 | Streaming + conversation memory | SSE, context window, history, latency |
| M2 | A system prompt / persona per use | prompt engineering, structured output |
| M3 | RAG over your documents (pgvector) | embeddings, chunking, retrieval, grounding |
| M4 | Tool calling | agents, function calling, ReAct |
| M5 | Automatic quality evaluation | evals, LLM-as-judge |
| M6 | Real latency + cost observability | LLMOps |

M0 is done.

## Run it

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements-dev.txt

# Tests (offline, free, deterministic):
.venv/bin/python -m pytest -q

# Live server, then open http://127.0.0.1:8000/docs :
.venv/bin/uvicorn app.main:app --reload
```

Try a turn:

```bash
curl -s http://127.0.0.1:8000/chat \
  -H 'content-type: application/json' \
  -d '{"message": "hola"}'
```

## Layout

```
app/
├── main.py          FastAPI wiring (CORS, /health, router)
├── config.py        settings from env (which provider, which model)
├── schemas.py       HTTP request/response contracts
├── pricing.py       model price table + cost(usage)
└── llm/
    ├── base.py      the LLMProvider port + domain types
    ├── fake.py      deterministic offline adapter
    └── factory.py   picks the adapter from settings
tests/               pytest suite against the fake
```
