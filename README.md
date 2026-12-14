# AI Globe — natural language → a place on a 3D globe

Type an idea in plain language ("a quiet medieval town near the sea") and a 3D
globe flies to a real place, with the reason shown on screen. A Python/FastAPI
backend turns the request into a **structured, validated target**; a real
geocoder resolves the coordinates; a CesiumJS frontend flies the camera there.

**Live:** https://13.61.74.181.sslip.io/ui/ · **API docs:** `/docs`

<p>
  <img alt="Python" src="https://img.shields.io/badge/Python-3.13-3776ab?logo=python&logoColor=white">
  <img alt="FastAPI" src="https://img.shields.io/badge/FastAPI-0.168-009688?logo=fastapi&logoColor=white">
  <img alt="LangGraph" src="https://img.shields.io/badge/LangGraph-stateful-1c3c3c">
  <img alt="Claude" src="https://img.shields.io/badge/Claude-Anthropic-d97757">
  <img alt="CesiumJS" src="https://img.shields.io/badge/CesiumJS-3D%20Tiles-48b">
  <img alt="tests" src="https://img.shields.io/badge/tests-pytest%20(offline)-0f9d6c">
</p>

## The core design idea: each component does what it is good at

The whole project turns on one decision — **do not ask the model for
coordinates.** LLMs hallucinate numbers, so instead:

- the **LLM (Claude)** interprets the intent and returns a *structured, validated*
  target (a place name + why it fits), never latitude/longitude;
- a **real geocoder (Nominatim)** resolves that name to coordinates;
- the **frontend (Cesium)** flies the camera and shows the reason.

The model reasons; deterministic code resolves, validates, and fails
predictably. That split is what makes the system testable and trustworthy.

## Architecture — ports and adapters (hexagonal)

Every external dependency sits behind a port, so each one has a real adapter and
a deterministic fake:

| Port (`app/.../base.py`) | Real adapter | Fake adapter (offline) |
|---|---|---|
| `LLMProvider` | Anthropic (Claude) | deterministic `FakeProvider` |
| `Retriever` | lexical + embeddings (sentence-transformers) | in-memory fixture |
| geocoder | Nominatim (OpenStreetMap) | canned coordinates |

A factory builds the adapters from environment settings
(`app/config.py`), so flipping `LLM_PROVIDER=fake` makes the entire app run
**offline, free and deterministic** — which is exactly how the test suite runs.

The chat flow is a **LangGraph** `StateGraph` — `retrieve → ground → generate`:
retrieve relevant places from the catalog (RAG), ground them into the system
prompt, then let the model answer. Only per-request data travels in the graph
state; dependencies are injected when the graph is compiled.

```
app/
├── main.py            FastAPI wiring: CORS, /health, routers, /ui static mount
├── config.py          settings from env (which provider/model/retriever)
├── api/
│   ├── chat.py        POST /chat   — grounded conversation
│   └── locate.py      POST /locate — natural language -> a place on the globe
├── llm/               LLMProvider port + Anthropic and fake adapters + factory
├── geo/               geocoder port + Nominatim and fake adapters + factory
├── rag/               retriever port, lexical + embedding retrievers, grounding
├── graph/chat_graph.py  the retrieve -> ground -> generate LangGraph
├── pricing.py         model price table + cost(usage) metering
└── schemas.py         Pydantic request/response contracts
web/                   CesiumJS 3D-globe frontend (served at /ui)
tests/                 pytest suite — runs entirely against the fakes
```

## Run it locally

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements-dev.txt

# Tests: offline, free, deterministic (they use the fakes, never the paid API):
.venv/bin/python -m pytest -q

# Live server, then open http://127.0.0.1:8000/ui/ :
cp .env.example .env            # add ANTHROPIC_API_KEY to talk to a real model
.venv/bin/uvicorn app.main:app --reload
```

Turn a sentence into a place:

```bash
curl -s http://127.0.0.1:8000/locate \
  -H 'content-type: application/json' \
  -d '{"query": "a quiet medieval town near the sea"}'
```

The semantic (embedding) retriever is optional and heavy (pulls `torch`); install
it only when you want it: `pip install -r requirements-embeddings.txt` and set
`RETRIEVER=embedding`. The default lexical retriever needs no model.

## Tests

The suite is **hermetic**: dependency injection swaps in the fake LLM, retriever
and geocoder, so tests are deterministic, run offline, and never spend a cent on
the Anthropic API. Coverage spans the chat graph, grounding, RAG (lexical and
embedding), the geocoder, the `/locate` endpoint and the Anthropic adapter
contract.

```bash
.venv/bin/python -m pytest -q
```

## Deployment

Running in production on **AWS EC2** (Amazon Linux): the FastAPI app behind
**nginx** as a reverse proxy, managed by **systemd**, with **HTTPS** via a
Let's Encrypt certificate (auto-renewing). A **Render blueprint**
(`render.yaml`) is also included for a one-click alternative — it uses the
lexical retriever on purpose (the embedding model's `torch` does not fit a free
instance) and injects secrets through Render's own UI rather than the repo.

## Notes

- Secrets (`ANTHROPIC_API_KEY`, the Cesium ion token) stay out of the repo —
  `.env` and `web/config.js` are gitignored and provided per environment.
- Cost metering (`pricing.py`) records input/output tokens and dollar cost per
  call, so real usage is observable rather than guessed.
