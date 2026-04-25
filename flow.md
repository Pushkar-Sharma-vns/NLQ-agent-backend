# NLQ Agent — Multi-Agentic Architecture & Flow

## Overview

Natural Language Query (NLQ) pipeline that converts plain English questions into MongoDB aggregation pipelines, executes them against Atlas, and returns a structured response with chart configuration ready for the frontend.

```
User Question
     │
     ▼
┌─────────────────────────────────────────────────────────┐
│  POST /process_query  (RAG/query_pinecone.py)           │
└─────────────────────────────────────────────────────────┘
     │
     ▼
┌─────────────────────────────────────────────────────────┐
│  Step 1 — Two-Pass Hybrid RAG  (main.py → _rag_search)  │
│                                                         │
│  [BM25 sparse]  ──┐                                     │
│                   ├── parallel ──▶ hybrid vector         │
│  [Azure dense]  ──┘                                     │
│                                                         │
│  Pinecone Pass 1 (DDL)  ──┐                             │
│                            ├── parallel ──▶ merge        │
│  Pinecone Pass 2 (Doc)  ──┘                             │
└─────────────────────────────────────────────────────────┘
     │  10 results (3 DDL schemas + 7 doc guidance)
     ▼
┌─────────────────────────────────────────────────────────┐
│  Step 2 — Context + MQL Agent  (agents/context_agent.py)│
│  Single LLM call (Gemini) — outputs:                    │
│    • primary_collection, field_logic, guidance           │
│    • collection, pipeline (ready to execute)            │
└─────────────────────────────────────────────────────────┘
     │  MongoDB aggregation pipeline
     ▼
┌─────────────────────────────────────────────────────────┐
│  Step 3 — MongoDB Executor  (database/mongo_client.py)  │
│                                                         │
│  OperationFailure (bad pipeline)?                       │
│    └──▶ Self-Correction Agent (agents/query_agent.py)   │
│         One LLM retry with error context                │
│                                                         │
│  ConnectionFailure / SSL error?                         │
│    └──▶ Skip self-correction, reset client, return []   │
└─────────────────────────────────────────────────────────┘
     │  list of result documents (max 500)
     ▼
┌─────────────────────────────────────────────────────────┐
│  Step 4 — Narrator  (agents/response_agent.py)          │
│  Single LLM call (Gemini) — outputs structured JSON:    │
│    • summary (2-3 sentence answer)                      │
│    • chart_type: kpi | bar | line | pie | table | none  │
│    • config: { x_axis, y_axis, labels }                 │
│    • tabular_data: [ {...} ]  (max 50 rows)             │
└─────────────────────────────────────────────────────────┘
     │
     ▼
JSON Response to Frontend
```

---

## Step-by-Step Detail

### Step 1 — Two-Pass Hybrid RAG

**File:** `main.py` → `_rag_search()`

Retrieves schema context from Pinecone using hybrid search (dense + sparse BM25).

**Embedding generation (parallel):**
```
ThreadPoolExecutor(max_workers=2)
  ├── create_sparse_metric_with_pinecone(question)  → BM25 sparse vector
  └── generate_embeddings(question)                 → Azure OpenAI dense vector (1536-dim)
Both merged with alpha=0.8 (80% dense, 20% sparse)
```

**Pinecone queries (parallel):**
```
ThreadPoolExecutor(max_workers=2)
  ├── Pass 1: knowledge_type="ddl"  top_k=3  → 3 collection schemas
  └── Pass 2: knowledge_type="doc"  top_k=10 → 10 doc entries
After both complete: filter Pass 2 to collections found in Pass 1 → 7 doc results
```

**Output:** `{ ddl_results, doc_results, all_results(10), top_collections }`

---

### Step 2 — Context + MQL Agent (merged, 1 LLM call)

**File:** `agents/context_agent.py`

Previously two separate agents (Context Architect + MQL Engineer). Merged into a single LLM call to save 1 round trip (~2-3s).

**Input:** user question + 10 RAG results + gold standard examples (`mql_examples.json`) + date context (today/yesterday in DD-MM-YYYY, ISO formats)

**Output JSON:**
```json
{
  "primary_collection": "vehiclebusroutes",
  "field_logic": { "iscancel": "must be false" },
  "relevant_guidance": ["..."],
  "collection": "vehiclebusroutes",
  "pipeline": [ { "$match": {...} }, { "$count": "total" }, { "$limit": 100 } ]
}
```

**Key rules injected into prompt:**
- Date formats per field type (DD-MM-YYYY strings, ISODate, time strings)
- "Last data / latest / most recent" → use `$sort {_id:-1}` + `$limit 500` first, then parse dates
- Every pipeline must have `$limit` (default 100, max 500) to avoid Atlas 32MB sort memory limit

---

### Step 3 — MongoDB Executor + Self-Correction

**File:** `database/mongo_client.py` + `agents/query_agent.py`

Executes the pipeline via the persistent singleton `MongoClient` (pool size 5).

**Error routing:**
```
OperationFailure  → query is wrong → self-correction (1 LLM retry)
ConnectionFailure → network issue  → skip retry, reset client, return []
```

**Self-correction** (`run_query_correction`): sends the failed pipeline + error message back to the MQL Engineer for one corrected attempt. Only triggers for query-logic errors, not network errors.

**Safety net in executor:** `_enforce_limit()` auto-appends `{$limit: 500}` if the pipeline has no `$limit` anywhere, preventing Atlas memory errors.

---

### Step 4 — Narrator Agent

**File:** `agents/response_agent.py`

Transforms raw MongoDB results into a frontend-ready structured response.

**When data is empty:** `_build_empty_context()` extracts filter conditions from the pipeline (e.g. `Date = "10-03-2026"`) and passes them to the LLM so it can give a specific, actionable empty-state message instead of a generic "no data found".

**Output:**
```json
{
  "summary": "There are 57 active bus routes...",
  "chart_type": "kpi",
  "config": { "x_axis": "total_bus_routes", "y_axis": "total_bus_routes", "labels": ["Total", "Count"] },
  "tabular_data": [ { "total_bus_routes": "57" } ]
}
```

---

## API

**Server:** `RAG/query_pinecone.py` (FastAPI, port 8000, `--workers 1`)

### `POST /process_query`
```json
// Request
{
  "question": "How many bus routes are there?",
  "filters": { "db_identifier": [], "collection_name": null }
}

// Response
{
  "answer":        "There are 57 active bus routes...",
  "chart_type":    "kpi | bar | line | pie | table | none",
  "config":        { "x_axis": "...", "y_axis": "...", "labels": ["X", "Y"] },
  "tabular_data":  [ { "key": "value" } ],
  "collection":    "vehiclebusroutes",
  "pipeline":      [ {...} ],
  "data":          [ {...} ],
  "context":       { "primary_collection": "...", "field_logic": {...} },
  "rag_summary":   { "ddl": 3, "doc": 7, "top_collections": ["vehiclebusroutes"] },
  "response_time_s": 12.5
}
```

### `POST /ingest-schema`
Triggers background ingestion of `ddl_store.json` + `doc_store.json` into Pinecone.

---

## File & Folder Structure

```
NLQ-Agent-Backend/
│
├── main.py                        # Orchestrator — process_nlq(), _rag_search()
├── settings.py                    # All constants (INDEX_NAME, NAMESPACE, LLM_PROVIDER, etc.)
├── log_setup.py                   # DailyFileHandler — writes to all_logs/DD-MM-YYYY.log
├── flow.md                        # This file
├── Optimization.md                # All optimizations applied
│
├── agents/
│   ├── context_agent.py           # Agent 1+2 merged — Context Architect + MQL Engineer (1 LLM call)
│   ├── query_agent.py             # Self-correction only — run_query_correction()
│   ├── response_agent.py          # Agent 3 — Narrator, structured JSON output
│   ├── llm_client.py              # Unified LLM wrapper (OpenAI / Gemini)
│   └── mql_examples.json          # Gold-standard pipeline examples for few-shot prompting
│
├── database/
│   └── mongo_client.py            # MongoDB singleton, execute_pipeline(), _enforce_limit()
│
├── RAG/
│   ├── query_pinecone.py          # FastAPI app — /process_query, /ingest-schema entry points
│   ├── create_sparse_metrics.py   # BM25 sparse encoder (pickle-persisted, eager-loaded)
│   ├── generate_embeddings.py     # Azure OpenAI dense embeddings (LRU cached)
│   ├── process_and_ingest.py      # Ingestion orchestrator
│   ├── ingest_to_pinecone_index.py# Upserts vectors into Pinecone
│   ├── ddl_store.json             # Collection schema definitions (DDL knowledge)
│   ├── doc_store.json             # Business logic documents (doc knowledge)
│   ├── bm25_model.pkl             # Persisted BM25 model (loaded at server startup)
│   ├── bm25_model.json            # Old JSON version (superseded by .pkl)
│   └── all_logs/                  # Daily log files (DD-MM-YYYY.log)
│
├── all_logs/
│   └── DD-MM-YYYY.log             # Step-level timing logs [t] for every pipeline run
│
├── test_e2e_pipeline.py           # Full end-to-end test (supports --query, --dry-run)
├── test_rag_pipeline.py           # RAG-only test
└── test_mongo_connection.py       # Atlas connectivity check
```

---

## LLM Configuration

| Setting | Value |
|---|---|
| Provider | `gemini` (default via `LLM_PROVIDER` env var) |
| Model | `gemini-2.0-flash` |
| Thinking mode | Disabled (`thinking_budget=0`) for fast responses |
| OpenAI fallback | `gpt-4o` (set `LLM_PROVIDER=openai` in `.env`) |

**Unified client:** `agents/llm_client.py` — identical `.chat(system, user, json_mode, temperature)` interface for both providers.

---

## Log Format

Every request writes step timings to `all_logs/DD-MM-YYYY.log`:

```
NLQ Pipeline START | query='...'
[t] BM25 sparse       : CACHE HIT (0.00s)       ← or X.XXs if cold
[t] Azure embedding   : 4.51s  model=...         ← or CACHE HIT (0.00s)
[t] RAG search        : 8.16s
[t] Context+MQL       : 2.76s  collection='...'  stages=3
[t] MongoDB execute   : 0.01s  docs=57
[t] Narrator          : 1.61s
NLQ Pipeline END | total=12.54s | collection=... | docs=57
```

DEBUG level also logs full JSON from each agent for debugging.
