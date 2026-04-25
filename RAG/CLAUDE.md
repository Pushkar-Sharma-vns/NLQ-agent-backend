# NLQ-Agent-Backend — Full System Reference

## Project Overview

A Natural Language Query (NLQ) system that converts plain English questions into MongoDB
aggregation pipelines, executes them against Atlas, and returns a natural language answer.

**Stack:** Pinecone hybrid RAG → LLM agents (Gemini/OpenAI) → MongoDB Atlas

---

## Architecture

```
POST /process_query
  │
  ├─ Step 1: Two-pass RAG (Pinecone hybrid search)
  │    Pass 1 → DDL schemas   (top_k=3, knowledge_type=ddl)
  │    Pass 2 → Business docs (top_k=7, knowledge_type=doc, filtered to Pass 1 collections)
  │    Sparse + dense embeddings generated in PARALLEL (ThreadPoolExecutor)
  │
  ├─ Step 2: Context+MQL Agent  ← single LLM call (merged for speed)
  │    In:  RAG results (DDL + doc)
  │    Out: primary_collection, field_logic, relevant_guidance, collection, pipeline
  │
  ├─ Step 3: MongoDB Execution  ← persistent connection pool (no reconnect per request)
  │    On failure → self-correction (MQL Agent retry, 1 attempt)
  │
  └─ Step 4: Narrator Agent     ← plain text LLM call
       In:  raw documents
       Out: natural language answer

POST /ingest-schema
  └─ create_schema_data() → SchemaProcessor → Pinecone upsert → move CSVs
```

---

## Performance (warm server — BM25 + clients cached)

| Step | Time |
|---|---|
| RAG search (parallel sparse+dense) | ~1-2s |
| Context+MQL Agent (merged) | ~2-3s |
| MongoDB execute | ~0.2s |
| Narrator | ~1.4s |
| **Total (warm)** | **~5-6s** |

First request after server start: ~15s (BM25 model loads once, then cached).
Step timings logged at `[t]` level in `all_logs/DD-MM-YYYY.log`.
`response_time_s` included in every `/process_query` response.

---

## Key Optimisations Applied

| Optimisation | File | Impact |
|---|---|---|
| BM25Encoder module-level singleton | `RAG/create_sparse_metrics.py` | -8s after first request |
| AzureOpenAI client singleton | `RAG/generate_embeddings.py` | -0.2s per request |
| Parallel sparse+dense generation | `main.py` (_rag_search) | -1s per request |
| Persistent MongoDB connection pool | `database/mongo_client.py` | -0.5-1s per request |
| Merged Context+MQL → 1 LLM call | `agents/context_agent.py` | -2-3s per request |
| Pinecone client module-level | `main.py` | -0.5s per request |

---

## Directory Structure

```
/root (NLQ-Agent-Backend/)
├── main.py                        # Orchestrator — process_nlq()
├── settings.py                    # All constants + env vars
├── log_setup.py                   # Logging (writes to all_logs/)
├── all_logs/                      # App logs + RAG result logs
├── test_e2e_pipeline.py           # End-to-end test (RAG→agents→MongoDB→answer)
├── test_rag_pipeline.py           # RAG-only test (no agents, no MongoDB)
├── test_mongo_connection.py       # MongoDB Atlas connectivity check
│
├── agents/
│   ├── llm_client.py              # Unified OpenAI/Gemini wrapper
│   ├── context_agent.py           # Agent 1+2 merged: Context Architect + MQL Engineer
│   ├── query_agent.py             # Self-correction only (run_query_correction)
│   ├── response_agent.py          # Agent 3: Narrator
│   └── mql_examples.json          # Gold-standard pipeline examples
│
├── database/
│   └── mongo_client.py            # Persistent Atlas connection pool + execute_pipeline()
│
└── RAG/
    ├── query_pinecone.py          # FastAPI app (entry point)
    ├── process_and_ingest.py      # Ingestion pipeline + create_schema_data()
    ├── create_hybrid_embeddings.py # SchemaProcessor — dense/sparse embeddings
    ├── create_sparse_metrics.py   # BM25 singleton → sparse vectors
    ├── generate_embeddings.py     # AzureOpenAI singleton → dense vectors
    ├── pinecone_utils.py          # Batch upsert to Pinecone
    ├── db_schema.py               # SchemaIngestion model (DB tracking disabled)
    ├── ddl_store.json             # MongoDB collection schemas
    └── doc_store.json             # Business logic / query guidance
```

---

## Configuration (`settings.py` + `.env`)

```env
# Pinecone
PINECONE_API_KEY=...

# MongoDB Atlas
MONGODB_URI=mongodb+srv://...
MONGODB_DB_NAME=KPS

# LLM provider — "gemini" (default) or "openai"
LLM_PROVIDER=gemini
GEMINI_MODEL=gemini-2.0-flash
OPENAI_MODEL=gpt-4o

# Azure OpenAI (for embeddings only)
AZURE_OPENAI_EMBEDDING_KEY=...
AZURE_OPENAI_EMBEDDING_API_VERSION=...
AZURE_OPENAI_EMBEDDING_ENDPOINT=...
AZURE_OPENAI_EMBEDDING_MODEL=...

# Google / OpenAI API keys (for LLM agents)
GOOGLE_API_KEY=...
OPENAI_API_KEY=...
```

**Constants in `settings.py`:**
- `INDEX_NAME = "ai-dashboard-nlq"`
- `NAMESPACE = "__default__"`
- `DEFAULT_ALPHA = 0.8`  (hybrid search weight — 1.0=dense only, 0.0=sparse only)
- `DEFAULT_TOP_K = 5`
- `BATCH_SIZE = 1`
- `DDL_STORE_PATH = "ddl_store.json"`
- `DOC_STORE_PATH = "doc_store.json"`

---

## LLM Provider Switching

All agents use `agents/llm_client.py` — a unified wrapper. Switch provider via `.env`:

```env
LLM_PROVIDER=gemini   # or openai
```

Gemini always runs with `thinking_budget=0` (fast mode, no chain-of-thought).

---

## API Endpoints

### `POST /process_query`
Full NLQ pipeline. Returns answer + raw data + pipeline used.

**Request:**
```json
{
  "question": "List all bus routes and their assigned vehicles",
  "filters": {
    "db_identifier": [],
    "collection_name": null
  }
}
```
- `db_identifier`: empty `[]` = search all vectors; or pass specific ingestion UUID
- `collection_name`: optional — skip RAG Pass 1 and lock to this collection

**Response:**
```json
{
  "answer": "Here are the 50 active bus routes...",
  "collection": "vehiclebusroutes",
  "pipeline": [...],
  "data": [...],
  "context": { "primary_collection": "...", "field_logic": {}, "relevant_guidance": [] },
  "rag_summary": { "ddl": 3, "doc": 7, "top_collections": ["vehiclebusroutes"] },
  "response_time_s": 5.34
}
```

### `POST /ingest-schema`
Triggers background ingestion of `ddl_store.json` + `doc_store.json` into Pinecone.
Returns a `db_identifier` UUID to scope future queries.

### `GET /ingested-collections`
Returns `{"collections": [], "count": 0, "note": "DB tracking disabled"}` (SQLite bypassed).

---

## Knowledge Store Format

### `ddl_store.json` — one entry per collection
```json
{
  "id": "ddl_transportdata",
  "text": "Collection: transportdata. Purpose: ... Fields: ...",
  "metadata": {
    "collection_name": "transportdata",
    "full_schema": { "date": "String", "routeNo": "String", ... },
    "synonyms": ["bus arrival", "transport report"]
  }
}
```

### `doc_store.json` — one entry per business logic rule
```json
{
  "id": "doc_transportdata_delay",
  "text": "Business Logic: inTimeDelay contains 'Late' or 'On Time'...",
  "metadata": {
    "collection_name": "transportdata",
    "target_fields": ["inTimeDelay", "dispersalLate"],
    "knowledge_type": "value_mapping"
  }
}
```

---

## Date/Time Handling in Generated Pipelines

The MQL Agent receives today's date in all formats and applies these rules:

| Field type | Example | Filter syntax |
|---|---|---|
| String DD-MM-YYYY | `transportdata.date` | `{ "date": "10-03-2026" }` |
| String DD-MM-YYYY range | any | `{ "$gte": "01-03-2026", "$lte": "10-03-2026" }` |
| ISODate | `createdAt`, `syncedAt` | `{ "$date": "2026-03-10T00:00:00.000Z" }` |
| Time string | `transportdata.inTime` | exact match or `$regex` only |

---

## Running the Server

```bash
cd RAG
uvicorn query_pinecone:app --host 0.0.0.0 --port 8000 --workers 1
```

> Use `--workers 1` — the BM25 singleton and MongoDB connection pool are process-local.
> For multi-worker deployments, pre-warm BM25 at startup or use a shared cache.

---

## Test Scripts

```bash
# 1. Check MongoDB connectivity
python3 test_mongo_connection.py

# 2. Test RAG retrieval only (no LLM, no MongoDB)
python3 test_rag_pipeline.py
python3 test_rag_pipeline.py --query "bus late routes"

# 3. Full end-to-end test
python3 test_e2e_pipeline.py --query "List all employees"
python3 test_e2e_pipeline.py --dry-run --query "Which routes were late?"  # RAG+MQL only, skip MongoDB
python3 test_e2e_pipeline.py  # run all 5 test cases

# Logs written to all_logs/rag_results_<timestamp>.log (full flow per query)
# App timing logs in all_logs/DD-MM-YYYY.log — grep for [t]
```

---

## Notes

- **DB tracking disabled**: `SchemaIngestion` SQLite model exists in `db_schema.py` but
  `db.connect()` is commented out. Re-enable by uncommenting in `db_schema.py` and
  removing `# [DB DISABLED]` comments in `query_pinecone.py` and `process_and_ingest.py`.
- **Self-correction**: if MongoDB execution fails, MQL Agent gets one retry with the error.
- **MongoDB `tlsAllowInvalidCertificates=True`**: required for Atlas SSL on this host.
- **Gemini thinking disabled**: `thinking_budget=0` set in `llm_client.py` for all Gemini calls.
