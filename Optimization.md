# NLQ Agent — Optimization Log

All optimizations applied to the pipeline, in chronological order. Includes what changed, why, where, and measured impact.

---

## Summary Table

| # | Optimization | File(s) | Latency Saved | Status |
|---|---|---|---|---|
| 1 | BM25 singleton (in-memory) | `create_sparse_metrics.py` | ~8s per request (was re-downloading) | ✅ Done |
| 2 | AzureOpenAI client singleton | `generate_embeddings.py` | ~0.5s per request | ✅ Done |
| 3 | Parallel sparse + dense embedding | `main.py` | ~4s (serial → parallel) | ✅ Done |
| 4 | MongoDB persistent connection pool | `database/mongo_client.py` | ~0.3s per request | ✅ Done |
| 5 | Merged Context + MQL Agent | `agents/context_agent.py` | ~2-3s (removed 1 LLM call) | ✅ Done |
| 6 | Gemini thinking_budget=0 | `agents/llm_client.py` | ~1-2s per LLM call | ✅ Done |
| 7 | Server: --workers 1 | startup command | Fixed BM25/pool isolation | ✅ Done |
| 8 | DailyFileHandler for logs | `log_setup.py` | Fixed logs going to wrong date file | ✅ Done |
| 9 | MongoDB: skip self-correction on SSL errors | `main.py` | ~10-30s on network errors | ✅ Done |
| 10 | MongoDB connection leak fix | `database/mongo_client.py` | Fixed Atlas connection limit hits | ✅ Done |
| 11 | MongoDB timeout reduction (30s→10s) | `database/mongo_client.py` | Up to 20s on SSL errors | ✅ Done |
| 12 | Pipeline $limit enforcement | `database/mongo_client.py` | Prevents Atlas 32MB sort OOM | ✅ Done |
| 13 | BM25 persisted to disk (pickle) | `create_sparse_metrics.py` | ~8s saved on every server restart | ✅ Done |
| 14 | BM25 eager load at startup | `create_sparse_metrics.py` | 1.3s saved on first request | ✅ Done |
| 15 | Embedding LRU cache (1h TTL) | `generate_embeddings.py` | ~4.5s saved for repeated questions | ✅ Done |
| 16 | BM25 sparse LRU cache (1h TTL) | `create_sparse_metrics.py` | ~0.1s saved for repeated questions | ✅ Done |
| 17 | Parallel Pinecone Pass 1 + Pass 2 | `main.py` | ~0.3-0.5s per request | ✅ Done |
| 18 | MongoDB TLS URI fix | `.env` | Fixed SSL handshake errors | ✅ Done |

---

## Detailed Breakdown

---

### 1. BM25 In-Memory Singleton
**Problem:** `BM25Encoder.default()` was called on every single request. It downloads a pre-trained model from Pinecone's servers (~8-10s). So every warm request still paid the full download cost.

**Fix:** Module-level `_bm25 = None` global. `_get_bm25()` creates it once and returns the cached instance.

**File:** `RAG/create_sparse_metrics.py`

**Impact:** 8s → 0.1s for BM25 encoding on warm requests within the same server session.

---

### 2. AzureOpenAI Client Singleton
**Problem:** A new `AzureOpenAI()` client was instantiated on every embedding call — TCP connection setup overhead each time.

**Fix:** Module-level `_client = None` singleton via `_get_client()`.

**File:** `RAG/generate_embeddings.py`

**Impact:** ~0.5s saved per request from eliminated connection setup.

---

### 3. Parallel Sparse + Dense Embedding Generation
**Problem:** BM25 sparse encoding and Azure dense embedding were called sequentially. Total = BM25_time + Azure_time.

**Fix:** `ThreadPoolExecutor(max_workers=2)` submits both simultaneously. Total = max(BM25, Azure).

**File:** `main.py` → `_rag_search()`

**Impact:** Saved ~4s (Azure was ~4-5s, BM25 was <0.1s warm — previously added sequentially).

---

### 4. MongoDB Persistent Connection Pool
**Problem:** A new `MongoClient()` was created on every `execute_pipeline()` call — full TCP + TLS handshake overhead each time.

**Fix:** Module-level singleton `_client` with `maxPoolSize=5, minPoolSize=1`. Pool is created once and connections are reused.

**File:** `database/mongo_client.py`

**Impact:** ~0.3s saved per request. Also eliminates connection churn on Atlas.

---

### 5. Merged Context Architect + MQL Engineer (1 LLM call)
**Problem:** Two sequential LLM calls:
1. Context Agent → extracts schema context
2. MQL Agent → generates pipeline from that context

**Fix:** Combined into a single prompt in `context_agent.py`. The LLM outputs both the schema analysis AND the pipeline in one JSON response.

**File:** `agents/context_agent.py` (rewrote to include pipeline output), `agents/query_agent.py` (removed `run_query_agent`, kept only `run_query_correction`)

**Impact:** ~2-3s saved (eliminated 1 full LLM round trip).

---

### 6. Gemini thinking_budget=0 (Fast Mode)
**Problem:** Gemini models by default may use chain-of-thought reasoning (thinking mode), which adds latency before the actual answer is generated.

**Fix:** `thinking_config=types.ThinkingConfig(thinking_budget=0)` passed in every Gemini call.

**File:** `agents/llm_client.py`

**Impact:** ~1-2s saved per LLM call.

---

### 7. Server --workers 1
**Problem:** Server was started with `--workers 2`. Each uvicorn worker is a separate process with its own memory. This meant:
- BM25 singleton was separate per worker → both workers had to independently download/load BM25
- MongoDB connection pool was duplicated (2 pools × 5 connections = 10 total instead of 5)
- Log file handlers were set up independently per worker process

**Fix:** Changed startup to `--workers 1`. Single process, shared singletons.

**Command:** `uvicorn query_pinecone:app --host 0.0.0.0 --port 8000 --workers 1`

**Impact:** Eliminated duplicate resource initialisation, halved Atlas connection usage.

---

### 8. DailyFileHandler for Logs
**Problem:** Standard `logging.FileHandler` computes the log file path at handler setup time (when module is first imported). Server started on Day 1 → log handlers point to `01-MM-YYYY.log` → requests on Day 2 still write to Day 1's file. Users couldn't find today's logs.

**Fix:** Custom `_DailyFileHandler` class in `log_setup.py`. On every `emit()`, checks today's date and opens a new file if the date has changed. Also added a `StreamHandler` so logs appear in the uvicorn console as well.

**File:** `log_setup.py`

**Impact:** Logs always written to the correct dated file regardless of when the server was started.

---

### 9. Skip Self-Correction on Connection Errors
**Problem:** When Atlas had SSL/network issues, the MongoDB call failed after 30s. Then self-correction sent the same pipeline to the LLM (which re-generated an identical pipeline) and tried again — another 30s failure. Total: 60s wasted.

**Root cause:** Self-correction is designed for query-logic errors (wrong field name, bad pipeline syntax). It cannot fix network/SSL issues.

**Fix:** Detect connection error keywords (`SSL`, `handshake`, `TLSV1`, `timed out`, etc.) in the error string. If connection error → skip self-correction entirely, log the error, return empty data.

**File:** `main.py` → `process_nlq()`

**Impact:** 20-60s saved when Atlas has connectivity issues.

---

### 10. MongoDB Connection Leak Fix
**Problem:** On any `PyMongoError`, the code did `_client = None` without calling `_client.close()`. The old `MongoClient` object was discarded but its pool connections remained open in Atlas. After several errors, Atlas hit the free-tier connection limit (~500 connections), causing all subsequent connections to fail with SSL handshake errors.

**Fix:**
- `OperationFailure` (bad query) → keep client, don't reset (connection is fine)
- `ConnectionFailure` / `NetworkTimeout` → call `_client.close()` first, then recreate
- Client now created at module import time (not lazily) — true singleton from startup
- `maxPoolSize=5` (reduced from 10) to stay well within Atlas free-tier limits
- `retryReads=True, retryWrites=True` for automatic transient error retry

**File:** `database/mongo_client.py`

**Impact:** Eliminated Atlas connection limit exhaustion. Max 5 connections held at all times.

---

### 11. MongoDB Timeout Reduction (30s → 10s)
**Problem:** `serverSelectionTimeoutMS=30_000` meant each failed connection attempt blocked for 30s before raising an error. With self-correction (before fix #9), total blocking was 60s.

**Fix:** Reduced to `serverSelectionTimeoutMS=10_000`, `connectTimeoutMS=10_000`, `socketTimeoutMS=15_000`.

**File:** `database/mongo_client.py`

**Impact:** Failed connections surface faster, pipeline error handling triggers sooner.

---

### 12. Pipeline $limit Enforcement (Atlas Free Tier OOM)
**Problem:** Atlas free tier has a hard 32MB sort memory limit. Pipelines with `$sort` on large unbounded collections (e.g. `studentsattendancedatewisenews`) triggered `QueryExceededMemoryLimitNoDiskUseAllowed`, causing execution failure and self-correction loop.

**Fix (3 layers):**
1. **Prompt rule:** Every pipeline must include `$limit` (default 100, max 500). Never sort the full collection without a prior `$match` or `$limit`.
2. **Example fix:** "Latest date" pipeline now starts with `{$sort: {_id:-1}}, {$limit: 500}` first (uses the indexed `_id` field, no memory issues) before parsing dates.
3. **Executor safety net:** `_enforce_limit()` in `execute_pipeline()` auto-appends `{$limit: 500}` if the pipeline has no `$limit` anywhere.

**Files:** `agents/context_agent.py`, `agents/query_agent.py`, `agents/mql_examples.json`, `database/mongo_client.py`

**Impact:** Eliminated sort memory OOM errors.

---

### 13. BM25 Model Persisted to Disk (Pickle)
**Problem:** Even with the in-memory singleton (#1), every server restart required re-downloading the BM25 model from Pinecone's servers (~8-12s). This meant the first request after every restart was slow.

**Root cause:** `BM25Encoder.default()` always downloads from network. No local cache.

**Fix:**
- On first ever run: download + pickle `bm25.get_params()` to `RAG/bm25_model.pkl`
- On all subsequent server starts: `pickle.load()` from disk → `BM25Encoder().set_params(**params)`
- Pickle is used instead of the built-in `bm25.dump()` (JSON, 63MB) because pickle deserialises binary data much faster

**File:** `RAG/create_sparse_metrics.py`

**Measured times:**
| Method | Time |
|---|---|
| Network download | 8-12s |
| JSON file load (`bm25_model.json`, 63MB) | ~1.96s |
| Pickle load (`bm25_model.pkl`) | ~1.24s |

---

### 14. BM25 Eager Load at Server Startup
**Problem:** Even with disk persistence (#13), BM25 was loaded lazily on the first request. The first user to hit the server after a restart paid the 1.24s disk load cost.

**Fix:** Call `_get_bm25()` at module import time (after the function is defined), so BM25 is loaded during server startup before any request arrives.

**File:** `RAG/create_sparse_metrics.py`

```python
# Eager load at import time
_get_bm25()
```

**Impact:** First request pays 0s BM25 cost. Load happens during the ~5s server startup window.

---

### 15. Azure Embedding LRU Cache
**Problem:** Azure OpenAI embedding API takes 1.9-4.5s per call even on warm server. Every unique question, even if asked twice, paid this cost.

**Fix:** `OrderedDict`-based LRU cache with 1-hour TTL. Cache key = exact question text. Max 256 entries.

**File:** `RAG/generate_embeddings.py`

**Impact:** Repeated identical questions → 0s embedding time. Particularly effective during development and testing.

---

### 16. BM25 Sparse Vector LRU Cache
**Problem:** BM25 encoding, while fast (~0.01s), still runs on every request even for repeated questions.

**Fix:** Same LRU cache pattern as #15 applied to `create_sparse_metric_with_pinecone()`.

**File:** `RAG/create_sparse_metrics.py`

**Impact:** Repeated questions → 0s BM25 time. Combined with #15, RAG for a repeated question is just the Pinecone network call (~1-3s).

---

### 17. Parallel Pinecone Queries (Pass 1 + Pass 2)
**Problem:** Pass 1 (DDL query) and Pass 2 (Doc query) were sequential. Pass 2 waited for Pass 1's collection names before starting. Total = Pass1_time + Pass2_time.

**Fix:** Run both queries simultaneously with `ThreadPoolExecutor`. Pass 2 uses a broad `knowledge_type=doc` filter. After both complete, filter Pass 2 results in Python to only include collections identified in Pass 1.

**File:** `main.py` → `_rag_search()`

**Impact:** ~0.3-0.5s saved per request.

---

### 18. MongoDB TLS URI Fix
**Problem:** SSL handshake failures (`TLSV1_ALERT_INTERNAL_ERROR`) on Atlas shard `cluster0-shard-00-02`. Root cause: Atlas free-tier connection limit being hit caused the server to drop TLS handshakes mid-way.

**Fix:** Added explicit TLS params to the connection URI:
```
mongodb+srv://...@cluster0.../KPS?tls=true&retryWrites=true&w=majority
```
Also removed `tlsAllowInvalidCertificates=True` from the `MongoClient` constructor — this was masking the real issue and bypassing certificate validation.

**File:** `.env` (MONGODB_URI), `database/mongo_client.py`

**Impact:** Proper TLS negotiation. Connection errors now expose the real root cause (connection limit) rather than a confusing SSL error.

---

## Measured Performance (After All Optimizations)

### Cold Start (first request after server restart)
```
[t] BM25 load (disk)   : 0.00s  ← eager loaded during startup
[t] BM25 sparse        : 1.24s  ← first encode call (model in memory, encodes text)
[t] Azure embedding    : 4.51s  ← runs in parallel with BM25
[t] RAG search         : 8.16s  ← max(BM25, Azure) + Pinecone network (~3.5s)
[t] Context+MQL        : 2.76s
[t] MongoDB execute    : 0.01s
[t] Narrator           : 1.61s
Total                  : ~12.5s
```

### Warm (repeated question, full cache hit)
```
[t] BM25 sparse        : CACHE HIT (0.00s)
[t] Azure embedding    : CACHE HIT (0.00s)
[t] RAG search         : ~1.5s  ← Pinecone only
[t] Context+MQL        : ~2.5s
[t] MongoDB execute    : ~0.01s
[t] Narrator           : ~1.6s
Total                  : ~5.5s
```

---

## What Still Needs Improvement

### High Priority

| Issue | Root Cause | Suggested Fix |
|---|---|---|
| Azure embedding 4.5s per unique question | Azure OpenAI API network latency from this server's region | Switch to Google `text-embedding-004` (same Gemini API key, likely <1s). **Requires full re-ingestion of Pinecone vectors.** |
| Pinecone query ~3.5s per request | Network latency to Pinecone cluster | Consider Pinecone region closer to server, or Pinecone serverless tier |
| Context+MQL ~2.5s per request | Gemini API round trip | Already using `thinking_budget=0`. Further improvement: try Gemini Flash Lite or cache context for repeated similar queries |

### Medium Priority

| Issue | Suggested Fix |
|---|---|
| BM25 first-encode 1.24s (not the load, but the first `encode_queries()` call) | Pre-warm by encoding a dummy string at server startup after `_get_bm25()` |
| No semantic cache for RAG results | Cache entire `_rag_search()` result keyed on question text. Very effective if users ask similar questions (e.g. same dashboard, different filters) |
| `--workers 1` limits concurrency | For multi-user production: switch to async embedding (httpx async client for Azure) and async Pinecone calls so requests don't block each other |

### Low Priority

| Issue | Suggested Fix |
|---|---|
| `bm25_model.json` (old 63MB file) still on disk | Delete it — superseded by `bm25_model.pkl` |
| Log files accumulate indefinitely | Add `backupCount` rotation to `_DailyFileHandler` (e.g. keep last 30 days) |
| Self-correction re-calls LLM with same model | Try temperature=0.3 on correction attempt to get a different answer |
| Narrator receives up to 50 rows to summarise | For large datasets (50 rows), Narrator takes 3-6s. Could skip Narrator for simple count/KPI queries and just format directly |
