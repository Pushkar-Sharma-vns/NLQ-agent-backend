"""
Root Orchestrator — process_nlq()

Full NLQ pipeline:
  1. Two-pass RAG retrieval (Pinecone)
       Pass 1 — DDL only   : find top 3 relevant collection schemas
       Pass 2 — Doc only   : fetch business-logic docs for those collections
  2. Context Architect  (Agent 1) — schema + field-logic extraction
  3. MQL Engineer       (Agent 2) — MongoDB aggregation pipeline generation
  4. MongoDB Executor              — Atlas pipeline execution
      └─ Self-Correction           — one retry if execution fails
  5. Narrator           (Agent 3) — natural language answer

Entry point: process_nlq(question, db_identifiers, collection_name=None) -> dict
"""

import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import List, Optional

# ── Path setup ──────────────────────────────────────────────────────────────
_ROOT = Path(__file__).resolve().parent
_RAG_DIR = _ROOT / "RAG"

for _p in [str(_ROOT), str(_RAG_DIR)]:
    if _p not in sys.path:
        sys.path.insert(0, _p)
# ────────────────────────────────────────────────────────────────────────────

from pinecone.grpc import PineconeGRPC as Pinecone

from agents.context_agent import run_context_agent   # merged Context+MQL
from agents.query_agent import run_query_correction   # self-correction only
from agents.response_agent import run_narrator_agent
from create_sparse_metrics import create_sparse_metric_with_pinecone
from database.mongo_client import execute_pipeline, MongoExecutionError
from generate_embeddings import generate_embeddings
from log_setup import setup_logger
from settings import DEFAULT_ALPHA, INDEX_NAME, NAMESPACE, PINECONE_API_KEY

logger = setup_logger(__name__)

# Module-level Pinecone client — reused across requests
_pc = Pinecone(api_key=PINECONE_API_KEY)
_index = _pc.Index(INDEX_NAME)


# ---------------------------------------------------------------------------
# RAG helpers
# ---------------------------------------------------------------------------

def _hybrid_scale(dense: list, sparse: dict, alpha: float):
    hsparse = {
        "indices": sparse["indices"],
        "values": [v * (1 - alpha) for v in sparse["values"]],
    }
    hdense = [v * alpha for v in dense]
    return hdense, hsparse


def _parse_matches(matches: list) -> list:
    """Normalise raw Pinecone match objects into clean dicts."""
    def _try_parse(val, fallback):
        try:
            return json.loads(val) if isinstance(val, str) else val
        except (json.JSONDecodeError, TypeError):
            return fallback

    results = []
    for match in matches:
        meta = match.get("metadata", {})
        results.append({
            "collection_name": meta.get("collection_name", ""),
            "knowledge_type":  meta.get("knowledge_type", ""),
            "field_types":     _try_parse(meta.get("field_types", "{}"), {}),
            "fields":          _try_parse(meta.get("fields",      "[]"), []),
            "synonyms":        _try_parse(meta.get("synonyms",    "[]"), []),
            "target_fields":   _try_parse(meta.get("target_fields","[]"), []),
            "description":     meta.get("description", ""),
            "text_content":    meta.get("Text_Content", ""),
            "score":           round(match.get("score", 0), 4),
        })
    return results


_REFERENCE_WORDS = {"them", "those", "they", "it", "same", "that", "these", "their", "its", "such"}


def _build_rag_query(question: str, conversation_history: list) -> str:
    """
    Enrich the RAG search query with context from recent conversation turns.

    Problem: pronoun/reference queries like "how many of them are absent today?"
    produce no domain-specific tokens for BM25, so the wrong collection schemas
    get retrieved.  Appending the most recent user question adds the missing nouns
    (e.g. "students", "routes") so the hybrid search lands on the right schema.

    Only triggered when the current question contains a reference word.
    """
    if not conversation_history:
        return question

    words = set(question.lower().split())
    if not words.intersection(_REFERENCE_WORDS):
        return question

    # Collect the last 3 user messages for context tokens
    recent_user = [t.content for t in conversation_history if t.role == "user"][-3:]
    # Also pull the last used collection name to bias retrieval
    recent_collections = [
        t.full_response.get("collection", "")
        for t in conversation_history
        if t.role == "assistant" and t.full_response and t.full_response.get("collection")
    ][-1:]

    context_parts = recent_user + recent_collections
    enriched = f"{question} {' '.join(context_parts)}"
    logger.debug(f"RAG query enriched for pronoun reference: '{question}' → '{enriched}'")
    return enriched


def _rag_search(
    question: str,
    db_identifiers: List[str],
    collection_name: Optional[str] = None,
    conversation_history: Optional[list] = None,
) -> dict:
    """
    Two-pass hybrid Pinecone retrieval.

    Pass 1 — DDL (collection schemas):
      Filter: db_identifier + knowledge_type="ddl" [+ collection_name if supplied]
      top_k : 3  — returns the most relevant collection schemas

    Pass 2 — Doc (business logic):
      Filter: db_identifier + knowledge_type="doc" + collection_name IN {pass-1 results}
      top_k : 7  — targeted guidance for exactly those collections

    Embeddings are generated once and reused for both passes.

    Available Pinecone metadata filters (can be extended):
      db_identifier  — $in  — required, scopes to an ingestion batch
      knowledge_type — $eq  — "ddl" | "doc"
      collection_name— $eq / $in — narrow to specific collection(s)
      description    — $eq  — doc sub-type: "value_mapping" | "date_format" | ...

    Returns:
        {
          "ddl_results":  list  — matched DDL entries (schemas),
          "doc_results":  list  — matched doc entries (business logic),
          "all_results":  list  — combined, DDL first then doc,
          "top_collections": list — collection names identified in pass 1,
        }
    """
    # ── Step 1: Generate sparse + dense embeddings in parallel ───────────────
    # Enrich query with history context when pronouns are detected,
    # so BM25 retrieves the right collection schemas for "them", "those", etc.
    search_query = _build_rag_query(question, conversation_history or [])

    with ThreadPoolExecutor(max_workers=2) as pool:
        sparse_future = pool.submit(create_sparse_metric_with_pinecone, search_query)
        dense_future  = pool.submit(generate_embeddings, search_query)
        sparse_vec = sparse_future.result()
        dense_vec  = dense_future.result()
    dense_scaled, sparse_scaled = _hybrid_scale(dense_vec, sparse_vec, DEFAULT_ALPHA)

    # ── Step 2: Run DDL (Pass 1) and Doc (Pass 2) Pinecone queries in parallel ─
    # Pass 2 runs with a broad doc filter (not yet filtered by collection).
    # After both complete we filter Pass 2 in Python using Pass 1's collections.
    # This saves the sequential wait of ~0.3-0.5s.
    ddl_filter: dict = {"knowledge_type": {"$eq": "ddl"}}
    if db_identifiers:
        ddl_filter["db_identifier"] = {"$in": db_identifiers}
    if collection_name:
        ddl_filter["collection_name"] = {"$eq": collection_name}

    doc_filter_broad: dict = {"knowledge_type": {"$eq": "doc"}}
    if db_identifiers:
        doc_filter_broad["db_identifier"] = {"$in": db_identifiers}
    if collection_name:
        doc_filter_broad["collection_name"] = {"$eq": collection_name}

    def _query_ddl():
        return _index.query(
            vector=dense_scaled, sparseVector=sparse_scaled,
            filter=ddl_filter, top_k=3,
            namespace=NAMESPACE, include_metadata=True,
        )

    def _query_doc():
        return _index.query(
            vector=dense_scaled, sparseVector=sparse_scaled,
            filter=doc_filter_broad, top_k=10,
            namespace=NAMESPACE, include_metadata=True,
        )

    with ThreadPoolExecutor(max_workers=2) as pool:
        ddl_future = pool.submit(_query_ddl)
        doc_future = pool.submit(_query_doc)
        ddl_raw = ddl_future.result()
        doc_raw = doc_future.result()

    ddl_results = _parse_matches(ddl_raw.get("matches", []))
    top_collections = list({r["collection_name"] for r in ddl_results if r["collection_name"]})
    logger.info(f"RAG Pass 1 (DDL): {len(ddl_results)} results — collections: {top_collections}")

    # Filter broad doc results down to only the collections identified in Pass 1
    all_doc = _parse_matches(doc_raw.get("matches", []))
    if top_collections:
        doc_results = [r for r in all_doc if r["collection_name"] in top_collections][:7]
        logger.info(f"RAG Pass 2 (Doc): {len(doc_results)} results for collections {top_collections}")
    else:
        doc_results = []
        logger.warning("RAG Pass 1 returned no collections — skipping doc pass.")

    return {
        "ddl_results":     ddl_results,
        "doc_results":     doc_results,
        "all_results":     ddl_results + doc_results,
        "top_collections": top_collections,
    }


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------

async def process_nlq(
    question: str,
    db_identifiers: Optional[List[str]] = None,
    collection_name: Optional[str] = None,
    conversation_history: Optional[list] = None,
    conversation_summary: Optional[str] = None,
    db_name: Optional[str] = None,
) -> dict:
    """
    Coordinate the full NLQ pipeline and return a structured result dict.

    Args:
        question:        Natural language query from the user.
        db_identifiers:  List of ingestion batch UUIDs to search within.
        collection_name: Optional — pre-specify the MongoDB collection to query.
                         When provided, RAG pass 1 is locked to that collection
                         instead of letting the vector search choose.

    Returns:
        {
            "answer":           str   — natural language answer,
            "collection":       str   — MongoDB collection queried,
            "pipeline":         list  — aggregation pipeline used,
            "data":             list  — raw result documents,
            "context":          dict  — Context Architect output,
            "rag_summary":      dict  — how many DDL/doc results were retrieved,
            "execution_error":  str   — present only if self-correction also failed,
        }
    """
    t_start = time.perf_counter()
    logger.info(f"\n{'='*60}")
    logger.info(f"NLQ Pipeline START | query='{question}'")

    # ── Step 1: Two-pass RAG ──────────────────────────────────────────────────
    t0 = time.perf_counter()
    rag = _rag_search(
        question, db_identifiers,
        collection_name=collection_name,
        conversation_history=conversation_history,
    )
    logger.info(f"[t] RAG search       : {time.perf_counter()-t0:.2f}s")

    if not rag["all_results"]:
        logger.warning("RAG returned no results.")
        return {
            "answer": (
                "No relevant schema information was found. "
                "Please verify the db_identifier is correct and that the schema has been ingested."
            ),
            "collection": None,
            "pipeline": [],
            "data": [],
            "context": {},
            "rag_summary": {"ddl": 0, "doc": 0, "top_collections": []},
        }

    rag_summary = {
        "ddl": len(rag["ddl_results"]),
        "doc": len(rag["doc_results"]),
        "top_collections": rag["top_collections"],
    }

    # ── Step 2: Context Architect + MQL Engineer (merged — single LLM call) ──
    t0 = time.perf_counter()
    try:
        context = run_context_agent(
            question,
            rag["all_results"],
            conversation_history=conversation_history or [],
            conversation_summary=conversation_summary,
        )
        collection: str = context.get("collection") or ""
        pipeline: list  = context.get("pipeline") or []
    except Exception as e:
        logger.error(f"Context+MQL Agent failed: {e}")
        raise RuntimeError(f"Context+MQL Agent error: {e}")
    logger.info(f"[t] Context+MQL      : {time.perf_counter()-t0:.2f}s  "
                f"collection='{collection}'  stages={len(pipeline)}")

    # ── Clarifying question short-circuit ────────────────────────────────────
    if context.get("needs_clarification"):
        clarifying_q = context.get("clarifying_question") or "Could you please clarify your question?"
        logger.info(f"Context+MQL Agent needs clarification: '{clarifying_q}'")
        return {
            "answer":              clarifying_q,
            "needs_clarification": True,
            "chart_type":          "none",
            "config":              {"x_axis": "", "y_axis": "", "labels": []},
            "tabular_data":        [],
            "collection":          None,
            "pipeline":            [],
            "data":                [],
            "context":             context,
            "rag_summary":         rag_summary,
        }

    # ── Step 3: Execute with one self-correction retry ────────────────────────
    t0 = time.perf_counter()
    data: list = []
    execution_error: Optional[str] = None

    try:
        data = execute_pipeline(collection, pipeline, db_name=db_name)
        logger.info(f"[t] MongoDB execute  : {time.perf_counter()-t0:.2f}s  "
                    f"docs={len(data)}")

    except MongoExecutionError as first_error:
        execution_error = str(first_error)
        elapsed_exec = time.perf_counter() - t0

        # Connection/network errors (SSL, timeout) can't be fixed by rewriting the query.
        # Only send query-logic errors to self-correction.
        _connection_keywords = ("SSL", "ssl", "handshake", "TLSV1", "timed out",
                                "ServerSelectionTimeoutError", "connection refused")
        is_connection_error = any(kw in execution_error for kw in _connection_keywords)

        if is_connection_error:
            logger.error(
                f"[t] MongoDB execute  : {elapsed_exec:.2f}s  "
                f"CONNECTION ERROR — skipping self-correction: {execution_error}"
            )
            data = []
        else:
            logger.warning(
                f"[t] MongoDB execute  : {elapsed_exec:.2f}s  "
                f"FAILED — sending to self-correction"
            )
            t0 = time.perf_counter()
            try:
                corrected  = run_query_correction(
                    question, context, collection, pipeline, execution_error,
                    conversation_history=conversation_history or [],
                )
                collection = corrected["collection"]
                pipeline   = corrected["pipeline"]
                data       = execute_pipeline(collection, pipeline, db_name=db_name)
                execution_error = None
                logger.info(f"[t] Self-correction  : {time.perf_counter()-t0:.2f}s  succeeded  docs={len(data)}")

            except MongoExecutionError as second_error:
                logger.error(f"[t] Self-correction  : {time.perf_counter()-t0:.2f}s  FAILED again")
                execution_error = str(second_error)
                data = []

            except Exception as agent_error:
                logger.error(f"MQL correction agent error: {agent_error}")
                execution_error = f"Correction agent error: {agent_error}"
                data = []

    # ── Step 4: Narrator ──────────────────────────────────────────────────────
    t0 = time.perf_counter()
    try:
        narrator_result = run_narrator_agent(
            question, data,
            pipeline=pipeline,
            collection=collection,
            conversation_history=conversation_history or [],
            conversation_summary=conversation_summary,
        )
    except Exception as e:
        logger.error(f"Narrator failed: {e}")
        narrator_result = {
            "summary": f"Query executed successfully. Raw result count: {len(data)}.",
            "chart_type": "none",
            "config": {"x_axis": "", "y_axis": "", "labels": []},
            "tabular_data": [],
        }
    logger.info(f"[t] Narrator         : {time.perf_counter()-t0:.2f}s")

    total = time.perf_counter() - t_start
    logger.info(f"NLQ Pipeline END | total={total:.2f}s | collection={collection} | docs={len(data)}")
    logger.info(f"{'='*60}\n")

    result: dict = {
        "answer":       narrator_result.get("summary", ""),
        "chart_type":   narrator_result.get("chart_type", "none"),
        "config":       narrator_result.get("config", {}),
        "tabular_data": narrator_result.get("tabular_data", []),
        "collection":   collection,
        "pipeline":     pipeline,
        "data":         data,
        "context":      context,
        "rag_summary":  rag_summary,
        "rag_results":  rag,
    }
    if execution_error:
        result["execution_error"] = execution_error

    return result
