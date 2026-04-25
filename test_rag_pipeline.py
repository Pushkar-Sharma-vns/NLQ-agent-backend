"""
test_rag_pipeline.py
====================
Standalone test for the two-pass RAG retrieval pipeline.

Tests ONLY:
  - Pinecone connectivity
  - Pass 1: DDL retrieval (collection schemas)
  - Pass 2: Doc retrieval (business-logic docs for identified collections)
  - Optional collection_name pre-filter

No agents, no MongoDB, no LLM calls.

Usage
-----
  # Auto-detect latest completed ingestion from nlq_rag.db
  python test_rag_pipeline.py

  # Supply a specific db_identifier
  python test_rag_pipeline.py --db-identifier <uuid>

  # Run a single custom query
  python test_rag_pipeline.py --query "your question here"
"""

import argparse
import json
import sys
from pathlib import Path

# ── Path setup ───────────────────────────────────────────────────────────────
_ROOT    = Path(__file__).resolve().parent
_RAG_DIR = _ROOT / "RAG"
for _p in [str(_ROOT), str(_RAG_DIR)]:
    if _p not in sys.path:
        sys.path.insert(0, _p)
# ─────────────────────────────────────────────────────────────────────────────

from dotenv import load_dotenv
load_dotenv(_ROOT / ".env")

from pinecone.grpc import PineconeGRPC as Pinecone
from create_sparse_metrics import create_sparse_metric_with_pinecone
from generate_embeddings import generate_embeddings
from settings import DEFAULT_ALPHA, INDEX_NAME, NAMESPACE, PINECONE_API_KEY

# ── Formatting helpers ────────────────────────────────────────────────────────
SEP  = "=" * 70
SEP2 = "-" * 70

def _hdr(text: str):
    print(f"\n{SEP}\n  {text}\n{SEP}")

def _sub(text: str):
    print(f"\n{SEP2}\n  {text}\n{SEP2}")

def _ok(text: str):  print(f"  [PASS] {text}")
def _fail(text: str): print(f"  [FAIL] {text}")
def _info(text: str): print(f"  {text}")


# ── RAG internals (mirrors main.py) ──────────────────────────────────────────

def _hybrid_scale(dense, sparse, alpha):
    return (
        [v * alpha for v in dense],
        {"indices": sparse["indices"], "values": [v * (1 - alpha) for v in sparse["values"]]},
    )


def _parse_matches(matches: list) -> list:
    def _try(val, fallback):
        try:
            return json.loads(val) if isinstance(val, str) else val
        except Exception:
            return fallback

    return [
        {
            "collection_name": m.get("metadata", {}).get("collection_name", ""),
            "knowledge_type":  m.get("metadata", {}).get("knowledge_type", ""),
            "fields":          _try(m.get("metadata", {}).get("fields",      "[]"), []),
            "field_types":     _try(m.get("metadata", {}).get("field_types", "{}"), {}),
            "synonyms":        _try(m.get("metadata", {}).get("synonyms",    "[]"), []),
            "target_fields":   _try(m.get("metadata", {}).get("target_fields","[]"), []),
            "description":     m.get("metadata", {}).get("description", ""),
            "text_content":    m.get("metadata", {}).get("Text_Content", "")[:120],
            "score":           round(m.get("score", 0), 4),
        }
        for m in matches
    ]


def two_pass_search(index, question: str, db_identifiers: list = None, collection_name: str = None):
    """Run the two-pass RAG retrieval and return structured results."""
    sparse_vec = create_sparse_metric_with_pinecone(question)
    dense_vec  = generate_embeddings(question)
    dense_scaled, sparse_scaled = _hybrid_scale(dense_vec, sparse_vec, DEFAULT_ALPHA)

    # Pass 1 — DDL
    ddl_filter = {"knowledge_type": {"$eq": "ddl"}}
    if db_identifiers:
        ddl_filter["db_identifier"] = {"$in": db_identifiers}
    if collection_name:
        ddl_filter["collection_name"] = {"$eq": collection_name}

    ddl_raw     = index.query(vector=dense_scaled, sparseVector=sparse_scaled,
                               filter=ddl_filter, top_k=3, namespace=NAMESPACE,
                               include_metadata=True)
    ddl_results = _parse_matches(ddl_raw.get("matches", []))

    top_collections = list({r["collection_name"] for r in ddl_results if r["collection_name"]})

    # Pass 2 — Doc
    doc_results = []
    if top_collections:
        doc_filter = {"knowledge_type": {"$eq": "doc"}, "collection_name": {"$in": top_collections}}
        if db_identifiers:
            doc_filter["db_identifier"] = {"$in": db_identifiers}
        doc_raw     = index.query(vector=dense_scaled, sparseVector=sparse_scaled,
                                   filter=doc_filter, top_k=7, namespace=NAMESPACE,
                                   include_metadata=True)
        doc_results = _parse_matches(doc_raw.get("matches", []))

    return ddl_results, doc_results, top_collections


# ── db_identifier helpers ─────────────────────────────────────────────────────

def get_latest_db_identifier() -> str | None:
    """Read the most recent COMPLETED ingestion UUID from nlq_rag.db."""
    try:
        from db_schema import SchemaIngestion
        record = (SchemaIngestion
                  .select()
                  .where(SchemaIngestion.status == "COMPLETED")
                  .order_by(SchemaIngestion.created_at.desc())
                  .first())
        return record.db_identifier if record else None
    except Exception as e:
        print(f"  Warning: could not read nlq_rag.db ({e})")
        return None


# ── Test cases ────────────────────────────────────────────────────────────────

TEST_CASES = [
    {
        "label":       "Transport — bus arrival timings",
        "query":       "What time does the bus arrive and what is the delay status?",
        "expect_ddl":  "transportdata",
        "collection_name": None,
    },
    {
        "label":       "Students — attendance records",
        "query":       "Show me student attendance records with their status for a date",
        "expect_ddl":  "studentsattendancedatewisenews",
        "collection_name": None,
    },
    {
        "label":       "Staff — employee information",
        "query":       "Get employee name, designation and department details",
        "expect_ddl":  "employwiseemployees",
        "collection_name": None,
    },
    {
        "label":       "Fuel — diesel consumption",
        "query":       "How much diesel was consumed and what was the generator running hours?",
        "expect_ddl":  "dieseldatakps",
        "collection_name": None,
    },
    {
        "label":       "Grievances — parent complaints",
        "query":       "List open parent complaints with their priority and status",
        "expect_ddl":  "cmsgrievances",
        "collection_name": None,
    },
    {
        "label":       "Pre-filter: force collection_name=transportdata",
        "query":       "Show all routes that were late",
        "expect_ddl":  "transportdata",
        "collection_name": "transportdata",
    },
]


# ── Print helpers ─────────────────────────────────────────────────────────────

def print_ddl_result(r: dict, idx: int):
    fields_preview = list(r["field_types"].keys())[:6]
    fields_str = ", ".join(fields_preview) + ("..." if len(r["field_types"]) > 6 else "")
    _info(f"  DDL [{idx+1}] collection='{r['collection_name']}'  score={r['score']}")
    _info(f"        fields ({len(r['field_types'])} total): {fields_str}")
    if r["synonyms"]:
        _info(f"        synonyms: {r['synonyms'][:3]}")


def print_doc_result(r: dict, idx: int):
    _info(f"  Doc [{idx+1}] collection='{r['collection_name']}'  "
          f"target_fields={r['target_fields']}  desc='{r['description']}'  score={r['score']}")
    _info(f"        text: \"{r['text_content']}...\"")


def run_test(index, case: dict, db_identifiers: list) -> bool:
    _sub(f"TEST: {case['label']}")
    _info(f"Query          : \"{case['query']}\"")
    _info(f"Expected DDL   : {case['expect_ddl']}")
    if case["collection_name"]:
        _info(f"Pre-filter     : collection_name='{case['collection_name']}'")

    ddl, doc, top_cols = two_pass_search(
        index, case["query"], db_identifiers, case["collection_name"]
    )

    print()
    _info(f"Pass 1 (DDL) → {len(ddl)} result(s) | top_collections: {top_cols}")
    for i, r in enumerate(ddl):
        print_ddl_result(r, i)

    print()
    _info(f"Pass 2 (Doc) → {len(doc)} result(s)")
    for i, r in enumerate(doc):
        print_doc_result(r, i)

    # Assertion
    found_collections = [r["collection_name"] for r in ddl]
    passed = case["expect_ddl"] in found_collections

    print()
    if passed:
        _ok(f"Expected collection '{case['expect_ddl']}' found in DDL results.")
    else:
        _fail(
            f"Expected '{case['expect_ddl']}' in DDL results "
            f"but got: {found_collections}"
        )
    return passed


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Test the two-pass RAG pipeline")
    parser.add_argument("--db-identifier", help="Pinecone db_identifier UUID to query against")
    parser.add_argument("--query", help="Run a single ad-hoc query instead of the test suite")
    args = parser.parse_args()

    _hdr("RAG Pipeline Test")

    # ── Resolve db_identifier ─────────────────────────────────────────────────
    db_identifier = args.db_identifier or get_latest_db_identifier()
    if db_identifier:
        _info(f"db_identifier  : {db_identifier}")
        db_identifiers = [db_identifier]
    else:
        _info("db_identifier  : (none — searching all vectors in index)")
        db_identifiers = None

    # ── Connect to Pinecone ───────────────────────────────────────────────────
    _info(f"Pinecone index : {INDEX_NAME}")
    _info(f"Namespace      : {NAMESPACE}")
    print()

    try:
        pc    = Pinecone(api_key=PINECONE_API_KEY)
        index = pc.Index(INDEX_NAME)
        stats = index.describe_index_stats()
        total_vectors = stats.get("total_vector_count", "?")
        _ok(f"Connected to Pinecone. Total vectors in index: {total_vectors}")
    except Exception as e:
        _fail(f"Pinecone connection failed: {e}")
        sys.exit(1)

    # ── Ad-hoc single query mode ──────────────────────────────────────────────
    if args.query:
        _hdr("Ad-hoc Query")
        _info(f"Query: \"{args.query}\"")
        ddl, doc, top_cols = two_pass_search(index, args.query, db_identifiers)
        print()
        _info(f"Pass 1 (DDL) → {len(ddl)} result(s) | top_collections: {top_cols}")
        for i, r in enumerate(ddl):
            print_ddl_result(r, i)
        print()
        _info(f"Pass 2 (Doc) → {len(doc)} result(s)")
        for i, r in enumerate(doc):
            print_doc_result(r, i)
        return

    # ── Full test suite ───────────────────────────────────────────────────────
    _hdr("Running Test Suite")
    results = []
    for case in TEST_CASES:
        passed = run_test(index, case, db_identifiers)
        results.append((case["label"], passed))

    # ── Summary ───────────────────────────────────────────────────────────────
    _hdr("Summary")
    passed_count = sum(1 for _, p in results if p)
    for label, passed in results:
        status = "PASS" if passed else "FAIL"
        print(f"  [{status}]  {label}")

    print()
    print(f"  Result: {passed_count}/{len(results)} tests passed")

    if passed_count < len(results):
        sys.exit(1)


if __name__ == "__main__":
    main()
