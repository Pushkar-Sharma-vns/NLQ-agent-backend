"""
test_e2e_pipeline.py
====================
End-to-end test for the full NLQ pipeline:

  RAG → Context Architect → MQL Engineer → MongoDB Executor → Narrator

Tests all five steps for each query and prints a clear per-step breakdown.
No HTTP layer — calls process_nlq() directly.

LLM provider is controlled via LLM_PROVIDER in .env (openai | gemini).

Usage
-----
  # Run the full test suite
  python3 test_e2e_pipeline.py

  # Run a single ad-hoc query
  python3 test_e2e_pipeline.py --query "How many students were absent today?"

  # Scope to a specific ingestion batch (optional — omit to search all vectors)
  python3 test_e2e_pipeline.py --db-identifier <uuid>
"""

import argparse
import asyncio
import json
import sys
from datetime import datetime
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

from main import process_nlq, _rag_search  # noqa: E402
from agents.context_agent import run_context_agent
from agents.query_agent import run_query_agent

# ── Formatting ────────────────────────────────────────────────────────────────
SEP  = "=" * 72
SEP2 = "-" * 72

_LOG_DIR = _ROOT / "all_logs"
_LOG_DIR.mkdir(exist_ok=True)

def _hdr(t):  print(f"\n{SEP}\n  {t}\n{SEP}")
def _sub(t):  print(f"\n{SEP2}\n  {t}\n{SEP2}")
def _ok(t):   print(f"  [PASS] {t}")
def _fail(t): print(f"  [FAIL] {t}")
def _info(t): print(f"  {t}")
def _warn(t): print(f"  [WARN] {t}")


# ── RAG log dump ──────────────────────────────────────────────────────────────

def _log(log_file, text: str = ""):
    """Write a line to the log file."""
    log_file.write(text + "\n")


def _dump_full_flow(query: str, result: dict, log_file):
    """Log the complete pipeline flow end-to-end."""
    ts  = datetime.now().strftime("%H:%M:%S")
    sep = "=" * 70
    sep2 = "-" * 50

    _log(log_file, f"\n{sep}")
    _log(log_file, f"[{ts}] QUERY: {query}")
    _log(log_file, sep)

    # ── RAG ──────────────────────────────────────────────────────────────────
    rag = result.get("rag_results") or result  # supports both process_nlq result and raw rag dict
    ddl = rag.get("ddl_results", [])
    doc = rag.get("doc_results", [])
    top = rag.get("top_collections", [])

    _log(log_file, f"\n[STEP 1 — RAG]  DDL={len(ddl)}  Doc={len(doc)}  top_collections={top}")
    _log(log_file, sep2)

    _log(log_file, f"\n  DDL Results ({len(ddl)}):")
    for i, r in enumerate(ddl):
        _log(log_file, f"\n  DDL[{i+1}] collection='{r['collection_name']}'  score={r['score']}")
        _log(log_file, f"  fields    : {list(r.get('field_types', {}).keys())}")
        _log(log_file, f"  synonyms  : {r.get('synonyms', [])}")
        _log(log_file, f"  text      : {r.get('text_content', '')}")

    _log(log_file, f"\n  Doc Results ({len(doc)}):")
    for i, r in enumerate(doc):
        _log(log_file, f"\n  Doc[{i+1}] collection='{r['collection_name']}'  score={r['score']}")
        _log(log_file, f"  target_fields : {r.get('target_fields', [])}")
        _log(log_file, f"  description   : {r.get('description', '')}")
        _log(log_file, f"  text          : {r.get('text_content', '')}")

    # ── Context Agent ─────────────────────────────────────────────────────────
    ctx = result.get("context", {})
    if ctx:
        _log(log_file, f"\n[STEP 2 — CONTEXT ARCHITECT]")
        _log(log_file, sep2)
        _log(log_file, json.dumps(ctx, indent=2))

    # ── MQL Engineer ──────────────────────────────────────────────────────────
    collection = result.get("collection", "")
    pipeline   = result.get("pipeline", [])
    if collection:
        _log(log_file, f"\n[STEP 3 — MQL ENGINEER]  collection='{collection}'  stages={len(pipeline)}")
        _log(log_file, sep2)
        _log(log_file, json.dumps(pipeline, indent=2))

    # ── MongoDB Execution ─────────────────────────────────────────────────────
    data  = result.get("data", [])
    error = result.get("execution_error")
    _log(log_file, f"\n[STEP 4 — MONGODB EXECUTION]")
    _log(log_file, sep2)
    if error:
        _log(log_file, f"  ERROR: {error}")
    else:
        _log(log_file, f"  {len(data)} document(s) returned")
        if data:
            _log(log_file, f"  Sample (first doc): {json.dumps(data[0], indent=2, default=str)}")

    # ── Narrator Answer ───────────────────────────────────────────────────────
    answer = result.get("answer", "")
    if answer:
        _log(log_file, f"\n[STEP 5 — NARRATOR ANSWER]")
        _log(log_file, sep2)
        _log(log_file, answer)

    _log(log_file)
    log_file.flush()


# ── Dry-run: RAG + Context + MQL only (no MongoDB, no Narrator) ──────────────

def run_dry(question: str, db_identifiers: list, log_file):
    """Run only the first three pipeline steps and print the generated pipeline."""
    _info(f"Query: \"{question}\"")
    print()

    # Step 1 — RAG
    rag = _rag_search(question, db_identifiers if db_identifiers else None)
    _info(f"[RAG]     DDL={len(rag['ddl_results'])}  Doc={len(rag['doc_results'])}  "
          f"top_collections={rag['top_collections']}")

    # Step 2 — Context Architect
    context = run_context_agent(question, rag["all_results"])
    _info(f"[Context] primary_collection='{context.get('primary_collection')}'")
    for field, rule in list(context.get("field_logic", {}).items())[:5]:
        _info(f"            {field}: {rule}")

    # Step 3 — MQL Engineer
    mql = run_query_agent(question, context)
    collection = mql.get("collection", "")
    pipeline   = mql.get("pipeline", [])

    print()
    _info(f"[MQL]     collection='{collection}'  stages={len(pipeline)}")
    print()
    print("  Generated Pipeline:")
    print("  " + json.dumps(pipeline, indent=2).replace("\n", "\n  "))
    print()

    # Log dry-run flow (no execution/answer steps)
    _dump_full_flow(question, {
        "rag_results": rag, "context": context,
        "collection": collection, "pipeline": pipeline,
        "data": [], "answer": "",
    }, log_file)


# ── Test cases ────────────────────────────────────────────────────────────────
TEST_CASES = [
    {
        "label":            "Transport — late bus routes",
        "query":            "Which bus routes were late yesterday and by how many minutes?",
        "expect_collection":"transportdata",
    },
    {
        "label":            "Students — absent students list",
        "query":            "List students who were absent with their class and section",
        "expect_collection":"studentsattendancedatewisenews",
    },
    {
        "label":            "Staff — employee details",
        "query":            "Show me all employees with their designation and department",
        "expect_collection":"employwiseemployees",
    },
    {
        "label":            "Fuel — diesel consumption summary",
        "query":            "What is the total diesel consumed and running hours for the generator?",
        "expect_collection":"dieseldatakps",
    },
    {
        "label":            "Grievances — open complaints",
        "query":            "List all open parent complaints with their priority and assigned person",
        "expect_collection":"cmsgrievances",
    },
]


# ── Per-test runner ───────────────────────────────────────────────────────────

async def run_test(case: dict, db_identifiers: list, log_file) -> bool:
    _sub(f"TEST: {case['label']}")
    _info(f"Query      : \"{case['query']}\"")
    _info(f"Expect col : {case['expect_collection']}")
    print()

    result = await process_nlq(
        question=case["query"],
        db_identifiers=db_identifiers if db_identifiers else None,
    )

    # ── Full flow log ──────────────────────────────────────────────────────────
    _dump_full_flow(case["query"], result, log_file)

    # ── RAG summary ──────────────────────────────────────────────────────────
    rag = result.get("rag_summary", {})
    _info(f"[RAG]     DDL={rag.get('ddl',0)}  Doc={rag.get('doc',0)}  "
          f"top_collections={rag.get('top_collections', [])}")

    # ── Context Architect ─────────────────────────────────────────────────────
    ctx = result.get("context", {})
    _info(f"[Context] primary_collection='{ctx.get('primary_collection')}'")
    field_logic = ctx.get("field_logic", {})
    if field_logic:
        for field, rule in list(field_logic.items())[:4]:
            _info(f"            {field}: {rule}")
        if len(field_logic) > 4:
            _info(f"            ... (+{len(field_logic)-4} more fields)")
    guidance = ctx.get("relevant_guidance", [])
    if guidance:
        _info(f"          guidance[0]: {guidance[0][:100]}")

    # ── MQL Engineer ─────────────────────────────────────────────────────────
    collection = result.get("collection", "")
    pipeline   = result.get("pipeline", [])
    _info(f"[MQL]     collection='{collection}'  stages={len(pipeline)}")
    for i, stage in enumerate(pipeline):
        stage_key = list(stage.keys())[0] if stage else "?"
        _info(f"            stage[{i}]: {stage_key}")

    # ── Execution ─────────────────────────────────────────────────────────────
    data  = result.get("data", [])
    error = result.get("execution_error")
    if error:
        _warn(f"[Execute] ERROR (after self-correction): {error}")
    else:
        _info(f"[Execute] {len(data)} document(s) returned")
        if data:
            _info(f"          sample keys: {list(data[0].keys())[:6]}")

    # ── Narrator ──────────────────────────────────────────────────────────────
    answer = result.get("answer", "")
    _info(f"[Answer]  {answer[:200]}{'...' if len(answer)>200 else ''}")

    # ── Assertion ─────────────────────────────────────────────────────────────
    print()
    col_ok   = collection == case["expect_collection"]
    data_ok  = len(data) > 0
    passed   = col_ok and data_ok and not error

    if col_ok:
        _ok(f"Collection matched: '{collection}'")
    else:
        _fail(f"Collection mismatch — got '{collection}', expected '{case['expect_collection']}'")

    if data_ok:
        _ok(f"Data returned: {len(data)} document(s)")
    else:
        _fail("No data returned from MongoDB")

    if error:
        _fail(f"Execution error (self-correction also failed): {error}")

    return passed


# ── Ad-hoc single query ───────────────────────────────────────────────────────

async def run_adhoc(query: str, db_identifiers: list, log_file):
    _hdr(f"Ad-hoc Query")
    _info(f"Query: \"{query}\"")
    print()

    result = await process_nlq(
        question=query,
        db_identifiers=db_identifiers if db_identifiers else None,
    )

    _dump_full_flow(query, result, log_file)

    rag = result.get("rag_summary", {})
    ctx = result.get("context", {})
    _info(f"[RAG]     DDL={rag.get('ddl',0)}  Doc={rag.get('doc',0)}  "
          f"top_collections={rag.get('top_collections', [])}")
    _info(f"[Context] primary_collection='{ctx.get('primary_collection')}'")

    collection = result.get("collection", "")
    pipeline   = result.get("pipeline", [])
    _info(f"[MQL]     collection='{collection}'  stages={len(pipeline)}")
    _info(f"          pipeline: {json.dumps(pipeline, indent=2)}")

    data  = result.get("data", [])
    error = result.get("execution_error")
    if error:
        _warn(f"[Execute] ERROR: {error}")
    else:
        _info(f"[Execute] {len(data)} document(s) returned")
        if data:
            _info(f"          sample: {json.dumps(data[0], indent=2, default=str)[:400]}")

    answer = result.get("answer", "")
    print()
    _info(f"[Answer]\n{answer}")


# ── Main ──────────────────────────────────────────────────────────────────────

async def main():
    parser = argparse.ArgumentParser(description="End-to-end NLQ pipeline test")
    parser.add_argument("--db-identifier", help="Pinecone db_identifier UUID (optional)")
    parser.add_argument("--query",         help="Run a single ad-hoc query instead of the test suite")
    parser.add_argument("--dry-run",       action="store_true",
                        help="RAG + Context + MQL only — skip MongoDB execution and Narrator")
    args = parser.parse_args()

    db_identifiers = [args.db_identifier] if args.db_identifier else []

    from settings import LLM_PROVIDER
    _hdr("NLQ End-to-End Pipeline Test")
    _info(f"LLM provider  : {LLM_PROVIDER}")
    if db_identifiers:
        _info(f"db_identifier : {db_identifiers[0]}")
    else:
        _info("db_identifier : (none — searching all vectors in index)")

    # ── Open RAG log file ─────────────────────────────────────────────────────
    ts = datetime.now().strftime("%d%b%Y_%H%M%S").lower()
    log_path = _LOG_DIR / f"rag_results_{ts}.log"
    _info(f"RAG log file  : {log_path}")

    with open(log_path, "w") as log_file:
        log_file.write(f"RAG Results Log — {datetime.now().strftime('%d %b %Y %H:%M:%S')}\n")
        log_file.write(f"Provider: {LLM_PROVIDER}\n")

        if args.dry_run:
            query = args.query or TEST_CASES[0]["query"]
            _hdr("Dry Run — RAG + Context + MQL (no MongoDB)")
            run_dry(query, db_identifiers, log_file)
            return

        if args.query:
            await run_adhoc(args.query, db_identifiers, log_file)
            return

        _hdr("Running Test Suite")
        results = []
        for case in TEST_CASES:
            passed = await run_test(case, db_identifiers, log_file)
            results.append((case["label"], passed))

    _hdr("Summary")
    passed_count = sum(1 for _, p in results if p)
    for label, passed in results:
        print(f"  [{'PASS' if passed else 'FAIL'}]  {label}")

    print()
    print(f"  Result: {passed_count}/{len(results)} tests passed")

    if passed_count < len(results):
        sys.exit(1)


if __name__ == "__main__":
    asyncio.run(main())
