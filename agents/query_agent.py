import json
import sys
from datetime import date, timedelta
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

# ── Path setup ───────────────────────────────────────────────────────────────
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
# ─────────────────────────────────────────────────────────────────────────────

from agents.llm_client import LLMClient
from log_setup import setup_logger

load_dotenv()
logger = setup_logger(__name__)

# Load gold-standard examples once at import time
_EXAMPLES_PATH = Path(__file__).parent / "mql_examples.json"
with open(_EXAMPLES_PATH) as _f:
    _MQL_EXAMPLES: list = json.load(_f)


def _format_examples() -> str:
    lines = []
    for i, ex in enumerate(_MQL_EXAMPLES, 1):
        lines.append(f"--- Example {i}: {ex['description']} ---")
        lines.append(f"Collection: {ex['collection']}")
        lines.append(f"Pipeline: {json.dumps(ex['pipeline'], indent=2)}")
        lines.append("")
    return "\n".join(lines)


_EXAMPLES_TEXT = _format_examples()  # built once at import time


def _date_context() -> dict:
    """Return today/yesterday date strings in the formats used across collections."""
    today     = date.today()
    yesterday = today - timedelta(days=1)
    return {
        "today_dmy":      today.strftime("%d-%m-%Y"),
        "yesterday_dmy":  yesterday.strftime("%d-%m-%Y"),
        "today_iso":      today.strftime("%Y-%m-%d"),
        "today_month_dmy": today.strftime("%m-%Y"),   # for regex month filter
    }

# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """\
You are a Senior MongoDB Developer. Using the provided schema context and business \
logic, write a MongoDB Aggregation Pipeline that answers the user's question.

STRICT RULES:
- Match field names EXACTLY as they appear in the schema — they are case-sensitive.
- Return ONLY a valid JSON object with keys "collection" (string) and "pipeline" (array).
- No markdown fences, no explanation text outside the JSON.
- Every pipeline MUST include a {{ "$limit": N }} stage (default N=100, max N=500).
- NEVER sort the entire collection without a prior $match or $limit. \
Atlas free tier has a 32 MB sort memory limit — exceeding it causes QueryExceededMemoryLimitNoDiskUseAllowed.
- For "latest date" queries: start with {{ "$sort": {{ "_id": -1 }} }}, {{ "$limit": 500 }} \
FIRST (indexed, memory-safe), then parse dates from that subset.

DATE & TIME HANDLING (critical — follow per field type):
1. String dates in DD-MM-YYYY format (e.g. transportdata.date, dieseldatakps.Date,
   studentsattendancedatewisenews.Date):
   - Use EXACT string match: {{ "date": "31-03-2024" }}
   - For ranges use $gte/$lte with DD-MM-YYYY strings — MongoDB compares them lexicographically,
     so pad with leading zeros (01-04-2024, not 1-4-2024).
   - "today" = {today_dmy}   "yesterday" = {yesterday_dmy}
   - For month/period queries use $regex: {{ "date": {{ "$regex": "^{today_month_dmy}" }} }}

2. ISODate fields (e.g. createdAt, updatedAt, syncedAt, joiningdate):
   - Use {{"$date": "YYYY-MM-DDTHH:MM:SS.000Z"}} syntax.
   - "today" start = {today_iso}T00:00:00.000Z   end = {today_iso}T23:59:59.999Z

3. Time-of-day strings in "HH:MM:SS AM/PM" format (e.g. transportdata.inTime, outTime,
   dieseldatakps.Start Time / Stop Time):
   - These are plain strings — do not cast or compare arithmetically.
   - For filtering use exact match or $regex.

4. If the user says "today", "yesterday", "this month" — substitute the actual date
   values from the DATE CONTEXT above. Never leave a date as a placeholder."""

GENERATE_PROMPT = """\
Date Context (use these exact values when the query references relative dates):
  Today     : {today_dmy}  (DD-MM-YYYY)  |  {today_iso}  (ISO)
  Yesterday : {yesterday_dmy}  (DD-MM-YYYY)

Context (Schema + Business Logic):
{context}

Gold Standard Examples — follow these patterns closely:
{examples}

User Question: {query}

Return JSON: {{"collection": "<name>", "pipeline": [...]}}"""

CORRECTION_PROMPT = """\
{conversation_context}The MongoDB pipeline you generated produced this execution error:

Error: {error}

Original pipeline (collection: "{collection}"):
{pipeline}

Context:
{context}

Fix the pipeline to resolve the error. Apply the same strict rules from your system prompt.
Return corrected JSON: {{"collection": "<name>", "pipeline": [...]}}"""


# ---------------------------------------------------------------------------
# Agent functions
# ---------------------------------------------------------------------------

def run_query_agent(query: str, context: dict) -> dict:
    """
    Agent 2 — MQL Engineer (first attempt).
    Returns {"collection": str, "pipeline": list}.
    """
    dc = _date_context()
    system = SYSTEM_PROMPT.format(**dc)
    user_message = GENERATE_PROMPT.format(
        query=query,
        context=json.dumps(context, indent=2),
        examples=_EXAMPLES_TEXT,
        **dc,
    )

    logger.info(f"MQL Engineer: generating pipeline for query: '{query}'")

    llm = LLMClient()
    raw = llm.chat(system=system, user=user_message, json_mode=True, temperature=0.0)

    result = json.loads(raw)
    logger.info(
        f"MQL Engineer: collection='{result.get('collection')}', "
        f"stages={len(result.get('pipeline', []))}"
    )
    return result


def _format_history_for_correction(turns: list) -> str:
    """
    History block for the self-correction agent.
    Includes collection info on assistant turns so the corrector understands
    which domain the user is operating in (student vs employee, etc.).
    """
    if not turns:
        return ""
    lines = [
        "=== CONVERSATION HISTORY (use to understand user intent and domain) ===",
    ]
    for turn in turns:
        if turn.role == "assistant":
            collection = (turn.full_response or {}).get("collection", "")
            coll_hint = f" [queried: {collection}]" if collection else ""
            lines.append(f"[Assistant{coll_hint}]: {turn.content}")
        else:
            lines.append(f"[User]: {turn.content}")
    lines.append("=== END HISTORY ===\n")
    return "\n".join(lines) + "\n"


def run_query_correction(
    query: str,
    context: dict,
    failed_collection: str,
    failed_pipeline: list,
    error: str,
    conversation_history: Optional[list] = None,
) -> dict:
    """
    Agent 2 — MQL Engineer (self-correction attempt).
    Called exactly once when the first pipeline fails database execution.
    Returns {"collection": str, "pipeline": list}.
    """
    dc = _date_context()
    user_message = CORRECTION_PROMPT.format(
        query=query,
        context=json.dumps(context, indent=2),
        collection=failed_collection,
        pipeline=json.dumps(failed_pipeline, indent=2),
        error=error,
        conversation_context=_format_history_for_correction(conversation_history or []),
    )

    logger.info(f"MQL Engineer (correction): error='{error}'")

    llm = LLMClient()
    raw = llm.chat(system=SYSTEM_PROMPT.format(**dc), user=user_message, json_mode=True, temperature=0.0)

    result = json.loads(raw)
    logger.info(
        f"MQL Engineer (correction): corrected collection='{result.get('collection')}'"
    )
    return result
