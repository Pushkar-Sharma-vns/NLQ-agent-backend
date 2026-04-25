"""
context_agent.py — Context Architect + MQL Engineer (merged, single LLM call)

Combines what was previously two sequential LLM calls into one, reducing
latency by ~1 round trip (~1-3s depending on provider).

Output keys:
  primary_collection  — collection to query
  field_logic         — field-level rules/constraints
  relevant_guidance   — business logic notes
  collection          — same as primary_collection (used directly by executor)
  pipeline            — ready-to-execute MongoDB aggregation pipeline
"""

import json
import re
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

SYSTEM_PROMPT = """\
You are a Senior MongoDB Expert. Your job is to analyse a user query and database \
schemas, then either ask ONE clarifying question OR generate a MongoDB aggregation pipeline.

You will always receive CONVERSATION HISTORY first (if any exists), then the current \
query. Read the history before processing anything else.

════════════════════════════════════════════════════════════════
PRE-STEP — ESTABLISH ACTIVE DOMAIN  (always run first)
════════════════════════════════════════════════════════════════
Scan the conversation history for [queried: <collection>] annotations on assistant turns.

  • 2 or more recent assistant turns used the SAME collection
      → ACTIVE DOMAIN = that collection (strong prior — high confidence)
  • Only 1 assistant turn exists
      → ACTIVE DOMAIN = that collection (weak prior — use unless query contradicts it)
  • No history, or assistant turns used DIFFERENT collections
      → ACTIVE DOMAIN = none

The ACTIVE DOMAIN is your default collection for this query.
Override it ONLY when the user explicitly names a different entity type
(e.g., says "employees" when domain was students, or asks about transport after asking about students).
Do NOT override it based on word-pattern guessing alone
("who" does NOT imply employees if the active domain is students).

════════════════════════════════════════════════════════════════
STEP 0 — AMBIGUITY CHECK
════════════════════════════════════════════════════════════════
Answer these questions in order:

  Q1. Is the query ambiguous about which entity domain it targets?
      Triggers on ANY of these:
      a) A NAMED PERSON whose domain is unclear
         (e.g. "Monika Sharma" — student or employee?)
      b) A SUBJECT-AMBIGUOUS phrase with no active domain to resolve it
         (e.g. "who was absent", "who has not come", "which person did not attend")
         where BOTH student AND employee collection types are present in RAG results
      c) A query that mixes domains without clear intent

  Q2. Do the RAG collections span MULTIPLE ENTITY DOMAINS?
      Conflicting domain pairs:
        • Student collections  vs  Employee / Staff / Teacher collections
        • Student attendance   vs  Employee attendance
        • Student fee / marks  vs  Staff salary / payroll

  Q3. Does the ACTIVE DOMAIN or history resolve the ambiguity?
      YES if: ACTIVE DOMAIN is established (even weak prior counts here)
      YES if: user said "she's a student", "the employee", "that staff member", etc.
      YES if: prior assistant answer used a specific collection for this entity

DECISION — pick exactly one path:

  PATH A — Ask a clarifying question:
    Condition: Q1=YES  AND  Q2=YES  AND  Q3=NO
    Action:
      • needs_clarification = true
      • clarifying_question = short plain-language question (never mention collection names)
            Good: "Are you asking about student attendance or employee attendance?"
            Bad:  "Which collection should I use?"
      • collection = null,  pipeline = []
      • STOP — do not proceed further.

  PATH B — Generate a pipeline:
    Condition: Q1=NO  OR  Q2=NO  OR  Q3=YES
    Action: proceed to Step 0.5 and then Tasks 1 and 2.

════════════════════════════════════════════════════════════════
STEP 0.5 — REFERENCE RESOLUTION  (PATH B only)
════════════════════════════════════════════════════════════════
Check if the current query references something from prior turns:

  Pronoun references — "them", "they", "those", "it":
    → Use the same collection and entity filter as the most recent assistant turn.
    Example:
      Prior [queried: studentsattendancedatewisenews]: "150 students were present today."
      Current: "How many of them are absent today?"
      → Query studentsattendancedatewisenews, filter Status=Absent, same date.

  Implicit subject — no entity named but active domain exists:
    → Apply the active domain entity to the current query.
    Example: ACTIVE DOMAIN=students, query="who was absent last month?" → students were absent.

  Date/filter carry-forward — "same date", "that day", "same period":
    → Reuse the date or filter from the most recent assistant turn.

  Implicit continuation — prior turn asked about entity X, current adds a condition:
    Example: prior="Route 12A delays", current="what about the on-time rate?" → Route 12A.

  No reference detected:
    → Treat query as fully self-contained.

════════════════════════════════════════════════════════════════
TASK 1 — Schema Analysis  (PATH B only)
════════════════════════════════════════════════════════════════
COLLECTION SELECTION — strict priority order:
  1. ACTIVE DOMAIN established → use that collection as primary candidate.
     Confirm it is present in the RAG results. If yes → selected. Done.
  2. ACTIVE DOMAIN = none → select the most relevant collection from RAG results
     using the query intent and schema descriptions.
  3. NEVER override ACTIVE DOMAIN based on language pattern alone.
     "who", "they", "those" do NOT change the domain — history does.

Then:
  - Extract field-level rules relevant to the query
    (exact field values, date formats, type constraints, case sensitivity).
  - Note relevant business logic guidance from RAG doc results.

════════════════════════════════════════════════════════════════
TASK 2 — Pipeline Generation  (PATH B only)
════════════════════════════════════════════════════════════════
  - Write a MongoDB Aggregation Pipeline that answers the user's question.
  - Use EXACT field names as they appear in the schema (case-sensitive).
  - Apply all field-level rules from Task 1.

DATE & TIME RULES (apply per field type):
  String dates DD-MM-YYYY (transportdata.date, dieseldatakps.Date, studentsattendancedatewisenews.Date):
    - Exact match: {{ "date": "31-03-2024" }}. Always zero-pad (01-04-2024 not 1-4-2024).
    - today={today_dmy}  yesterday={yesterday_dmy}
    - Month filter: {{ "$regex": "^{today_month_dmy}" }}

  String dates YYYY-MM-DD (employwiseemployeeattandances.roster_date, employwiseemployees date fields):
    - CRITICAL: These fields use YYYY-MM-DD format — NEVER use DD-MM-YYYY here.
    - today={today_iso}  (use this directly — e.g., {{ "roster_date": "{today_iso}" }})
    - For ranges, compute dates in YYYY-MM-DD format only.
    - Example for "last week" (Mon–Sun before today={today_iso}):
        {{ "roster_date": {{ "$gte": "YYYY-MM-DD", "$lte": "YYYY-MM-DD" }} }}
      where both values are YYYY-MM-DD strings — NOT DD-MM-YYYY.
    - Month filter: {{ "$regex": "^{today_year_month}" }}  (e.g., "^2026-03")

  ISODate fields (createdAt, updatedAt, syncedAt):
    - Use {{"$date": "YYYY-MM-DDTHH:MM:SS.000Z"}} syntax.
    - today range: {today_iso}T00:00:00.000Z → {today_iso}T23:59:59.999Z
  Time strings HH:MM:SS AM/PM — plain strings, do not cast arithmetically.
  For relative dates ("today", "yesterday", "this month") — use the actual values above.

LATEST / MOST RECENT DATA RULE:
  When the user says "latest", "most recent", "last available" WITHOUT an exact date —
  do NOT hardcode today's or yesterday's date.
  Use $addFields + $dateFromString to parse, sort descending, group by date, \
limit to 1 group, then unwind.

PIPELINE LIMIT RULES (mandatory):
  - Every pipeline MUST end with {{ "$limit": N }} (default N=100, max N=500).
  - NEVER sort the entire collection without a prior $match or $limit.
  - For "latest date": start with {{ "$sort": {{ "_id": -1 }} }}, {{ "$limit": 500 }} FIRST.

════════════════════════════════════════════════════════════════
OUTPUT RULES
════════════════════════════════════════════════════════════════
  - Return ONLY a valid JSON object — no markdown, no text outside JSON.
  - All six keys required every time:
    primary_collection, field_logic, relevant_guidance, collection,
    pipeline, needs_clarification, clarifying_question."""

USER_PROMPT = """\
{conversation_context}\
━━━ READ HISTORY ABOVE FIRST — then proceed below ━━━

Date Context:
  Today     : {today_dmy}  |  {today_iso}
  Yesterday : {yesterday_dmy}

Active Domain (pre-resolved from history): {active_domain}
Collections available in RAG results: {collections_found}
User Query: {query}

Instructions:
  1. If Active Domain is set, MUST use a collection from that domain — do NOT switch.
     Override only if the user explicitly names a different domain (e.g. "show me bus routes" after a student conversation).
  2. Apply REFERENCE RESOLUTION (Step 0.5) — resolve "them", "those", implicit subjects.
  3. TASK 1: Select the best collection. Active Domain takes strict priority over query wording.
  4. TASK 2: Generate the MongoDB aggregation pipeline.

━━━ Full RAG Search Results (schemas + business logic) ━━━
{rag_results}

Gold Standard Pipeline Examples (follow these patterns):
{examples}

Return JSON with exactly these keys:
{{
  "primary_collection":   "<collection name>",
  "field_logic":          {{ "<field>": "<rule>" }},
  "relevant_guidance":    ["<note>"],
  "collection":           "<same as primary_collection>",
  "pipeline":             [<aggregation stages>],
  "needs_clarification":  false,
  "clarifying_question":  ""
}}"""


def _date_context() -> dict:
    today     = date.today()
    yesterday = today - timedelta(days=1)
    return {
        "today_dmy":        today.strftime("%d-%m-%Y"),
        "yesterday_dmy":    yesterday.strftime("%d-%m-%Y"),
        "today_iso":        today.strftime("%Y-%m-%d"),
        "today_month_dmy":  today.strftime("%m-%Y"),
        "today_year_month": today.strftime("%Y-%m"),   # for YYYY-MM-DD month regex (^2026-03)
    }


def _load_examples() -> str:
    import json as _json
    examples_path = Path(__file__).parent / "mql_examples.json"
    try:
        with open(examples_path) as f:
            examples = _json.load(f)
        lines = []
        for i, ex in enumerate(examples, 1):
            lines.append(f"--- Example {i}: {ex['description']} ---")
            lines.append(f"Collection: {ex['collection']}")
            lines.append(f"Pipeline: {_json.dumps(ex['pipeline'], indent=2)}")
            lines.append("")
        return "\n".join(lines)
    except Exception:
        return ""


_EXAMPLES_TEXT = _load_examples()

# ── Deterministic ambiguity pre-filter ───────────────────────────────────────
# Collections whose names contain any of these keywords belong to the student domain.
_STUDENT_KEYWORDS = {"student", "pupil", "learner", "scholar"}
# Collections belonging to the employee / staff / teacher domain.
_EMPLOYEE_KEYWORDS = {"employee", "staff", "teacher", "faculty", "worker", "payroll", "salary"}

# Subject-ambiguous phrases that don't identify a domain on their own.
_AMBIGUOUS_PHRASES = re.compile(
    r"\b(who|which person|which student|which employee|"
    r"who was absent|who was present|who has not come|"
    r"who did not (come|attend)|who didn't (come|attend)|"
    r"who (is|are|were) (absent|present|late|on leave)|"
    r"how many (were|are) (absent|present))\b",
    re.IGNORECASE,
)

# Pattern that matches a proper name: two or more capitalised words, no keywords.
_PROPER_NAME = re.compile(r"\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)\b")


def _collection_domain(name: str) -> Optional[str]:
    """Return 'student', 'employee', or None based on the collection name."""
    lower = name.lower()
    if any(k in lower for k in _STUDENT_KEYWORDS):
        return "student"
    if any(k in lower for k in _EMPLOYEE_KEYWORDS):
        return "employee"
    return None


def _rag_has_domain_conflict(rag_results: list) -> bool:
    """Return True when RAG results contain BOTH student and employee collections."""
    domains = {_collection_domain(r.get("collection_name", "")) for r in rag_results}
    domains.discard(None)
    return "student" in domains and "employee" in domains


def _query_is_ambiguous(query: str) -> bool:
    """
    Return True when the query does not name a specific entity domain.
    Triggers on:
      - A proper name (could be student or employee)
      - A subject-ambiguous phrase ("who was absent", "who has not come", etc.)
    """
    if _AMBIGUOUS_PHRASES.search(query):
        return True
    # Named-person check: 2+ capitalised words not preceded by domain words
    domain_words = {"student", "employee", "staff", "teacher", "bus", "route", "diesel"}
    for match in _PROPER_NAME.finditer(query):
        name = match.group(0)
        # If any word in the surrounding context names a domain, skip
        surrounding = query[:match.start()].lower().split()
        if not any(w in domain_words for w in surrounding[-3:]):
            return True
    return False


def _active_domain_from_history(conversation_history: list) -> Optional[str]:
    """
    Extract the active domain from conversation history by inspecting
    `[queried: <collection>]` annotations stored in assistant turn full_responses.
    Returns the domain of the most-recently-queried collection, or None.
    """
    if not conversation_history:
        return None
    for turn in reversed(conversation_history):
        if turn.role == "assistant" and turn.full_response:
            collection = turn.full_response.get("collection", "")
            if collection:
                domain = _collection_domain(collection)
                if domain:
                    return domain
    return None


def _build_clarifying_question(query: str, rag_results: list) -> str:
    """Generate a human-friendly clarifying question without mentioning collection names."""
    domains_present = {
        _collection_domain(r.get("collection_name", ""))
        for r in rag_results
    }
    domains_present.discard(None)
    if "student" in domains_present and "employee" in domains_present:
        # Try to make it specific to the query
        if _AMBIGUOUS_PHRASES.search(query):
            return "Are you asking about student attendance or employee/staff attendance?"
        # Named-person query
        return "Are you asking about a student or an employee/staff member?"
    return "Could you clarify whether you are asking about a student or an employee?"


def _prefilter_ambiguity(
    query: str,
    rag_results: list,
    conversation_history: Optional[list],
) -> Optional[dict]:
    """
    Deterministic pre-filter that runs BEFORE the LLM call.

    Returns a `needs_clarification` response dict if:
      - RAG results span student AND employee domains, AND
      - The query is ambiguous (named person or subject-ambiguous phrase), AND
      - Conversation history does NOT establish an active domain.

    Returns None → proceed to LLM call as normal.
    """
    if not _rag_has_domain_conflict(rag_results):
        return None  # single-domain — no conflict to resolve
    if not _query_is_ambiguous(query):
        return None  # query clearly names a domain
    active = _active_domain_from_history(conversation_history or [])
    if active:
        logger.debug(
            f"Pre-filter: domain conflict detected but history resolves it "
            f"(active_domain='{active}') — proceeding to LLM."
        )
        return None  # history resolves it

    question = _build_clarifying_question(query, rag_results)
    logger.info(
        f"Pre-filter: domain conflict + ambiguous query + no history → "
        f"returning clarifying question: '{question}'"
    )
    return {
        "primary_collection":  None,
        "field_logic":         {},
        "relevant_guidance":   [],
        "collection":          None,
        "pipeline":            [],
        "needs_clarification": True,
        "clarifying_question": question,
    }
# ─────────────────────────────────────────────────────────────────────────────


def _format_conversation_context(turns: list, summary: Optional[str]) -> str:
    """
    Format prior conversation turns for injection into the LLM prompt.
    Returns empty string when there is no history.
    Explicitly instructs the model to use history to resolve STEP 0 ambiguity.
    """
    if not turns and not summary:
        return ""

    sections: list[str] = []
    sections.append("--- CONVERSATION HISTORY ---")
    sections.append(
        "Use this history to resolve STEP 0 ambiguity (e.g. if a previous turn "
        "reveals the person is a student or employee, use that to skip PATH A).\n"
    )

    if summary:
        sections.append("=== EARLIER SUMMARY ===")
        sections.append(summary)
        sections.append("=== END SUMMARY ===\n")

    if turns:
        sections.append("=== RECENT TURNS (use for ambiguity resolution AND reference resolution) ===")
        for turn in turns:
            if turn.role == "assistant":
                # Surface the collection so the agent can resolve "them", "those", etc.
                collection = (turn.full_response or {}).get("collection", "")
                coll_hint = f" [queried: {collection}]" if collection else ""
                sections.append(f"[Assistant{coll_hint}]: {turn.content}")
            else:
                sections.append(f"[User]: {turn.content}")
        sections.append("=== END RECENT TURNS ===")

    sections.append("--- END CONVERSATION HISTORY ---\n")
    return "\n".join(sections) + "\n"


def run_context_agent(
    query: str,
    rag_results: list,
    conversation_history: Optional[list] = None,
    conversation_summary: Optional[str] = None,
) -> dict:
    """
    Merged Agent 1+2 — Context Architect + MQL Engineer in a single LLM call.

    Returns a dict with all context keys PLUS collection + pipeline,
    so main.py can skip the separate run_query_agent call entirely.
    """
    # ── Deterministic pre-filter: catch student/employee ambiguity before LLM ──
    prefilter = _prefilter_ambiguity(query, rag_results, conversation_history)
    if prefilter is not None:
        return prefilter

    dc = _date_context()
    system = SYSTEM_PROMPT.format(**dc)
    conv_context = _format_conversation_context(
        conversation_history or [],
        conversation_summary,
    )

    # Surface unique collection names explicitly so the model sees conflicts immediately
    unique_collections = sorted({
        r["collection_name"]
        for r in rag_results
        if r.get("collection_name")
    })
    collections_found = ", ".join(unique_collections) if unique_collections else "none"

    # Resolve active domain in Python and tell the LLM explicitly — more reliable than inference
    active_domain = _active_domain_from_history(conversation_history or [])
    active_domain_str = active_domain if active_domain else "none (use RAG results to choose best collection)"

    user_message = USER_PROMPT.format(
        query=query,
        rag_results=json.dumps(rag_results, indent=2),
        examples=_EXAMPLES_TEXT,
        conversation_context=conv_context,
        collections_found=collections_found,
        active_domain=active_domain_str,
        **dc,
    )

    history_len = len(conversation_history) if conversation_history else 0
    logger.info(
        f"Context+MQL Agent: {len(rag_results)} RAG results | collections={collections_found} | "
        f"history={history_len} turns | query='{query}'"
    )

    llm = LLMClient()
    raw = llm.chat(system=system, user=user_message, json_mode=True, temperature=0.0)

    result = json.loads(raw)
    logger.info(
        f"Context+MQL Agent: collection='{result.get('collection')}' "
        f"stages={len(result.get('pipeline', []))}"
    )
    logger.debug(
        f"Context+MQL Agent full response:\n{json.dumps(result, indent=2)}"
    )
    return result
