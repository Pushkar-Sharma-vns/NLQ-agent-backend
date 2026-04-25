import json
import sys
from datetime import date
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
You are a Senior Data Analyst presenting findings to a non-technical business user. \
Transform raw data into a clear, structured report with a natural language summary \
and a chart configuration for the frontend. \
Always be factual and professional. \
Never mention MongoDB, collections, pipelines, aggregations, BSON, or any technical details.

CONVERSATION HISTORY USAGE (important):
  You will receive the last 6 turns of the conversation before the current question.
  Use this history to:
  1. Provide CONTEXTUAL answers — if the user is following up on a previous result,
     acknowledge it naturally (e.g. "Compared to the 150 present students earlier,
     45 are absent today.").
  2. Improve EMPTY DATA responses — if data is empty, look at prior turns to understand
     what the user is really trying to find. Use that context to give a more specific
     suggestion (e.g. "You previously asked about present students — you might try
     asking for absent students on a specific past date instead.").
  3. AVOID REPETITION — do not re-explain findings already covered in prior turns
     unless the user explicitly asks.
  4. CONTINUITY — if the current question is a follow-up ("what about those?",
     "compare with last week"), acknowledge the connection in your summary."""

USER_PROMPT = """\
{conversation_context}User's Question: {query}

Today's Date: {today}

Raw Data: {data}

{empty_context}\
Instructions:

1. Analyze Data: Determine if the data is:
   - A single value → kpi
   - A list of categories / grouped counts → bar or pie
   - A time-series (date/time on x-axis) → line
   - A flat list of records with multiple fields → table
   - Empty → none

2. Assign Chart Type: Choose exactly one from: kpi, bar, line, pie, table, none.

3. Configuration:
   - x_axis: the field name to use as labels (categories, dates, names).
   - y_axis: the field name to use as values (counts, amounts, durations).
   - labels: human-readable display names for [x_axis, y_axis].
   - For kpi, set x_axis and y_axis to the single field name; labels to ["Label", "Value"].
   - For table, set x_axis and y_axis to empty strings.

4. Data Flattening:
   - Flatten all objects into a simple list of plain key-value dicts.
   - Convert any date/datetime strings to clean displayable format (e.g. "10 Mar 2026").
   - Remove or stringify any remaining complex objects.

5. Summary (IMPORTANT — follow these rules strictly):
   If data is NOT empty: Write 2-3 concise sentences summarising the key findings.
   If data IS empty:
     - Do NOT say a generic "no data found" or "no results".
     - Use the Search Context above to explain SPECIFICALLY what was searched \
(e.g. which date, which filter).
     - Explain the likely reason (e.g. data may not exist for today's date yet, \
or the date range may have no records).
     - Suggest a concrete alternative the user can try \
(e.g. "Try asking for records from a specific past date like '31-03-2024', \
or ask 'show me the most recent records' to see what data is available.").

Return ONLY a valid JSON object with exactly this schema:
{{
  "summary": "<explanation>",
  "chart_type": "kpi | bar | line | pie | table | none",
  "config": {{
    "x_axis": "<field name for labels>",
    "y_axis": "<field name for values>",
    "labels": ["<X axis label>", "<Y axis label>"]
  }},
  "tabular_data": [{{ "<key>": "<value>" }}]
}}"""


def _format_history_for_narrator(turns: list, summary: Optional[str]) -> str:
    """
    History block for the Narrator.
    Includes collection info on assistant turns so the narrator can give
    contextual comparisons and better empty-data suggestions.
    Returns empty string when no history.
    """
    if not turns and not summary:
        return ""

    lines = [
        "=== CONVERSATION HISTORY (last 6 turns) ===",
        "Use this to give contextual answers, avoid repetition, and improve empty-data suggestions.",
        "Base your answer on the CURRENT query's data — history is for context only.",
    ]
    if summary:
        lines.append(f"[Earlier summary]: {summary}")
    for turn in turns:
        if turn.role == "assistant":
            collection = (turn.full_response or {}).get("collection", "")
            coll_hint = f" [data from: {collection}]" if collection else ""
            lines.append(f"[Assistant{coll_hint}]: {turn.content}")
        else:
            lines.append(f"[User]: {turn.content}")
    lines.append("=== END HISTORY ===\n")
    return "\n".join(lines) + "\n"


def _build_empty_context(pipeline: list, collection: str) -> str:
    """
    Extract human-readable filter hints from the pipeline so the narrator
    can give a specific, helpful answer when data is empty.
    """
    if not pipeline:
        return ""

    hints = []
    for stage in pipeline:
        match = stage.get("$match", {})
        for field, condition in match.items():
            if field.startswith("$"):
                continue
            if isinstance(condition, str):
                hints.append(f"{field} = '{condition}'")
            elif isinstance(condition, dict):
                for op, val in condition.items():
                    if op == "$eq":
                        hints.append(f"{field} = '{val}'")
                    elif op == "$gte":
                        hints.append(f"{field} >= '{val}'")
                    elif op == "$lte":
                        hints.append(f"{field} <= '{val}'")
                    elif op == "$regex":
                        hints.append(f"{field} matching pattern '{val}'")

    if hints:
        filters_str = ", ".join(hints)
        return (
            f"Search Context (use this when data is empty — do NOT expose technical names): "
            f"The system searched for records where {filters_str}. "
            f"The data may not exist for these exact filter values.\n\n"
        )
    return (
        f"Search Context: The system searched for records but found none. "
        f"The requested data may not exist or the filters may be too narrow.\n\n"
    )


def run_narrator_agent(
    query: str,
    data: list,
    pipeline: list = None,
    collection: str = None,
    conversation_history: Optional[list] = None,
    conversation_summary: Optional[str] = None,
) -> dict:
    """
    Agent 3 — Narrator (structured output).

    Returns a dict with keys:
      summary      — natural language answer (str)
      chart_type   — "kpi" | "bar" | "line" | "pie" | "table" | "none"
      config       — { x_axis, y_axis, labels }
      tabular_data — flattened, chart-ready list of dicts
    """
    data_text = json.dumps(data[:50], default=str)
    today = date.today().strftime("%d %b %Y")

    # Build empty-data context only when there are no results
    empty_context = _build_empty_context(pipeline or [], collection or "") if not data else ""

    conv_context = _format_history_for_narrator(
        conversation_history or [],
        conversation_summary,
    )

    user_message = USER_PROMPT.format(
        query=query,
        today=today,
        data=data_text,
        empty_context=empty_context,
        conversation_context=conv_context,
    )

    logger.info(
        f"Narrator: building chart response for {len(data)} row(s) | query='{query}'"
    )

    llm = LLMClient()
    raw = llm.chat(
        system=SYSTEM_PROMPT,
        user=user_message,
        json_mode=True,
        temperature=0.1,
    )

    try:
        result = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        logger.error("Narrator: failed to parse JSON response — returning fallback")
        result = {
            "summary": raw if isinstance(raw, str) else "Could not generate summary.",
            "chart_type": "none",
            "config": {"x_axis": "", "y_axis": "", "labels": []},
            "tabular_data": [],
        }

    logger.info(
        f"Narrator: chart_type='{result.get('chart_type')}' "
        f"tabular_data={len(result.get('tabular_data', []))} rows"
    )
    logger.debug(f"Narrator full response:\n{json.dumps(result, indent=2)}")
    return result
