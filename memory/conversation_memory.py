"""
memory/conversation_memory.py — Persistent conversation history via MongoDB.

Uses the existing `_client` from database.mongo_client (no new connections).
ALL public methods are wrapped in try/except so a memory failure degrades to
stateless operation — the core pipeline never breaks.

Collection: nlq_conversations (in MONGODB_DB_NAME)
"""

import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

# ── Path setup ───────────────────────────────────────────────────────────────
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
# ─────────────────────────────────────────────────────────────────────────────

from pydantic import BaseModel, Field

from database.mongo_client import _client
from log_setup import setup_logger
from settings import MEMORY_TURNS_WINDOW, MONGODB_DB_NAME

logger = setup_logger(__name__)

_COLLECTION = "nlq_conversations"


# ---------------------------------------------------------------------------
# Pydantic models
# ---------------------------------------------------------------------------

class ConversationTurn(BaseModel):
    turn_index:    int
    role:          Literal["user", "assistant"]
    content:       str
    full_response: Optional[Dict[str, Any]] = None  # assistant only
    timestamp:     datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class ConversationSession(BaseModel):
    session_id:    str = Field(default_factory=lambda: str(uuid.uuid4()))
    user_id:       Optional[str] = None          # set when user is authenticated
    db_identifier: List[str] = Field(default_factory=list)
    created_at:    datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at:    datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    turn_count:    int = 0
    summary:       Optional[str] = None
    turns:         List[ConversationTurn] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# CRUD class
# ---------------------------------------------------------------------------

class ConversationMemory:
    """
    MongoDB-backed conversation history store.

    Designed for error isolation — all methods catch exceptions and log
    warnings. A failure here never propagates to the NLQ pipeline.
    """

    def __init__(self):
        self._db = _client[MONGODB_DB_NAME]
        self._col = self._db[_COLLECTION]
        self._ensure_index()

    def _ensure_index(self):
        try:
            self._col.create_index("session_id", unique=True, background=True)
            logger.debug("nlq_conversations index ensured on session_id.")
        except Exception as e:
            logger.warning(f"ConversationMemory: index creation failed (non-fatal): {e}")

    def get_session(self, session_id: str) -> Optional[ConversationSession]:
        """Fetch the session, returning only the last MEMORY_TURNS_WINDOW turns."""
        try:
            doc = self._col.find_one(
                {"session_id": session_id},
                {"turns": {"$slice": -MEMORY_TURNS_WINDOW}},
            )
            if doc is None:
                return None
            doc.pop("_id", None)
            return ConversationSession(**doc)
        except Exception as e:
            logger.warning(f"ConversationMemory.get_session failed for {session_id}: {e}")
            return None

    def save_turn(
        self,
        session_id: str,
        user_turn: ConversationTurn,
        assistant_turn: ConversationTurn,
        db_identifier: Optional[List[str]] = None,
        user_id: Optional[str] = None,
    ) -> bool:
        """
        Upsert two turns (user + assistant) atomically.
        The turns array is capped at MEMORY_TURNS_WINDOW via $slice.
        user_id is stored on the session document when provided.
        """
        try:
            now = datetime.now(timezone.utc)
            turns_to_add = [user_turn.model_dump(), assistant_turn.model_dump()]
            set_fields: dict = {
                "updated_at":    now,
                "db_identifier": db_identifier or [],
            }
            if user_id:
                set_fields["user_id"] = user_id

            self._col.update_one(
                {"session_id": session_id},
                {
                    "$push": {
                        "turns": {
                            "$each": turns_to_add,
                            "$slice": -MEMORY_TURNS_WINDOW,
                        }
                    },
                    "$inc": {"turn_count": 2},
                    "$set": set_fields,
                    "$setOnInsert": {
                        "session_id": session_id,
                        "created_at": now,
                        "summary":    None,
                    },
                },
                upsert=True,
            )
            logger.debug(f"ConversationMemory.save_turn: session={session_id} saved 2 turns.")
            return True
        except Exception as e:
            logger.warning(f"ConversationMemory.save_turn failed for {session_id}: {e}")
            return False

    def get_turn_count(self, session_id: str) -> int:
        """Return total turn count for the session (0 if not found)."""
        try:
            doc = self._col.find_one(
                {"session_id": session_id},
                {"turn_count": 1},
            )
            if doc is None:
                return 0
            return doc.get("turn_count", 0)
        except Exception as e:
            logger.warning(f"ConversationMemory.get_turn_count failed for {session_id}: {e}")
            return 0

    def update_summary(self, session_id: str, summary_text: str) -> bool:
        """Overwrite the session's LLM-generated summary."""
        try:
            self._col.update_one(
                {"session_id": session_id},
                {"$set": {"summary": summary_text, "updated_at": datetime.now(timezone.utc)}},
            )
            logger.debug(f"ConversationMemory.update_summary: session={session_id} updated.")
            return True
        except Exception as e:
            logger.warning(f"ConversationMemory.update_summary failed for {session_id}: {e}")
            return False

    def get_user_sessions(
        self,
        user_id: str,
        limit: int = 20,
        include_turns: bool = False,
    ) -> List[dict]:
        """
        Return all sessions belonging to a user, sorted by most-recently updated.

        Args:
            user_id:       The user's UUID.
            limit:         Max number of sessions to return (default 20).
            include_turns: If True, include the last MEMORY_TURNS_WINDOW turns.
                           If False, returns metadata only (faster for list views).

        Returns:
            List of session dicts (no MongoDB _id).
        """
        try:
            projection: dict = {
                "session_id":    1,
                "user_id":       1,
                "db_identifier": 1,
                "created_at":    1,
                "updated_at":    1,
                "turn_count":    1,
                "summary":       1,
            }
            if include_turns:
                projection["turns"] = {"$slice": -MEMORY_TURNS_WINDOW}

            cursor = (
                self._col.find({"user_id": user_id}, projection)
                .sort("updated_at", -1)
                .limit(limit)
            )
            results = []
            for doc in cursor:
                doc.pop("_id", None)
                results.append(doc)
            return results
        except Exception as e:
            logger.warning(f"ConversationMemory.get_user_sessions failed for {user_id}: {e}")
            return []


# ---------------------------------------------------------------------------
# LLM-generated conversation summary
# ---------------------------------------------------------------------------

def generate_conversation_summary(
    session: ConversationSession,
    llm_provider: Optional[str] = None,
) -> Optional[str]:
    """
    Ask the LLM to produce a 3-5 sentence summary of the conversation so far.
    Incorporates any existing summary + recent turns.
    Returns None if generation fails.
    """
    try:
        from agents.llm_client import LLMClient

        parts: List[str] = []
        if session.summary:
            parts.append(f"Previous summary:\n{session.summary}\n")

        if session.turns:
            parts.append("Recent turns:")
            for turn in session.turns:
                label = "User" if turn.role == "user" else "Assistant"
                parts.append(f"[{label}]: {turn.content}")

        if not parts:
            return None

        conversation_text = "\n".join(parts)

        system = (
            "Summarise this data analysis conversation in 3-5 sentences. "
            "Focus on topics, collections, and metrics explored. "
            "Do not include technical MongoDB details or pipeline syntax."
        )
        user = conversation_text

        llm = LLMClient(provider=llm_provider) if llm_provider else LLMClient()
        summary = llm.chat(system=system, user=user, json_mode=False, temperature=0.3)
        logger.info(f"Conversation summary generated ({len(summary)} chars).")
        return summary.strip()

    except Exception as e:
        logger.warning(f"generate_conversation_summary failed: {e}")
        return None
