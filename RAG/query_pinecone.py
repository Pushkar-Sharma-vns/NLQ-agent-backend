import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional

# ── Path setup ───────────────────────────────────────────────────────────────
# RAG/ is one level below the project root. Adding the project root to sys.path
# lets us import main.py (the orchestrator) which lives at the root.
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
# ─────────────────────────────────────────────────────────────────────────────

from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException, BackgroundTasks, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# from db_schema import SchemaIngestion  # DB tracking disabled for testing
from auth.auth_handler import (
    create_access_token,
    get_current_user,
    get_optional_user,
    hash_password,
    verify_password,
)
from database.mongo_client import _shutdown as _mongo_shutdown
from database.user_model import UserCreate, UserDB, UserInDB, UserLogin, UserResponse
from log_setup import setup_logger
from main import process_nlq
from memory.conversation_memory import (
    ConversationMemory,
    ConversationTurn,
    generate_conversation_summary,
)
from process_and_ingest import process_and_ingest_task
from settings import MEMORY_SUMMARY_THRESHOLD

load_dotenv()

logger = setup_logger(__name__)

# Module-level singletons — reused across requests
_mem     = ConversationMemory()
_user_db = UserDB()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup and shutdown lifecycle handler."""
    logger.info("Server starting up.")
    yield
    # Shutdown — close MongoDB connection pool cleanly before process exits
    _mongo_shutdown()
    logger.info("Server shutdown complete.")


app = FastAPI(lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Pydantic models
# ---------------------------------------------------------------------------

class QueryFilters(BaseModel):
    """
    All filter fields map directly to Pinecone metadata on ingested vectors.

    Required:
      db_identifier   — list of ingestion-batch UUIDs to scope the search.

    Optional (pass one or more to narrow retrieval):
      collection_name — lock RAG pass 1 to a specific MongoDB collection
                        (e.g. "transportdata", "students").
                        Use when the caller already knows the target collection.

    Not forwarded to the pipeline (handled internally):
      knowledge_type  — the orchestrator always fetches both "ddl" and "doc"
                        in separate passes; no need to set this manually.
    """
    db_identifier:   List[str]
    collection_name: Optional[str] = None   # e.g. "transportdata"
    knowledge_type:  Optional[str] = None   # reserved — not forwarded
    session_id:      Optional[str] = None   # auto-generated if absent


class QueryInput(BaseModel):
    question: str
    filters: QueryFilters


# ---------------------------------------------------------------------------
# POST /process_query  — NLQ pipeline entry point
# ---------------------------------------------------------------------------

@app.post("/process_query")
async def process_query(
    input: QueryInput,
    current_user: Optional[UserResponse] = Depends(get_optional_user),
):
    """
    Run the full NLQ pipeline for a user question:
      RAG → Context Architect → MQL Engineer → MongoDB Executor → Narrator

    Response:
      {
        "answer":          str   — natural language answer,
        "collection":      str   — MongoDB collection queried,
        "pipeline":        list  — aggregation pipeline used,
        "data":            list  — raw result documents,
        "context":         dict  — schema + field-logic context,
        "execution_error": str   — only present if self-correction also failed
      }
    """
    t_start = time.perf_counter()
    try:
        question        = input.question
        db_identifiers  = input.filters.db_identifier
        collection_name = input.filters.collection_name
        session_id      = input.filters.session_id or str(uuid.uuid4())

        # Use the authenticated user's school db; fall back to default when unauthenticated.
        db_name   = current_user.db_name if current_user else None
        user_id   = current_user.user_id  if current_user else None

        logger.info(
            f"POST /process_query | question='{question}' | "
            f"db_identifiers={db_identifiers} | collection_name={collection_name} | "
            f"session_id={session_id} | user={current_user.username if current_user else 'anonymous'} | "
            f"db={db_name or 'default'}"
        )

        # ── Step 1: Load conversation history (memory failure → stateless) ──
        conversation_history = []
        conversation_summary = None
        try:
            session = _mem.get_session(session_id)
            if session:
                conversation_history = session.turns
                conversation_summary = session.summary
                logger.debug(
                    f"Loaded session {session_id}: "
                    f"{len(conversation_history)} turns, summary={'yes' if conversation_summary else 'no'}"
                )
        except Exception as mem_load_err:
            logger.warning(f"Memory load failed (stateless fallback): {mem_load_err}")

        # ── Step 2: Run the NLQ pipeline ────────────────────────────────────
        result = await process_nlq(
            question,
            db_identifiers,
            collection_name=collection_name,
            conversation_history=conversation_history,
            conversation_summary=conversation_summary,
            db_name=db_name,
        )

        # ── Step 3: Persist turns + optional summary ─────────────────────────
        try:
            current_count = _mem.get_turn_count(session_id)

            user_turn = ConversationTurn(
                turn_index=current_count,
                role="user",
                content=question,
                timestamp=datetime.now(timezone.utc),
            )
            assistant_turn = ConversationTurn(
                turn_index=current_count + 1,
                role="assistant",
                content=result.get("answer", ""),
                full_response={
                    "summary":      result.get("answer", ""),
                    "chart_type":   result.get("chart_type", "none"),
                    "config":       result.get("config", {}),
                    "tabular_data": result.get("tabular_data", []),
                    "collection":   result.get("collection"),
                    "pipeline":     result.get("pipeline", []),
                },
                timestamp=datetime.now(timezone.utc),
            )
            _mem.save_turn(session_id, user_turn, assistant_turn, db_identifiers, user_id=user_id)

            new_count = current_count + 2
            if new_count >= MEMORY_SUMMARY_THRESHOLD and new_count % 2 == 0:
                fresh_session = _mem.get_session(session_id)
                if fresh_session:
                    summary_text = generate_conversation_summary(fresh_session)
                    if summary_text:
                        _mem.update_summary(session_id, summary_text)
                        logger.info(f"Conversation summary updated for session {session_id}.")
        except Exception as mem_save_err:
            logger.warning(f"Memory save failed (non-fatal): {mem_save_err}")

        elapsed = time.perf_counter() - t_start
        logger.info(f"POST /process_query completed in {elapsed:.2f}s")
        result["response_time_s"] = round(elapsed, 2)
        result["session_id"] = session_id
        return result

    except RuntimeError as e:
        logger.error(f"/process_query failed in {time.perf_counter()-t_start:.2f}s: {e}")
        raise HTTPException(status_code=500, detail=str(e))
    except Exception as e:
        logger.error(f"/process_query error in {time.perf_counter()-t_start:.2f}s: {e}")
        raise HTTPException(status_code=400, detail=str(e))


# ---------------------------------------------------------------------------
# POST /ingest-schema
# ---------------------------------------------------------------------------

@app.post("/ingest-schema")
async def ingest_schema(background_tasks: BackgroundTasks):
    """
    Trigger ingestion of MongoDB collection schemas from ddl_store.json
    and doc_store.json into Pinecone.
    """
    db_identifier = str(uuid.uuid4())
    logger.info(f"Schema ingestion started. db_identifier={db_identifier}")

    background_tasks.add_task(_run_ingestion_task, db_identifier)

    return {
        "message": "Schema ingestion started in the background.",
        "db_identifier": db_identifier,
    }


async def _run_ingestion_task(db_identifier: str):
    try:
        await process_and_ingest_task(db_identifier)
    except Exception as e:
        logger.error(f"Ingestion task failed for db_identifier={db_identifier}: {e}")


# ---------------------------------------------------------------------------
# GET /ingested-collections
# ---------------------------------------------------------------------------

@app.get("/ingested-collections")
async def get_ingested_collections():
    """Return all successfully ingested schema batches. (DB tracking disabled)"""
    # [DB DISABLED] SchemaIngestion queries bypassed for testing
    return {"collections": [], "count": 0, "note": "DB tracking disabled"}


# ---------------------------------------------------------------------------
# POST /auth/register
# ---------------------------------------------------------------------------

@app.post("/auth/register", status_code=status.HTTP_201_CREATED)
async def register(payload: UserCreate):
    """
    Create a new user account.

    Request:
      { "username": "alice", "email": "alice@kps.edu", "password": "...",
        "school": "KPS", "role": "viewer" }

    Response:
      { "message": "User created.", "user_id": "..." }
    """
    if _user_db.username_exists(payload.username):
        raise HTTPException(status_code=400, detail="Username already taken.")
    if _user_db.email_exists(payload.email):
        raise HTTPException(status_code=400, detail="Email already registered.")

    user_in_db = UserInDB(
        username=payload.username,
        email=payload.email,
        password_hash=hash_password(payload.password),
        school=payload.school,
        role=payload.role,
    )
    ok = _user_db.create_user(user_in_db)
    if not ok:
        raise HTTPException(status_code=500, detail="Failed to create user.")

    logger.info(f"Registered user: {payload.username!r} school={payload.school}")
    return {"message": "User created.", "user_id": user_in_db.user_id}


# ---------------------------------------------------------------------------
# POST /auth/login
# ---------------------------------------------------------------------------

@app.post("/auth/login")
async def login(payload: UserLogin):
    """
    Authenticate and return a JWT access token.

    Request:  { "username": "alice", "password": "..." }
    Response: { "access_token": "...", "token_type": "bearer", "user": {...} }
    """
    user = _user_db.get_by_username(payload.username)
    if not user or not verify_password(payload.password, user.password_hash):
        raise HTTPException(status_code=401, detail="Invalid username or password.")
    if not user.is_active:
        raise HTTPException(status_code=403, detail="Account is inactive.")

    _user_db.update_last_login(user.user_id)
    token = create_access_token(
        user_id=user.user_id,
        username=user.username,
        school=user.school,
        role=user.role,
    )
    logger.info(f"Login: {user.username!r} school={user.school}")
    return {
        "access_token": token,
        "token_type":   "bearer",
        "user": {
            "user_id":  user.user_id,
            "username": user.username,
            "email":    user.email,
            "school":   user.school,
            "role":     user.role,
        },
    }


# ---------------------------------------------------------------------------
# GET /auth/me
# ---------------------------------------------------------------------------

@app.get("/auth/me")
async def me(current_user: UserResponse = Depends(get_current_user)):
    """Return the currently authenticated user's profile."""
    return {
        "user_id":    current_user.user_id,
        "username":   current_user.username,
        "email":      current_user.email,
        "school":     current_user.school,
        "role":       current_user.role,
        "db_name":    current_user.db_name,
        "last_login": current_user.last_login,
    }


# ---------------------------------------------------------------------------
# GET /conversations — list all sessions for the authenticated user
# ---------------------------------------------------------------------------

@app.get("/conversations")
async def list_conversations(
    limit: int = 20,
    current_user: UserResponse = Depends(get_current_user),
):
    """
    Return metadata for all conversation sessions belonging to the authenticated user,
    sorted by most recently updated.

    Response:
      {
        "sessions": [
          {
            "session_id":    "...",
            "turn_count":    6,
            "summary":       "User asked about late bus routes...",
            "created_at":    "...",
            "updated_at":    "..."
          },
          ...
        ],
        "count": 3
      }
    """
    sessions = _mem.get_user_sessions(current_user.user_id, limit=limit, include_turns=False)
    return {"sessions": sessions, "count": len(sessions)}


# ---------------------------------------------------------------------------
# GET /conversations/{session_id} — full turn history for one session
# ---------------------------------------------------------------------------

@app.get("/conversations/{session_id}")
async def get_conversation(
    session_id: str,
    current_user: UserResponse = Depends(get_current_user),
):
    """
    Return the full turn history (last MEMORY_TURNS_WINDOW turns) for a
    specific session, scoped to the authenticated user.

    Returns 404 if the session does not belong to this user.
    """
    session = _mem.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found.")
    if session.user_id and session.user_id != current_user.user_id:
        raise HTTPException(status_code=403, detail="Access denied.")

    return {
        "session_id": session.session_id,
        "user_id":    session.user_id,
        "turn_count": session.turn_count,
        "summary":    session.summary,
        "created_at": session.created_at,
        "updated_at": session.updated_at,
        "turns": [t.model_dump() for t in session.turns],
    }
