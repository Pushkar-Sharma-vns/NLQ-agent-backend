import atexit
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# ── Path setup ───────────────────────────────────────────────────────────────
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
# ─────────────────────────────────────────────────────────────────────────────

from pymongo import MongoClient
from pymongo.errors import ConnectionFailure, NetworkTimeout, OperationFailure, PyMongoError

from log_setup import setup_logger
from settings import MONGODB_DB_NAME, MONGODB_URI

logger = setup_logger(__name__)


class MongoExecutionError(Exception):
    """Raised when a MongoDB aggregation pipeline fails."""
    pass


# ── Single persistent client — created ONCE, never reset on query errors ─────
# Resetting the client on every error was the root cause of connection leaks:
# old MongoClient objects were discarded without calling .close(), leaving
# their pool connections open in Atlas until the connection limit was hit.
#
# Rules:
#   - Query errors (OperationFailure)  → keep client, raise MongoExecutionError
#   - Connection errors (NetworkTimeout, ConnectionFailure) → close properly,
#     then reset so the next call reconnects with a fresh pool
if not MONGODB_URI:
    raise RuntimeError("MONGODB_URI environment variable is not set. Add it to your .env file.")

_client: MongoClient = MongoClient(
    MONGODB_URI,
    serverSelectionTimeoutMS=10_000,
    connectTimeoutMS=10_000,
    socketTimeoutMS=15_000,
    maxPoolSize=5,    # keep pool small — 1 worker, low concurrency
    minPoolSize=1,
    retryReads=True,
    retryWrites=True,
)
logger.info("MongoDB client initialised (persistent connection pool, maxPoolSize=5).")


def _shutdown():
    """Close the MongoDB connection pool cleanly on process exit."""
    global _client
    if _client is not None:
        try:
            _client.close()
            logger.info("MongoDB client closed (process shutdown).")
        except Exception:
            pass


atexit.register(_shutdown)


def _reset_client():
    """Properly close the current client and create a fresh one."""
    global _client
    try:
        _client.close()
        logger.info("MongoDB client closed (connection reset).")
    except Exception:
        pass
    _client = MongoClient(
        MONGODB_URI,
        serverSelectionTimeoutMS=10_000,
        connectTimeoutMS=10_000,
        socketTimeoutMS=15_000,
        maxPoolSize=5,
        minPoolSize=1,
        retryReads=True,
        retryWrites=True,
    )
    logger.info("MongoDB client recreated after connection error.")


def _convert_extended_json(obj: Any) -> Any:
    """
    Recursively convert MongoDB Extended JSON types to Python native types.
      {"$date": "..."}         → datetime
      {"$numberInt": "..."}    → int
      {"$numberDouble": "..."} → float
    """
    if isinstance(obj, dict):
        if "$date" in obj:
            date_str = obj["$date"]
            try:
                return datetime.fromisoformat(date_str.replace("Z", "+00:00"))
            except ValueError:
                return datetime.strptime(date_str[:10], "%Y-%m-%d").replace(
                    tzinfo=timezone.utc
                )
        if "$numberInt" in obj:
            return int(obj["$numberInt"])
        if "$numberDouble" in obj:
            return float(obj["$numberDouble"])
        return {k: _convert_extended_json(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [_convert_extended_json(item) for item in obj]
    return obj


_MAX_SAFE_RESULTS = 500  # hard cap — prevents memory errors on Atlas free tier


def _enforce_limit(pipeline: list) -> list:
    """
    Safety net: if the pipeline has no $limit anywhere, append one.
    This prevents QueryExceededMemoryLimitNoDiskUseAllowed on Atlas free tier.
    Also warns if a $sort appears before any $limit — the most dangerous pattern.
    """
    stage_types = [list(s.keys())[0] for s in pipeline if isinstance(s, dict) and s]
    has_limit = "$limit" in stage_types

    if not has_limit:
        logger.warning(
            f"Pipeline has no $limit — auto-appending {{$limit: {_MAX_SAFE_RESULTS}}} "
            f"to prevent memory errors. Stages: {stage_types}"
        )
        return pipeline + [{"$limit": _MAX_SAFE_RESULTS}]

    # Check for $sort before first $limit — log a warning but don't block
    first_limit_idx = next((i for i, s in enumerate(stage_types) if s == "$limit"), len(stage_types))
    sort_before_limit = any(s == "$sort" for s in stage_types[:first_limit_idx])
    if sort_before_limit:
        logger.warning(
            f"Pipeline has $sort before $limit — may hit 32 MB sort memory limit on Atlas free tier. "
            f"Stages: {stage_types}"
        )

    return pipeline


def execute_pipeline(
    collection_name: str,
    pipeline: list,
    db_name: str = None,
) -> list:
    """
    Execute a MongoDB aggregation pipeline against the Atlas cluster.
    Uses a persistent connection pool — no reconnect overhead per request.

    Args:
        collection_name: MongoDB collection to aggregate.
        pipeline:        Aggregation pipeline stages.
        db_name:         Override the target database (e.g. school-scoped "KWS").
                         Defaults to MONGODB_DB_NAME when not provided.

    Returns:
        List of result documents. ObjectIds serialised to strings.

    Raises:
        MongoExecutionError: On any MongoDB or connection error.
    """
    try:
        db = _client[db_name or MONGODB_DB_NAME]
        pipeline = _enforce_limit(pipeline)
        converted_pipeline = _convert_extended_json(pipeline)
        logger.info(
            f"Executing {len(pipeline)}-stage pipeline on '{collection_name}' "
            f"in db '{MONGODB_DB_NAME}'"
        )

        results = []
        for doc in db[collection_name].aggregate(converted_pipeline):
            if "_id" in doc:
                doc["_id"] = str(doc["_id"])
            results.append(doc)

        logger.info(f"Pipeline returned {len(results)} documents from '{collection_name}'")
        return results

    except OperationFailure as e:
        # Query-level error (bad pipeline, wrong field, etc.) — connection is fine, keep client
        raise MongoExecutionError(f"MongoDB query error on '{collection_name}': {e}")

    except (ConnectionFailure, NetworkTimeout) as e:
        # Connection-level error — close cleanly and recreate pool
        logger.error(f"MongoDB connection error — resetting client: {e}")
        _reset_client()
        raise MongoExecutionError(f"MongoDB connection error on '{collection_name}': {e}")

    except PyMongoError as e:
        # Other driver errors — reset to be safe
        logger.error(f"MongoDB driver error — resetting client: {e}")
        _reset_client()
        raise MongoExecutionError(f"MongoDB error on '{collection_name}': {e}")

    except Exception as e:
        raise MongoExecutionError(
            f"Unexpected error executing pipeline on '{collection_name}': {e}"
        )
