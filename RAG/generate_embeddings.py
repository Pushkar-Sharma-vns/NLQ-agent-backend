import json
import os
import sys
import time
from collections import OrderedDict
from pathlib import Path

from dotenv import load_dotenv
from openai import AzureOpenAI

load_dotenv()

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from log_setup import setup_logger
_logger = setup_logger(__name__)

_EMBEDDING_KEY      = os.getenv('AZURE_OPENAI_EMBEDDING_KEY')
_EMBEDDING_VERSION  = os.getenv('AZURE_OPENAI_EMBEDDING_API_VERSION')
_EMBEDDING_ENDPOINT = os.getenv('AZURE_OPENAI_EMBEDDING_ENDPOINT')
_EMBEDDING_MODEL    = os.getenv('AZURE_OPENAI_EMBEDDING_MODEL')

# ── Module-level singleton — created once, reused on every query ──────────────
_client: AzureOpenAI = None

# ── Embedding LRU cache with TTL ──────────────────────────────────────────────
# Avoids the 4-10s Azure API call for repeated/identical questions.
# Each entry: { "vec": [...], "ts": float }
_CACHE_MAX  = 256          # max number of cached embeddings
_CACHE_TTL  = 3600         # seconds — 1 hour
_cache: OrderedDict = OrderedDict()


def _get_client() -> AzureOpenAI:
    global _client
    if _client is None:
        _client = AzureOpenAI(
            api_key=_EMBEDDING_KEY,
            api_version=_EMBEDDING_VERSION,
            azure_endpoint=_EMBEDDING_ENDPOINT,
        )
    return _client


def generate_embeddings(input_text: str) -> list:
    # Cache lookup
    now = time.monotonic()
    if input_text in _cache:
        entry = _cache[input_text]
        if now - entry["ts"] < _CACHE_TTL:
            _cache.move_to_end(input_text)
            _logger.info(f"[t] Azure embedding   : CACHE HIT (0.00s)")
            return entry["vec"]
        else:
            del _cache[input_text]

    # Cache miss — call Azure OpenAI, time it precisely
    t0 = time.perf_counter()
    response = _get_client().embeddings.create(
        input=input_text,
        model=_EMBEDDING_MODEL,
    )
    elapsed = time.perf_counter() - t0
    _logger.info(f"[t] Azure embedding   : {elapsed:.2f}s  model={_EMBEDDING_MODEL}")

    vec = json.loads(response.model_dump_json(indent=2))["data"][0]["embedding"]

    if len(_cache) >= _CACHE_MAX:
        _cache.popitem(last=False)
    _cache[input_text] = {"vec": vec, "ts": now}

    return vec
