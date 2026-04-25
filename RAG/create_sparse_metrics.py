import pickle
import sys
import time
from collections import OrderedDict
from pathlib import Path

from pinecone_text.sparse import BM25Encoder

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from log_setup import setup_logger
_logger = setup_logger(__name__)

# ── BM25 model file — persisted to disk so it is never re-downloaded ─────────
# First run: BM25Encoder.default() downloads (~8s), params pickled to _MODEL_PATH.
# Every subsequent server start: load from pickle (~0.1s). No network needed.
# Pickle is used instead of the built-in JSON dump (63MB) — much faster to deserialise.
_MODEL_PATH = Path(__file__).resolve().parent / "bm25_model.pkl"
_bm25: BM25Encoder = None

# ── Sparse vector LRU cache with TTL ─────────────────────────────────────────
_CACHE_MAX = 256
_CACHE_TTL = 3600   # seconds — 1 hour
_cache: OrderedDict = OrderedDict()


def _get_bm25() -> BM25Encoder:
    global _bm25
    if _bm25 is not None:
        return _bm25

    if _MODEL_PATH.exists():
        t0 = time.perf_counter()
        with open(_MODEL_PATH, "rb") as f:
            params = pickle.load(f)
        _bm25 = BM25Encoder()
        _bm25.set_params(**params)
        _logger.info(f"[t] BM25 load (disk)  : {time.perf_counter()-t0:.2f}s  path={_MODEL_PATH}")
    else:
        _logger.info("BM25 model not found on disk — downloading from Pinecone (one-time, ~8s)...")
        t0 = time.perf_counter()
        _bm25 = BM25Encoder.default()
        with open(_MODEL_PATH, "wb") as f:
            pickle.dump(_bm25.get_params(), f, protocol=pickle.HIGHEST_PROTOCOL)
        _logger.info(f"[t] BM25 download+save: {time.perf_counter()-t0:.2f}s  saved to {_MODEL_PATH}")

    return _bm25


# ── Eager load at import time so the first request pays zero BM25 cost ────────
_get_bm25()


def create_sparse_metric_with_pinecone(text: str) -> dict:
    now = time.monotonic()
    if text in _cache:
        entry = _cache[text]
        if now - entry["ts"] < _CACHE_TTL:
            _cache.move_to_end(text)
            _logger.info(f"[t] BM25 sparse       : CACHE HIT (0.00s)")
            return entry["vec"]
        else:
            del _cache[text]

    t0 = time.perf_counter()
    vec = _get_bm25().encode_queries(text)
    elapsed = time.perf_counter() - t0
    _logger.info(f"[t] BM25 sparse       : {elapsed:.2f}s")

    if len(_cache) >= _CACHE_MAX:
        _cache.popitem(last=False)
    _cache[text] = {"vec": vec, "ts": now}

    return vec
