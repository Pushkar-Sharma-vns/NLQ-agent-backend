"""
test_mongo_connection.py
========================
Quick MongoDB Atlas connectivity check.

Usage
-----
  python3 test_mongo_connection.py
"""

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent
_RAG_DIR = _ROOT / "RAG"
for _p in [str(_ROOT), str(_RAG_DIR)]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

from dotenv import load_dotenv
load_dotenv(_ROOT / ".env")

from pymongo import MongoClient
from pymongo.errors import PyMongoError
from settings import MONGODB_URI, MONGODB_DB_NAME

SEP = "=" * 60

def _ok(t):   print(f"  [PASS] {t}")
def _fail(t): print(f"  [FAIL] {t}")
def _info(t): print(f"  {t}")

print(f"\n{SEP}\n  MongoDB Connection Test\n{SEP}")

if not MONGODB_URI:
    _fail("MONGODB_URI is not set in .env")
    sys.exit(1)

# Mask credentials for display
_display_uri = MONGODB_URI
if "@" in MONGODB_URI:
    _display_uri = "mongodb+srv://***@" + MONGODB_URI.split("@", 1)[1]
_info(f"URI     : {_display_uri}")
_info(f"DB name : {MONGODB_DB_NAME}")
print()

try:
    client = MongoClient(
        MONGODB_URI,
        serverSelectionTimeoutMS=15_000,
        maxPoolSize=5,
    )

    # 1. Ping
    client.admin.command("ping")
    _ok("Ping succeeded — cluster is reachable")

    # 2. List collections
    db = client[MONGODB_DB_NAME]
    collections = db.list_collection_names()
    _ok(f"Connected to database '{MONGODB_DB_NAME}' — {len(collections)} collection(s) found")
    print()
    _info("Collections:")
    for col in sorted(collections):
        count = db[col].estimated_document_count()
        _info(f"    {col:<40} {count:>8} docs")

    client.close()

except PyMongoError as e:
    _fail(f"Connection failed: {e}")
    sys.exit(1)

print(f"\n{SEP}\n  All checks passed\n{SEP}\n")
