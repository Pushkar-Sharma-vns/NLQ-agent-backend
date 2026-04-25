"""
database/user_model.py — User model for authentication and RBAC.

MongoDB collection : users  (stored in MONGODB_DB_NAME — the admin/shared database)
School-based RBAC  : user.school determines which MongoDB database their NLQ queries run against.
                       KPS  →  db "KPS"
                       KWS  →  db "KWS"
"""

import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal, Optional

# ── Path setup ───────────────────────────────────────────────────────────────
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
# ─────────────────────────────────────────────────────────────────────────────

from pydantic import BaseModel, Field

from database.mongo_client import _client
from log_setup import setup_logger
from settings import MONGODB_DB_NAME, SCHOOL_DB_MAP

logger = setup_logger(__name__)

_COLLECTION = "users"

SchoolType = Literal["KPS", "KWS"]
RoleType   = Literal["admin", "analyst", "viewer"]


# ---------------------------------------------------------------------------
# Pydantic models
# ---------------------------------------------------------------------------

class UserCreate(BaseModel):
    """Input model for user registration."""
    username: str
    email:    str
    password: str          # plain text — hashed before storing
    school:   SchoolType
    role:     RoleType = "viewer"


class UserLogin(BaseModel):
    """Input model for login."""
    username: str
    password: str


class UserInDB(BaseModel):
    """Full internal representation (includes password_hash)."""
    user_id:       str = Field(default_factory=lambda: str(uuid.uuid4()))
    username:      str
    email:         str
    password_hash: str
    school:        SchoolType
    role:          RoleType
    is_active:     bool = True
    created_at:    datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at:    datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    last_login:    Optional[datetime] = None


class UserResponse(BaseModel):
    """Safe public representation — no password hash."""
    user_id:    str
    username:   str
    email:      str
    school:     SchoolType
    role:       RoleType
    is_active:  bool
    created_at: datetime
    last_login: Optional[datetime] = None

    @property
    def db_name(self) -> str:
        """The MongoDB database this user's NLQ queries should run against."""
        return SCHOOL_DB_MAP.get(self.school, MONGODB_DB_NAME)


# ---------------------------------------------------------------------------
# CRUD class
# ---------------------------------------------------------------------------

class UserDB:
    """
    MongoDB-backed user store.
    Users are stored in the shared admin database (MONGODB_DB_NAME) regardless
    of school so that a single collection holds all users across all schools.
    """

    def __init__(self):
        self._col = _client[MONGODB_DB_NAME][_COLLECTION]
        self._ensure_indexes()

    def _ensure_indexes(self):
        try:
            self._col.create_index("user_id",  unique=True, background=True)
            self._col.create_index("username", unique=True, background=True)
            self._col.create_index("email",    unique=True, background=True)
            logger.debug("users collection indexes ensured.")
        except Exception as e:
            logger.warning(f"UserDB: index creation failed (non-fatal): {e}")

    def create_user(self, user: UserInDB) -> bool:
        try:
            self._col.insert_one(user.model_dump())
            logger.info(f"User created: {user.username!r} (school={user.school}, role={user.role})")
            return True
        except Exception as e:
            logger.error(f"UserDB.create_user failed: {e}")
            return False

    def get_by_username(self, username: str) -> Optional[UserInDB]:
        try:
            doc = self._col.find_one({"username": username})
            if doc:
                doc.pop("_id", None)
                return UserInDB(**doc)
            return None
        except Exception as e:
            logger.warning(f"UserDB.get_by_username failed: {e}")
            return None

    def get_by_user_id(self, user_id: str) -> Optional[UserInDB]:
        try:
            doc = self._col.find_one({"user_id": user_id})
            if doc:
                doc.pop("_id", None)
                return UserInDB(**doc)
            return None
        except Exception as e:
            logger.warning(f"UserDB.get_by_user_id failed: {e}")
            return None

    def update_last_login(self, user_id: str) -> None:
        try:
            now = datetime.now(timezone.utc)
            self._col.update_one(
                {"user_id": user_id},
                {"$set": {"last_login": now, "updated_at": now}},
            )
        except Exception as e:
            logger.warning(f"UserDB.update_last_login failed: {e}")

    def username_exists(self, username: str) -> bool:
        try:
            return self._col.count_documents({"username": username}, limit=1) > 0
        except Exception:
            return False

    def email_exists(self, email: str) -> bool:
        try:
            return self._col.count_documents({"email": email}, limit=1) > 0
        except Exception:
            return False
