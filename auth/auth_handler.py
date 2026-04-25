"""
auth/auth_handler.py — Password hashing and JWT token management.

Dependencies (add to requirements.txt if not present):
    passlib[bcrypt]
    python-jose[cryptography]
"""

import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

# ── Path setup ───────────────────────────────────────────────────────────────
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
# ─────────────────────────────────────────────────────────────────────────────

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from jose import JWTError, jwt
from passlib.context import CryptContext

from database.user_model import UserDB, UserResponse
from log_setup import setup_logger
from settings import JWT_ALGORITHM, JWT_EXPIRY_HOURS, JWT_SECRET

logger = setup_logger(__name__)

_pwd_ctx  = CryptContext(schemes=["bcrypt"], deprecated="auto")
_bearer   = HTTPBearer(auto_error=False)
_user_db  = UserDB()


# ---------------------------------------------------------------------------
# Password helpers
# ---------------------------------------------------------------------------

def hash_password(plain: str) -> str:
    return _pwd_ctx.hash(plain)


def verify_password(plain: str, hashed: str) -> bool:
    return _pwd_ctx.verify(plain, hashed)


# ---------------------------------------------------------------------------
# JWT helpers
# ---------------------------------------------------------------------------

def create_access_token(user_id: str, username: str, school: str, role: str) -> str:
    expire = datetime.now(timezone.utc) + timedelta(hours=JWT_EXPIRY_HOURS)
    payload = {
        "sub":      user_id,
        "username": username,
        "school":   school,
        "role":     role,
        "exp":      expire,
    }
    return jwt.encode(payload, JWT_SECRET, algorithm=JWT_ALGORITHM)


def _decode_token(token: str) -> Optional[dict]:
    try:
        return jwt.decode(token, JWT_SECRET, algorithms=[JWT_ALGORITHM])
    except JWTError:
        return None


def _build_user_response(user_id: str) -> Optional[UserResponse]:
    user = _user_db.get_by_user_id(user_id)
    if not user or not user.is_active:
        return None
    return UserResponse(
        user_id=user.user_id,
        username=user.username,
        email=user.email,
        school=user.school,
        role=user.role,
        is_active=user.is_active,
        created_at=user.created_at,
        last_login=user.last_login,
    )


# ---------------------------------------------------------------------------
# FastAPI dependencies
# ---------------------------------------------------------------------------

async def get_current_user(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(_bearer),
) -> UserResponse:
    """Strict auth — raises 401 if token is missing or invalid."""
    if not credentials:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Not authenticated",
        )
    payload = _decode_token(credentials.credentials)
    if not payload:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired token",
        )
    user = _build_user_response(payload["sub"])
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="User not found or inactive",
        )
    return user


async def get_optional_user(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(_bearer),
) -> Optional[UserResponse]:
    """
    Optional auth — returns None if no token is provided.
    Used on /process_query to stay backward-compatible while enabling
    school-scoped DB selection for authenticated users.
    """
    if not credentials:
        return None
    payload = _decode_token(credentials.credentials)
    if not payload:
        return None
    return _build_user_response(payload.get("sub", ""))
