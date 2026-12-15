"""Authentication: PBKDF2 password hashes + signed JWT in an HttpOnly cookie (also accepted as Bearer header)."""
from __future__ import annotations

import hashlib
import hmac
import os
import time
from collections import defaultdict, deque
from datetime import datetime, timedelta, timezone

import jwt
from fastapi import Depends, HTTPException, Request

from .config import settings
from .db import SessionLocal, User

COOKIE = "cctv_session"
_attempts: dict[str, deque] = defaultdict(lambda: deque(maxlen=10))


def hash_password(pw: str, salt: bytes | None = None, iters: int = 200_000) -> str:
    salt = salt or os.urandom(16)
    dk = hashlib.pbkdf2_hmac("sha256", pw.encode(), salt, iters)
    return f"pbkdf2${iters}${salt.hex()}${dk.hex()}"


def verify_password(pw: str, stored: str) -> bool:
    try:
        _, iters, salt, dk = stored.split("$")
        calc = hashlib.pbkdf2_hmac("sha256", pw.encode(), bytes.fromhex(salt), int(iters))
        return hmac.compare_digest(calc.hex(), dk)
    except Exception:
        return False


def make_token(username: str) -> str:
    exp = datetime.now(timezone.utc) + timedelta(hours=settings.token_ttl_hours)
    return jwt.encode({"sub": username, "exp": exp}, settings.secret_key, algorithm="HS256")


def ensure_admin() -> None:
    with SessionLocal() as db:
        u = db.query(User).filter_by(username=settings.admin_user).first()
        if u is None:
            db.add(User(username=settings.admin_user, password_hash=hash_password(settings.admin_password), role="admin"))
            db.commit()


def login_allowed(ip: str) -> bool:
    q = _attempts[ip]
    now = time.time()
    return sum(1 for t in q if now - t < 60) < 8


def register_failure(ip: str) -> None:
    _attempts[ip].append(time.time())


def authenticate(username: str, password: str) -> bool:
    with SessionLocal() as db:
        u = db.query(User).filter_by(username=username).first()
        return bool(u and verify_password(password, u.password_hash))


def current_user(request: Request) -> str:
    tok = request.cookies.get(COOKIE)
    auth = request.headers.get("authorization", "")
    if not tok and auth.lower().startswith("bearer "):
        tok = auth[7:]
    if not tok:
        raise HTTPException(401, "not authenticated")
    try:
        return jwt.decode(tok, settings.secret_key, algorithms=["HS256"])["sub"]
    except jwt.PyJWTError:
        raise HTTPException(401, "session expired")


Auth = Depends(current_user)
