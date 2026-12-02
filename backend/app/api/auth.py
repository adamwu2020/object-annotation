from __future__ import annotations

import threading
import time
from collections import defaultdict, deque

from fastapi import APIRouter, Depends, HTTPException, Request
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..config import get_settings
from ..db import get_db
from ..deps import current_user, require_admin, require_manager
from ..models import User
from ..schemas import LoginIn, UserIn
from ..security import create_token, hash_password, verify_password

router = APIRouter(tags=["auth"])


def user_out(u: User) -> dict:
    return {"id": u.id, "username": u.username, "role": u.role, "active": u.active}


# Failed-login throttle (per client IP and per username), in memory: one worker process.
_failures: dict[str, deque[float]] = defaultdict(deque)
_failures_lock = threading.Lock()


def _recent(key: str, now: float) -> deque[float]:
    window = get_settings().login_window_seconds
    q = _failures[key]
    while q and q[0] < now - window:
        q.popleft()
    return q


def _throttle_keys(request: Request, username: str) -> list[str]:
    ip = request.client.host if request.client else "?"
    return [f"ip:{ip}", f"user:{username.lower()}"]


@router.post("/auth/login")
def login(body: LoginIn, request: Request, db: Session = Depends(get_db)):
    keys = _throttle_keys(request, body.username)
    limit = get_settings().login_max_failures
    now = time.time()
    with _failures_lock:
        if any(len(_recent(k, now)) >= limit for k in keys):
            raise HTTPException(429, "too many failed sign-in attempts; try again in a few minutes")
    user = db.scalar(select(User).where(User.username == body.username))
    if user is None or not user.active or not verify_password(body.password, user.password_hash):
        with _failures_lock:
            for k in keys:
                _failures[k].append(now)
        raise HTTPException(401, "invalid username or password")
    with _failures_lock:
        _failures.pop(keys[1], None)
    return {"token": create_token(user.id, user.role), "user": user_out(user)}


@router.get("/auth/me")
def me(user: User = Depends(current_user)):
    return user_out(user)


@router.get("/users")
def list_users(db: Session = Depends(get_db), _: User = Depends(require_manager)):  # managers assign work
    return [user_out(u) for u in db.scalars(select(User).order_by(User.username))]


@router.post("/users", status_code=201)
def create_user(body: UserIn, db: Session = Depends(get_db), _: User = Depends(require_admin)):
    if db.scalar(select(User).where(User.username == body.username)):
        raise HTTPException(409, "username taken")
    u = User(username=body.username, password_hash=hash_password(body.password), role=body.role)
    db.add(u)
    db.commit()
    return user_out(u)
