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
from ..models import Organization, User
from ..schemas import LoginIn, RegisterIn, UserIn
from ..services.orgs import RegistrationError, register_organization
from ..security import create_token, hash_password, verify_password

router = APIRouter(tags=["auth"])


def user_out(u: User, org: Organization | None = None) -> dict:
    out = {"id": u.id, "username": u.username, "role": u.role, "active": u.active, "email": u.email}
    if org is not None:
        out["org"] = {"id": org.id, "name": org.name, "email": org.email}
    return out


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
    return {"token": create_token(user.id, user.role), "user": user_out(user, db.get(Organization, user.org_id))}


_registrations: dict[str, deque[float]] = defaultdict(deque)


@router.post("/auth/register", status_code=201)
def register(body: RegisterIn, request: Request, db: Session = Depends(get_db)):
    """Self-service sign-up: creates an organization and its (single) admin, and signs them in."""
    settings = get_settings()
    if not settings.allow_registration:
        raise HTTPException(403, "registration is disabled on this server")
    ip = request.client.host if request.client else "?"
    now = time.time()
    with _failures_lock:
        q = _registrations[ip]
        while q and q[0] < now - 3600:
            q.popleft()
        if len(q) >= settings.registrations_per_ip_per_hour:
            raise HTTPException(429, "too many organizations created from this address; try again later")
    try:
        org, admin = register_organization(db, body.org_name, body.email, body.admin_name, body.password)
    except RegistrationError as e:
        db.rollback()
        raise HTTPException(e.status, {"field": e.field, "message": str(e)}) from e
    db.commit()
    with _failures_lock:
        _registrations[ip].append(now)
    return {"token": create_token(admin.id, admin.role), "user": user_out(admin, org)}


@router.get("/auth/me")
def me(user: User = Depends(current_user), db: Session = Depends(get_db)):
    return user_out(user, db.get(Organization, user.org_id))


@router.get("/users")
def list_users(db: Session = Depends(get_db), me: User = Depends(require_manager)):  # managers assign work
    return [user_out(u) for u in db.scalars(select(User).where(User.org_id == me.org_id).order_by(User.username))]


@router.post("/users", status_code=201)
def create_user(body: UserIn, db: Session = Depends(get_db), admin: User = Depends(require_admin)):
    """The organization's admin adds annotators/reviewers to *their own* organization."""
    if db.scalar(select(User).where(User.username == body.username)):
        raise HTTPException(409, "username taken; choose another")
    u = User(username=body.username, password_hash=hash_password(body.password), role=body.role,
             email=body.email.strip().lower(), org_id=admin.org_id)
    db.add(u)
    db.commit()
    return user_out(u)
