"""FastAPI dependencies: auth and role checks."""
from __future__ import annotations

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.orm import Session

from .db import get_db
from .models import Project, Role, User
from .security import decode_token

bearer = HTTPBearer(auto_error=False)

MANAGERS = {Role.ADMIN.value, Role.MANAGER.value}
REVIEWERS = MANAGERS | {Role.REVIEWER.value}


def current_user(
    creds: HTTPAuthorizationCredentials | None = Depends(bearer), db: Session = Depends(get_db)
) -> User:
    if creds is None:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "not authenticated")
    data = decode_token(creds.credentials)
    if not data:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "invalid or expired token")
    user = db.get(User, data["sub"])
    if user is None or not user.active:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "user disabled")
    return user


def require_roles(*roles: str):
    allowed = set(roles)

    def dep(user: User = Depends(current_user)) -> User:
        if user.role not in allowed:
            raise HTTPException(status.HTTP_403_FORBIDDEN, f"requires role: {', '.join(sorted(allowed))}")
        return user

    return dep


require_manager = require_roles(*MANAGERS)
require_reviewer = require_roles(*REVIEWERS)
require_admin = require_roles(Role.ADMIN.value)


def get_project(project_id: str, db: Session = Depends(get_db), _: User = Depends(current_user)) -> Project:
    project = db.get(Project, project_id)
    if project is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "project not found")
    return project
