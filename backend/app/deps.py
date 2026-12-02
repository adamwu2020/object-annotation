"""FastAPI dependencies: auth and role checks."""
from __future__ import annotations

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.orm import Session

from .db import get_db
from .models import DatasetVersion, Image, Job, Project, Role, User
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
    if not user.org_id:  # every account must belong to an organization
        raise HTTPException(status.HTTP_403_FORBIDDEN, "account is not part of an organization")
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


# ---------------------------------------------------------------- tenant isolation
# Everything a user can reach hangs off a project, and every project belongs to one organization.
# Objects from another organization are reported as "not found" so their existence isn't revealed.

def project_in_org(db: Session, project_id: str | None, user: User) -> Project:
    project = db.get(Project, project_id) if project_id else None
    if project is None or project.org_id != user.org_id:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "project not found")
    return project


def image_in_org(db: Session, image_id: str, user: User) -> tuple[Image, Project]:
    image = db.get(Image, image_id)
    if image is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "image not found")
    project = db.get(Project, image.project_id)
    if project is None or project.org_id != user.org_id:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "image not found")
    return image, project


def job_in_org(db: Session, job_id: str, user: User) -> Job:
    job = db.get(Job, job_id)
    project = db.get(Project, job.project_id) if job and job.project_id else None
    if job is None or project is None or project.org_id != user.org_id:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "job not found")
    return job


def version_in_org(db: Session, version_id: str, user: User) -> DatasetVersion:
    v = db.get(DatasetVersion, version_id)
    project = db.get(Project, v.project_id) if v else None
    if v is None or project is None or project.org_id != user.org_id:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "export not found")
    return v


def user_in_org(db: Session, username: str, user: User) -> User:
    from sqlalchemy import select

    u = db.scalar(select(User).where(User.username == username, User.org_id == user.org_id))
    if u is None or not u.active:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"user {username!r} not found")
    return u


def get_project(project_id: str, db: Session = Depends(get_db), user: User = Depends(current_user)) -> Project:
    return project_in_org(db, project_id, user)
