"""Organizations (tenants): registration and migration of pre-organization data."""
from __future__ import annotations

import re

from sqlalchemy import select, update
from sqlalchemy.orm import Session

from ..models import Organization, Project, Role, User
from ..security import hash_password

EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
DEFAULT_ORG_NAME = "Default organization"


class RegistrationError(Exception):
    def __init__(self, field: str, message: str, status: int = 409):
        super().__init__(message)
        self.field = field
        self.status = status  # 409 = name already in use, 422 = invalid value


def name_key(name: str) -> str:
    return " ".join(name.split()).lower()


def register_organization(db: Session, org_name: str, email: str, admin_name: str, password: str) -> tuple[Organization, User]:
    """Create an organization and its single admin. Caller commits."""
    org_name = " ".join(org_name.split())
    email = email.strip().lower()
    admin_name = admin_name.strip()
    if not EMAIL_RE.match(email):
        raise RegistrationError("email", "enter a valid email address", 422)
    if db.scalar(select(Organization.id).where(Organization.name_key == name_key(org_name))):
        raise RegistrationError("org_name", "an organization with this name already exists")
    if db.scalar(select(User.id).where(User.username == admin_name)):
        raise RegistrationError("admin_name", "this admin name is taken; choose another")
    org = Organization(name=org_name, name_key=name_key(org_name), email=email)
    db.add(org)
    db.flush()
    admin = User(username=admin_name, email=email, password_hash=hash_password(password),
                 role=Role.ADMIN.value, org_id=org.id)
    db.add(admin)
    db.flush()
    return org, admin


def ensure_default_org(db: Session) -> None:
    """Data created before organizations existed goes into one "Default organization".

    Runs at every startup; a no-op once nothing is left without an organization.
    """
    orphan_users = db.scalar(select(User.id).where(User.org_id.is_(None)).limit(1))
    orphan_projects = db.scalar(select(Project.id).where(Project.org_id.is_(None)).limit(1))
    if not orphan_users and not orphan_projects:
        return
    org = db.scalar(select(Organization).where(Organization.name_key == name_key(DEFAULT_ORG_NAME)))
    if org is None:
        org = Organization(name=DEFAULT_ORG_NAME, name_key=name_key(DEFAULT_ORG_NAME))
        db.add(org)
        db.flush()
    db.execute(update(User).where(User.org_id.is_(None)).values(org_id=org.id))
    db.execute(update(Project).where(Project.org_id.is_(None)).values(org_id=org.id))
    # One admin per organization: any extra legacy admins become managers (same powers minus
    # creating users), so nobody loses access to their projects.
    admins = list(db.scalars(select(User).where(User.org_id == org.id, User.role == Role.ADMIN.value)
                             .order_by(User.created_at)))
    for extra in admins[1:]:
        extra.role = Role.MANAGER.value
