"""FastAPI application entry point: ``uvicorn backend.app.main:app``."""
from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy import select

from .api import auth, images, projects
from .config import ROOT_DIR, get_settings
from .db import init_engine, session_scope
from .models import Organization, Role, User
from .security import hash_password
from .services.orgs import DEFAULT_ORG_NAME, ensure_default_org, name_key
from .services import export as _export  # noqa: F401  (registers job handler)
from .services import jobs
from .services import prelabel as _prelabel  # noqa: F401  (registers job handler)

log = logging.getLogger("annotator")
FRONTEND_DIST = ROOT_DIR / "frontend" / "dist"


WEAK_PASSWORDS = {"admin", "password", "changeme", "123456"}


def seed_admin() -> None:
    """Create a first admin (in a "Default organization") on an empty database.

    In production this only happens when ANNOTATOR_ADMIN_PASSWORD is set explicitly; otherwise
    the first organization is created through self-service registration.
    """
    with session_scope() as db:
        ensure_default_org(db)
        if db.scalar(select(User).limit(1)) is None:
            if get_settings().production and "ANNOTATOR_ADMIN_PASSWORD" not in os.environ:
                log.info("No users yet: create the first organization at /#/register")
                return
            pwd = get_settings().admin_password
            if get_settings().production and (pwd in WEAK_PASSWORDS or len(pwd) < 10):
                raise RuntimeError(
                    "Refusing to create the first admin with a weak password in production. "
                    "Set ANNOTATOR_ADMIN_PASSWORD to at least 10 characters."
                )
            org = db.scalar(select(Organization).where(Organization.name_key == name_key(DEFAULT_ORG_NAME)))
            if org is None:
                org = Organization(name=DEFAULT_ORG_NAME, name_key=name_key(DEFAULT_ORG_NAME))
                db.add(org)
                db.flush()
            db.add(User(username="admin", password_hash=hash_password(pwd), role=Role.ADMIN.value, org_id=org.id))
            if pwd == "admin":
                log.warning("Created default user admin/admin - change it or set ANNOTATOR_ADMIN_PASSWORD")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_engine()
    seed_admin()
    jobs.recover_interrupted_jobs()
    yield
    jobs.shutdown()


def create_app() -> FastAPI:
    app = FastAPI(title="Street Object Annotation Platform", version="0.1.0", lifespan=lifespan)
    for r in (auth.router, projects.router, images.router):
        app.include_router(r, prefix="/api/v1")

    @app.get("/api/health")
    def health():
        return {"ok": True}

    if FRONTEND_DIST.exists():
        app.mount("/assets", StaticFiles(directory=FRONTEND_DIST / "assets"), name="assets")

        @app.get("/{path:path}", include_in_schema=False)
        def spa(path: str):
            if path.startswith("api/"):
                raise HTTPException(404)
            f = (FRONTEND_DIST / path).resolve()
            if path and f.is_file() and f.is_relative_to(FRONTEND_DIST.resolve()):
                return FileResponse(f)
            return FileResponse(FRONTEND_DIST / "index.html")

    return app


app = create_app()
