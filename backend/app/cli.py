"""Admin CLI: ``python -m backend.app.cli create-user alice secret --role annotator``."""
from __future__ import annotations

import argparse

from sqlalchemy import select

from .db import init_engine, session_scope
from .models import Organization, User
from .services.orgs import name_key
from .security import hash_password


def main() -> None:
    ap = argparse.ArgumentParser(prog="annotator")
    sub = ap.add_subparsers(dest="cmd", required=True)
    cu = sub.add_parser("create-user")
    cu.add_argument("username")
    cu.add_argument("password")
    cu.add_argument("--role", default="annotator", choices=["annotator", "reviewer"])
    cu.add_argument("--org", required=True, help="organization name the user joins")
    pw = sub.add_parser("set-password")
    pw.add_argument("username")
    pw.add_argument("password")
    args = ap.parse_args()
    init_engine()
    with session_scope() as db:
        user = db.scalar(select(User).where(User.username == args.username))
        if args.cmd == "create-user":
            if user:
                raise SystemExit(f"user {args.username} exists")
            org = db.scalar(select(Organization).where(Organization.name_key == name_key(args.org)))
            if org is None:
                raise SystemExit(f"no organization named {args.org!r}")
            db.add(User(username=args.username, password_hash=hash_password(args.password), role=args.role,
                        org_id=org.id))
        else:
            if not user:
                raise SystemExit(f"no user {args.username}")
            user.password_hash = hash_password(args.password)
    print("ok")


if __name__ == "__main__":
    main()
