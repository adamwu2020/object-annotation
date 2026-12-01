"""Batch assignment of images to annotators."""
from __future__ import annotations

from .conftest import add_user, upload

API = "/api/v1"


def _next(client, headers, pid):
    return client.get(f"{API}/projects/{pid}/tasks/next", headers=headers).json()["image"]


def test_assigned_images_are_reserved(client, admin, project):
    pid = project["id"]
    upload(client, admin, pid, list(range(100, 106)))  # 6 images
    alice = add_user(client, admin, "alice")
    bob = add_user(client, admin, "bob")

    r = client.post(f"{API}/projects/{pid}/assignments", json={"user": "alice", "count": 4}, headers=admin)
    assert r.json() == {"assigned": 4, "user": "alice"}
    summary = client.get(f"{API}/projects/{pid}/assignments", headers=admin).json()
    assert summary["unassigned"] == 2
    row = next(u for u in summary["users"] if u["user"] == "alice")
    assert (row["remaining"], row["done"]) == (4, 0)

    # Bob (pool mode) only ever gets the 2 unassigned images.
    bob_got = []
    while (img := _next(client, bob, pid)) is not None:
        assert img["assigned_to"] is None
        bob_got.append(img["id"])
        client.post(f"{API}/images/{img['id']}/submit", json={"accept_all": True}, headers=bob)
    assert len(bob_got) == 2

    # Alice gets her 4; her assigned images come first.
    img = _next(client, alice, pid)
    assert img["assigned_to"] == "alice"
    client.post(f"{API}/images/{img['id']}/submit", json={"accept_all": True}, headers=alice)
    row = next(u for u in client.get(f"{API}/projects/{pid}/assignments", headers=admin).json()["users"]
               if u["user"] == "alice")
    assert (row["remaining"], row["done"]) == (3, 1)

    # Annotators can see what is assigned to them.
    projects = client.get(f"{API}/projects", headers=alice).json()
    assert projects[0]["assigned_to_me"] == 3
    mine = client.get(f"{API}/projects/{pid}/images?assigned=me", headers=alice).json()
    assert mine["total"] == 4


def test_assigned_only_mode_and_unassign(client, admin, project):
    pid = project["id"]
    upload(client, admin, pid, list(range(110, 114)))
    newbie = add_user(client, admin, "newbie")
    client.patch(f"{API}/projects/{pid}", json={"settings": {"queue_mode": "assigned_only"}}, headers=admin)
    assert _next(client, newbie, pid) is None, "nothing assigned yet -> no work in assigned_only mode"

    ids = [i["id"] for i in client.get(f"{API}/projects/{pid}/images", headers=admin).json()["items"]][:2]
    r = client.post(f"{API}/projects/{pid}/assignments", json={"user": "newbie", "image_ids": ids}, headers=admin)
    assert r.json()["assigned"] == 2
    got = {_next(client, newbie, pid)["id"]}
    assert got <= set(ids)
    # Managers still work from the pool in assigned_only mode, but never take others' images.
    mgr_img = _next(client, admin, pid)
    assert mgr_img and mgr_img["id"] not in ids

    # Unassign: all of newbie's unfinished images (including the one open in the editor) return to the pool.
    r = client.post(f"{API}/projects/{pid}/assignments/release", json={"user": "newbie"}, headers=admin)
    assert r.json()["unassigned"] == 2
    assert client.get(f"{API}/projects/{pid}/assignments", headers=admin).json()["unassigned"] == 4


def test_cannot_steal_assigned_images_without_reassign(client, admin, project):
    pid = project["id"]
    upload(client, admin, pid, [120, 121])
    add_user(client, admin, "alice")
    add_user(client, admin, "bob")
    ids = [i["id"] for i in client.get(f"{API}/projects/{pid}/images", headers=admin).json()["items"]]
    client.post(f"{API}/projects/{pid}/assignments", json={"user": "alice", "image_ids": ids}, headers=admin)
    r = client.post(f"{API}/projects/{pid}/assignments", json={"user": "bob", "image_ids": ids}, headers=admin)
    assert r.json()["assigned"] == 0
    r = client.post(f"{API}/projects/{pid}/assignments", json={"user": "bob", "image_ids": ids, "reassign": True},
                    headers=admin)
    assert r.json()["assigned"] == 2


def test_only_managers_assign(client, admin, project):
    alice = add_user(client, admin, "alice")
    r = client.post(f"{API}/projects/{project['id']}/assignments", json={"user": "alice", "count": 1}, headers=alice)
    assert r.status_code == 403
    r = client.post(f"{API}/projects/{project['id']}/assignments", json={"user": "ghost", "count": 1}, headers=admin)
    assert r.status_code == 404


def test_qa_rejection_returns_to_original_annotator(client, admin, project):
    pid = project["id"]
    upload(client, admin, pid, [130])
    alice = add_user(client, admin, "alice")
    bob = add_user(client, admin, "bob")
    rev = add_user(client, admin, "rita", role="reviewer")
    img = _next(client, alice, pid)
    client.post(f"{API}/images/{img['id']}/submit", json={"accept_all": True}, headers=alice)
    client.post(f"{API}/projects/{pid}/qa/sample", json={"rate": 1.0}, headers=admin)
    client.get(f"{API}/projects/{pid}/qa/next", headers=rev)
    client.post(f"{API}/images/{img['id']}/qa", json={"approve": False, "comment": "fix"}, headers=rev)
    assert _next(client, bob, pid) is None, "rework is reserved for alice"
    assert _next(client, alice, pid)["id"] == img["id"]


def test_existing_database_gets_new_columns(tmp_path):
    """Databases created before assignments existed are upgraded in place."""
    import sqlite3

    from sqlalchemy import inspect

    from backend.app import db

    path = tmp_path / "old.db"
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE image (id VARCHAR(32) PRIMARY KEY, project_id VARCHAR(32), status VARCHAR(20))")
    con.execute("INSERT INTO image VALUES ('a', 'p', 'PRELABELED')")
    con.commit()
    con.close()
    engine = db.init_engine(f"sqlite:///{path}")
    cols = {c["name"] for c in inspect(engine).get_columns("image")}
    assert {"assigned_to", "assigned_at", "qa_pending", "version"} <= cols
    with engine.connect() as c:
        assert c.exec_driver_sql("select qa_pending, version from image").fetchone() == (0, 0)
    db._engine = None
    db._SessionLocal = None
