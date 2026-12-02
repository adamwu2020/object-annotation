"""Multi-tenant organizations: registration, single admin, and strict data isolation."""
from __future__ import annotations

import pytest

from .conftest import make_image

API = "/api/v1"


def register(client, org, admin, email=None, password="a-strong-password"):
    return client.post(f"{API}/auth/register", json={
        "org_name": org, "email": email or f"{admin}@example.com", "admin_name": admin, "password": password})


def auth(r):
    assert r.status_code in (200, 201), r.text
    return {"Authorization": f"Bearer {r.json()['token']}"}


@pytest.fixture()
def two_orgs(client):
    """Org A with a project, an uploaded+prelabeled image, an export and an annotator; org B empty."""
    from backend.app.api import auth as auth_api
    auth_api._registrations.clear()
    a = auth(register(client, "Acme Mapping", "acme_admin"))
    b = auth(register(client, "Beta Vision", "beta_admin"))
    p = client.post(f"{API}/projects", json={"name": "Acme streets"}, headers=a).json()
    up = client.post(f"{API}/projects/{p['id']}/images", headers=a,
                     files=[("files", ("a.jpg", make_image(1), "image/jpeg"))]).json()
    img_id = up["results"][0]["image_id"]
    client.post(f"{API}/users", json={"username": "acme_ann", "password": "acme-ann-pw"}, headers=a)
    img = client.get(f"{API}/projects/{p['id']}/tasks/next", headers=a).json()["image"]
    client.post(f"{API}/images/{img['id']}/submit", json={"accept_all": True}, headers=a)
    exp = client.post(f"{API}/projects/{p['id']}/exports", json={"format": "csv"}, headers=a).json()
    version = client.get(f"{API}/projects/{p['id']}/exports", headers=a).json()[0]
    return {"a": a, "b": b, "project": p, "image_id": img_id, "image_url": img["url"],
            "prelabel_job": up["prelabel_job_id"], "export_job": exp["job_id"], "version": version}


def test_register_creates_org_and_single_admin(client):
    r = register(client, "  Acme   Mapping ", "acme_admin", email="Ops@Acme.io")
    assert r.status_code == 201, r.text
    me = client.get(f"{API}/auth/me", headers=auth(r)).json()
    assert me["role"] == "admin" and me["org"]["name"] == "Acme Mapping" and me["org"]["email"] == "ops@acme.io"
    # Sign-in works with the admin name + password.
    assert client.post(f"{API}/auth/login", json={"username": "acme_admin", "password": "a-strong-password"}).status_code == 200


@pytest.mark.parametrize("payload,status", [
    ({"org_name": "acme mapping"}, 409),          # same name, different case/spacing
    ({"admin_name": "acme_admin", "org_name": "Other"}, 409),  # admin name taken
    ({"email": "not-an-email", "org_name": "Other2", "admin_name": "x_admin"}, 422),
    ({"password": "short", "org_name": "Other3", "admin_name": "y_admin"}, 422),
])
def test_register_validation(client, payload, status):
    assert register(client, "Acme Mapping", "acme_admin").status_code == 201
    body = {"org_name": "Acme Mapping", "email": "a@b.co", "admin_name": "someone", "password": "a-strong-password",
            **payload}
    assert client.post(f"{API}/auth/register", json=body).status_code == status


def test_registration_rate_limited(client, monkeypatch):
    from backend.app.api import auth as auth_api

    auth_api._registrations.clear()
    monkeypatch.setattr(auth_api.get_settings(), "registrations_per_ip_per_hour", 2)
    assert register(client, "Org One", "one_admin").status_code == 201
    assert register(client, "Org Two", "two_admin").status_code == 201
    assert register(client, "Org Three", "three_admin").status_code == 429
    auth_api._registrations.clear()


def test_admin_creates_annotators_only_in_own_org(client, two_orgs):
    a, b = two_orgs["a"], two_orgs["b"]
    # Exactly one admin per organization: creating another admin/manager is refused.
    for role in ("admin", "manager"):
        r = client.post(f"{API}/users", json={"username": f"x_{role}", "password": "long-enough", "role": role}, headers=a)
        assert r.status_code == 422
    r = client.post(f"{API}/users", json={"username": "acme_rev", "password": "long-enough", "role": "reviewer"}, headers=a)
    assert r.status_code == 201
    names_a = {u["username"] for u in client.get(f"{API}/users", headers=a).json()}
    names_b = {u["username"] for u in client.get(f"{API}/users", headers=b).json()}
    assert names_a == {"acme_admin", "acme_ann", "acme_rev"}
    assert names_b == {"beta_admin"}
    # Annotators cannot create users.
    ann = auth(client.post(f"{API}/auth/login", json={"username": "acme_ann", "password": "acme-ann-pw"}))
    assert client.post(f"{API}/users", json={"username": "z_user", "password": "long-enough"}, headers=ann).status_code == 403


def test_other_org_sees_nothing(client, two_orgs):
    b, pid, iid = two_orgs["b"], two_orgs["project"]["id"], two_orgs["image_id"]
    assert client.get(f"{API}/projects", headers=b).json() == []
    not_found = [
        ("get", f"/projects/{pid}"),
        ("get", f"/projects/{pid}/images"),
        ("get", f"/projects/{pid}/tasks/next"),
        ("get", f"/projects/{pid}/qa/next"),
        ("get", f"/projects/{pid}/jobs"),
        ("get", f"/projects/{pid}/metrics"),
        ("get", f"/projects/{pid}/exports"),
        ("get", f"/projects/{pid}/assignments"),
        ("get", f"/images/{iid}"),
        ("get", f"/images/{iid}/history"),
        ("get", f"/jobs/{two_orgs['prelabel_job']}"),
        ("get", f"/jobs/{two_orgs['export_job']}"),
        ("get", f"/exports/{two_orgs['version']['id']}/download"),
    ]
    for method, path in not_found:
        r = getattr(client, method)(f"{API}{path}", headers=b)
        assert r.status_code == 404, (path, r.status_code, r.text[:200])


def test_other_org_cannot_modify(client, two_orgs):
    b, pid, iid = two_orgs["b"], two_orgs["project"]["id"], two_orgs["image_id"]
    attempts = [
        ("patch", f"/projects/{pid}", {"name": "pwned"}),
        ("post", f"/projects/{pid}/categories", {"name": "hacked"}),
        ("post", f"/projects/{pid}/prelabel", {}),
        ("post", f"/projects/{pid}/qa/sample", {"rate": 1.0}),
        ("post", f"/projects/{pid}/exports", {"format": "coco"}),
        ("post", f"/projects/{pid}/assignments", {"user": "beta_admin", "count": 1}),
        ("post", f"/projects/{pid}/assignments/release", {}),
        ("post", f"/images/{iid}/open", None),
        ("post", f"/images/{iid}/lease", None),
        ("post", f"/images/{iid}/release", None),
        ("put", f"/images/{iid}/annotations", {"version": 0, "annotations": []}),
        ("post", f"/images/{iid}/submit", {"accept_all": True}),
        ("post", f"/images/{iid}/flag", {"reason": "other"}),
        ("post", f"/images/{iid}/unflag", {"action": "skip"}),
        ("post", f"/images/{iid}/qa", {"approve": True}),
    ]
    for method, path, body in attempts:
        kw = {"json": body} if body is not None else {}
        r = getattr(client, method)(f"{API}{path}", headers=b, **kw)
        assert r.status_code == 404, (method, path, r.status_code, r.text[:200])
    r = client.post(f"{API}/projects/{pid}/images", headers=b, files=[("files", ("x.jpg", make_image(9), "image/jpeg"))])
    assert r.status_code == 404
    # Org A's data is unchanged.
    a = two_orgs["a"]
    assert client.get(f"{API}/projects/{pid}", headers=a).json()["name"] == "Acme streets"


def test_cannot_assign_work_to_another_orgs_user(client, two_orgs):
    a, b = two_orgs["a"], two_orgs["b"]
    pb = client.post(f"{API}/projects", json={"name": "Beta streets"}, headers=b).json()
    client.post(f"{API}/projects/{pb['id']}/images", headers=b, files=[("files", ("b.jpg", make_image(2), "image/jpeg"))])
    r = client.post(f"{API}/projects/{pb['id']}/assignments", json={"user": "acme_ann", "count": 1}, headers=b)
    assert r.status_code == 404
    r = client.post(f"{API}/projects/{two_orgs['project']['id']}/qa/sample",
                    json={"rate": 1.0, "annotator": "beta_admin"}, headers=a)
    assert r.status_code == 404
    # Team list only shows the org's own people.
    team = client.get(f"{API}/projects/{pb['id']}/assignments", headers=b).json()["users"]
    assert [u["user"] for u in team] == ["beta_admin"]


def test_annotator_of_one_org_is_isolated_too(client, two_orgs):
    ann = auth(client.post(f"{API}/auth/login", json={"username": "acme_ann", "password": "acme-ann-pw"}))
    b = two_orgs["b"]
    pb = client.post(f"{API}/projects", json={"name": "Beta streets"}, headers=b).json()
    assert client.get(f"{API}/projects/{pb['id']}", headers=ann).status_code == 404
    assert [p["name"] for p in client.get(f"{API}/projects", headers=ann).json()] == ["Acme streets"]


def test_legacy_data_moves_into_default_org(tmp_path, monkeypatch):
    """A database from before organizations: users/projects without org_id get a Default organization,
    and extra legacy admins become managers (one admin per organization)."""


    from backend.app import config, db
    from backend.app.main import seed_admin
    from backend.app.models import Organization, Project, User
    from backend.app.security import hash_password

    monkeypatch.setenv("ANNOTATOR_DATA_DIR", str(tmp_path))
    config.reset_settings()
    db.init_engine()
    with db.session_scope() as s:
        s.add_all([User(username="old_admin", password_hash=hash_password("x"), role="admin"),
                   User(username="old_admin2", password_hash=hash_password("x"), role="admin"),
                   User(username="old_ann", password_hash=hash_password("x"), role="annotator"),
                   Project(name="Old project")])
    seed_admin()
    with db.session_scope() as s:
        orgs = s.query(Organization).all()
        assert [o.name for o in orgs] == ["Default organization"]
        assert {u.org_id for u in s.query(User)} == {orgs[0].id}
        assert {p.org_id for p in s.query(Project)} == {orgs[0].id}
        roles = sorted(u.role for u in s.query(User))
        assert roles == ["admin", "annotator", "manager"]
    db._engine = db._SessionLocal = None
    config.reset_settings()



def test_production_without_admin_password_waits_for_registration(tmp_path, monkeypatch):
    from backend.app import config, db
    from backend.app.main import seed_admin
    from backend.app.models import User

    monkeypatch.setenv("ANNOTATOR_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("ANNOTATOR_PRODUCTION", "1")
    monkeypatch.delenv("ANNOTATOR_ADMIN_PASSWORD", raising=False)
    config.reset_settings()
    db.init_engine()
    seed_admin()  # no error, no user
    with db.session_scope() as s:
        assert s.query(User).count() == 0
    db._engine = db._SessionLocal = None
    config.reset_settings()
