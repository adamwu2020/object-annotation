from __future__ import annotations

import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from backend.app import config, db


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("ANNOTATOR_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("ANNOTATOR_DETECTOR", "mock")
    monkeypatch.setenv("ANNOTATOR_RUN_JOBS_INLINE", "1")
    monkeypatch.setenv("ANNOTATOR_ADMIN_PASSWORD", "pw-admin")
    config.reset_settings()
    db._engine = None
    db._SessionLocal = None
    from backend.app.api import auth as auth_api
    from backend.app.main import create_app

    # Sign-in / sign-up throttles are in-memory; start every test with a clean slate.
    auth_api._failures.clear()
    auth_api._registrations.clear()

    with TestClient(create_app()) as c:
        yield c
    config.reset_settings()


def make_image(seed: int, size=(640, 480)) -> bytes:
    img = Image.new("RGB", size, (seed * 37 % 255, seed * 91 % 255, seed * 53 % 255))
    d = ImageDraw.Draw(img)
    for k in range(5):
        x0, y0 = seed * 13 % 300 + k * 40, k * 30
        d.rectangle([x0, y0, x0 + 40 + seed * 7 % 60, y0 + 50 + k * 10],
                    fill=((seed + k) * 70 % 255, k * 40, 200))
    buf = io.BytesIO()
    img.save(buf, "JPEG")
    return buf.getvalue()


def login(client, username, password) -> dict:
    r = client.post("/api/v1/auth/login", json={"username": username, "password": password})
    assert r.status_code == 200, r.text
    return {"Authorization": f"Bearer {r.json()['token']}"}


@pytest.fixture()
def admin(client):
    return login(client, "admin", "pw-admin")


@pytest.fixture()
def project(client, admin):
    r = client.post("/api/v1/projects", json={"name": "SF Streets"}, headers=admin)
    assert r.status_code == 201, r.text
    return r.json()


def add_user(client, admin, name, role="annotator"):
    pw = f"pw-{name}-secret"
    r = client.post("/api/v1/users", json={"username": name, "password": pw, "role": role}, headers=admin)
    assert r.status_code == 201, r.text
    return login(client, name, pw)


def upload(client, headers, project_id, seeds, prelabel=True):
    files = [("files", (f"img_{s:04d}.jpg", make_image(s), "image/jpeg")) for s in seeds]
    r = client.post(f"/api/v1/projects/{project_id}/images", files=files,
                    data={"prelabel": str(prelabel).lower()}, headers=headers)
    assert r.status_code == 200, r.text
    return r.json()
