"""End-to-end API workflow: upload -> prelabel -> review -> QA -> export."""
from __future__ import annotations

import io
import json
import zipfile

from .conftest import add_user, login, make_image, upload

API = "/api/v1"


def test_auth_required(client):
    assert client.get(f"{API}/projects").status_code == 401
    r = client.post(f"{API}/auth/login", json={"username": "admin", "password": "wrong"})
    assert r.status_code == 401


def test_annotator_cannot_create_project(client, admin):
    ann = add_user(client, admin, "alice")
    assert client.post(f"{API}/projects", json={"name": "x"}, headers=ann).status_code == 403


def test_project_has_default_taxonomy(project):
    names = [c["name"] for c in project["categories"]]
    for expected in ("person", "tree", "stop_sign", "dog", "car", "bicycle", "rider"):
        assert expected in names
    assert project["settings"]["detector"] == "mock"


def test_upload_dedupes_and_prelabels(client, admin, project):
    res = upload(client, admin, project["id"], [1, 2, 3])
    assert res["created"] == 3
    job = client.get(f"{API}/jobs/{res['prelabel_job_id']}", headers=admin).json()
    assert job["status"] == "done", job
    again = upload(client, admin, project["id"], [1])
    assert again["results"][0]["status"] == "duplicate"
    bad = client.post(f"{API}/projects/{project['id']}/images",
                      files=[("files", ("x.jpg", b"not an image", "image/jpeg"))], headers=admin).json()
    assert bad["results"][0]["status"] == "error"
    imgs = client.get(f"{API}/projects/{project['id']}/images", headers=admin).json()
    assert imgs["total"] == 3
    assert all(i["status"] == "PRELABELED" for i in imgs["items"])


def test_review_flow_with_lease_and_versioning(client, admin, project):
    pid = project["id"]
    upload(client, admin, pid, [1, 2])
    alice = add_user(client, admin, "alice")
    bob = add_user(client, admin, "bob")

    a = client.get(f"{API}/projects/{pid}/tasks/next", headers=alice).json()["image"]
    b = client.get(f"{API}/projects/{pid}/tasks/next", headers=bob).json()["image"]
    assert a and b and a["id"] != b["id"], "two annotators must never get the same image"
    assert client.get(f"{API}/projects/{pid}/tasks/next", headers=bob).json()["image"]["id"] == b["id"], \
        "own unfinished lease is returned first"
    # Bob cannot edit Alice's image.
    r = client.put(f"{API}/images/{a['id']}/annotations", json={"version": a["version"], "annotations": []},
                   headers=bob)
    assert r.status_code == 409

    model_boxes = a["annotations"]
    assert model_boxes and all(x["source"] == "model" for x in model_boxes)
    person = next(c for c in project["categories"] if c["name"] == "person")
    dog = next(c for c in project["categories"] if c["name"] == "dog")
    edited = dict(model_boxes[0])
    edited["category_id"] = dog["id"]
    new_box = {"category_id": person["id"], "bbox": [10, 10, 50, 120], "status": "accepted",
               "attributes": {"occluded": "partial", "bogus": 1}}
    body = {"version": a["version"],
            "annotations": [edited, *[m for m in model_boxes[2:]], new_box]}  # drop model_boxes[1]
    r = client.put(f"{API}/images/{a['id']}/annotations", json=body, headers=alice)
    assert r.status_code == 200, r.text
    saved = r.json()
    assert saved["version"] == a["version"] + 1
    by_id = {x["id"]: x for x in saved["annotations"]}
    assert by_id[edited["id"]]["source"] == "model_edited"
    if len(model_boxes) > 1:
        assert by_id[model_boxes[1]["id"]]["status"] == "rejected"  # kept for metrics
    human = [x for x in saved["annotations"] if x["source"] == "human"]
    assert len(human) == 1 and human[0]["attributes"] == {"occluded": "partial"}

    # Stale version -> conflict
    r = client.put(f"{API}/images/{a['id']}/annotations", json=body, headers=alice)
    assert r.status_code == 409

    r = client.post(f"{API}/images/{a['id']}/submit", json={"accept_all": True}, headers=alice)
    assert r.status_code == 200, r.text
    assert r.json()["status"] == "REVIEWED"
    final = client.get(f"{API}/images/{a['id']}", headers=alice).json()
    assert all(x["status"] in ("accepted", "rejected") for x in final["annotations"])

    hist = client.get(f"{API}/images/{a['id']}/history", headers=admin).json()
    actions = [h["action"] for h in hist]
    assert {"prelabel", "relabel", "create", "submit"} <= set(actions)


def test_submit_blocks_on_duplicates_and_pending(client, admin, project):
    pid = project["id"]
    upload(client, admin, pid, [5])
    img = client.get(f"{API}/projects/{pid}/tasks/next", headers=admin).json()["image"]
    car = next(c for c in project["categories"] if c["name"] == "car")
    box = {"category_id": car["id"], "bbox": [100, 100, 80, 60], "status": "proposed"}
    dup = {"category_id": car["id"], "bbox": [101, 100, 80, 60], "status": "accepted"}
    r = client.put(f"{API}/images/{img['id']}/annotations",
                   json={"version": img["version"], "annotations": [box, dup]}, headers=admin)
    assert r.status_code == 200
    assert any(i["code"] == "duplicate" for i in r.json()["issues"])
    r = client.post(f"{API}/images/{img['id']}/submit", json={"accept_all": False}, headers=admin)
    assert r.status_code == 422
    codes = {i["code"] for i in r.json()["detail"]["issues"]}
    assert {"duplicate", "needs_review"} <= codes


def test_bbox_clamped_to_image(client, admin, project):
    pid = project["id"]
    upload(client, admin, pid, [6])
    img = client.get(f"{API}/projects/{pid}/tasks/next", headers=admin).json()["image"]
    car = next(c for c in project["categories"] if c["name"] == "car")
    r = client.put(f"{API}/images/{img['id']}/annotations", json={"version": img["version"], "annotations": [
        {"category_id": car["id"], "bbox": [600, -20, 100, 100]}]}, headers=admin)
    x, y, w, h = next(a for a in r.json()["annotations"] if a["source"] == "human")["bbox"]
    assert (x, y, w, h) == (600, 0, 40, 80)


def test_flag_and_unflag(client, admin, project):
    pid = project["id"]
    upload(client, admin, pid, [7])
    img = client.get(f"{API}/projects/{pid}/tasks/next", headers=admin).json()["image"]
    r = client.post(f"{API}/images/{img['id']}/flag", json={"reason": "privacy", "note": "face"}, headers=admin)
    assert r.json()["status"] == "FLAGGED"
    assert client.get(f"{API}/projects/{pid}/tasks/next", headers=admin).json()["image"] is None
    r = client.post(f"{API}/images/{img['id']}/unflag", json={"action": "requeue"}, headers=admin)
    assert r.json()["status"] == "PRELABELED"


def test_qa_reject_then_fix_then_approve(client, admin, project):
    pid = project["id"]
    upload(client, admin, pid, [8])
    alice = add_user(client, admin, "alice")
    rev = add_user(client, admin, "rita", role="reviewer")
    img = client.get(f"{API}/projects/{pid}/tasks/next", headers=alice).json()["image"]
    assert client.post(f"{API}/images/{img['id']}/submit", json={"accept_all": True}, headers=alice).status_code == 200

    # Reviewer can't QA her own work; annotator can't sample.
    r = client.post(f"{API}/projects/{pid}/qa/sample", json={"rate": 1.0}, headers=admin)
    assert r.json()["sampled"] == 1
    qa = client.get(f"{API}/projects/{pid}/qa/next", headers=rev).json()["image"]
    assert qa["id"] == img["id"]
    r = client.post(f"{API}/images/{img['id']}/qa", json={"approve": False, "comment": "missed a dog"}, headers=rev)
    assert r.json()["status"] == "QA_REJECTED"

    again = client.get(f"{API}/projects/{pid}/tasks/next", headers=alice).json()["image"]
    assert again["id"] == img["id"] and again["qa_comment"] == "missed a dog"
    client.post(f"{API}/images/{img['id']}/submit", json={"accept_all": True}, headers=alice)
    qa = client.get(f"{API}/projects/{pid}/qa/next", headers=rev).json()["image"]
    assert qa["id"] == img["id"], "fixed image goes back to QA"
    assert client.post(f"{API}/images/{img['id']}/qa", json={"approve": True}, headers=rev).json()["status"] \
        == "QA_APPROVED"

    m = client.get(f"{API}/projects/{pid}/metrics", headers=admin).json()
    assert m["qa"] == {"approved": 1, "rejected": 1, "rejection_rate": 0.5}
    assert m["per_annotator"][0]["user"] == "alice"


def test_reopen_reviewed_image(client, admin, project):
    pid = project["id"]
    upload(client, admin, pid, [9])
    alice = add_user(client, admin, "alice")
    bob = add_user(client, admin, "bob")
    img = client.get(f"{API}/projects/{pid}/tasks/next", headers=alice).json()["image"]
    client.post(f"{API}/images/{img['id']}/submit", json={"accept_all": True}, headers=alice)
    assert client.post(f"{API}/images/{img['id']}/open", headers=bob).status_code == 403
    r = client.post(f"{API}/images/{img['id']}/open", headers=alice)
    assert r.status_code == 200 and r.json()["status"] == "IN_REVIEW"


def _review_all(client, headers, pid):
    while True:
        img = client.get(f"{API}/projects/{pid}/tasks/next", headers=headers).json()["image"]
        if not img:
            break
        r = client.post(f"{API}/images/{img['id']}/submit", json={"accept_all": True}, headers=headers)
        assert r.status_code == 200, r.text


def _export(client, headers, pid, **opts):
    r = client.post(f"{API}/projects/{pid}/exports", json=opts, headers=headers)
    assert r.status_code == 200, r.text
    job = client.get(f"{API}/jobs/{r.json()['job_id']}", headers=headers).json()
    assert job["status"] == "done", job
    vid = job["result"]["dataset_version_id"]
    data = client.get(f"{API}/exports/{vid}/download", headers=headers).content
    return job["result"], zipfile.ZipFile(io.BytesIO(data))


def test_exports_all_formats(client, admin, project):
    pid = project["id"]
    upload(client, admin, pid, list(range(10, 20)))
    _review_all(client, admin, pid)

    res, zf = _export(client, admin, pid, format="coco")
    names = zf.namelist()
    assert "manifest.json" in names
    assert any(n.startswith("annotations/instances_train") for n in names)
    assert sum(1 for n in names if n.startswith("images/")) == 10
    total = 0
    for n in names:
        if n.startswith("annotations/"):
            coco = json.loads(zf.read(n))
            total += len(coco["annotations"])
            for a in coco["annotations"]:
                assert len(a["bbox"]) == 4 and a["area"] > 0
    assert total == res["boxes"]
    manifest = json.loads(zf.read("manifest.json"))
    assert manifest["stats"]["images"] == 10 and manifest["stats"]["model_versions"] == ["mock:1"]

    _, zf = _export(client, admin, pid, format="yolo", include_images=False)
    assert "data.yaml" in zf.namelist()
    for n in zf.namelist():
        if n.startswith("labels/"):
            for line in zf.read(n).decode().splitlines():
                cls, *vals = line.split()
                assert int(cls) >= 0 and all(0 <= float(v) <= 1 for v in vals)

    _, zf = _export(client, admin, pid, format="voc", include_images=False)
    assert any(n.startswith("Annotations/") and n.endswith(".xml") for n in zf.namelist())

    _, zf = _export(client, admin, pid, format="csv", include_images=False, split={"train": 1.0})
    rows = zf.read("annotations.csv").decode().splitlines()
    assert rows[0].startswith("image,split,width,height,category")

    versions = client.get(f"{API}/projects/{pid}/exports", headers=admin).json()
    assert [v["name"] for v in versions] == ["v4", "v3", "v2", "v1"]


def test_export_excludes_unreviewed(client, admin, project):
    pid = project["id"]
    upload(client, admin, pid, [30, 31])
    res, _ = _export(client, admin, pid, format="csv", include_images=False)
    assert res["images"] == 0


def test_auto_accept_policy(client, admin):
    r = client.post(f"{API}/projects", json={"name": "auto", "categories": [
        {"name": n.replace(" ", "_"), "aliases": [n]} for n in
        ("person", "car", "bicycle", "dog", "stop sign", "tree", "traffic light")], "settings": {
        "auto_accept": {"enabled": True, "qa_sample_rate": 1.0}, "bands": {"high": 0.0, "medium": 0.0}}},
        headers=admin)
    pid = r.json()["id"]
    upload(client, admin, pid, [40, 41])
    imgs = client.get(f"{API}/projects/{pid}/images", headers=admin).json()["items"]
    assert all(i["status"] == "AUTO_ACCEPTED" and i["qa_pending"] for i in imgs)


def test_signed_file_urls(client, admin, project):
    pid = project["id"]
    upload(client, admin, pid, [50])
    img = client.get(f"{API}/projects/{pid}/tasks/next", headers=admin).json()["image"]
    assert client.get(img["url"]).status_code == 200
    tampered = img["url"].replace("sig=", "sig=x")
    assert client.get(tampered).status_code == 403
    assert client.get(f"{API}/files/../../etc/passwd?exp=9999999999&sig=x").status_code in (403, 404)


def test_exif_orientation_normalized(client, admin, project):
    from PIL import Image

    img = Image.open(io.BytesIO(make_image(60, size=(200, 100))))
    exif = img.getexif()
    exif[0x0112] = 6  # rotate 90 CW
    buf = io.BytesIO()
    img.save(buf, "JPEG", exif=exif)
    r = client.post(f"{API}/projects/{project['id']}/images", files=[("files", ("r.jpg", buf.getvalue(), "image/jpeg"))],
                    data={"prelabel": "false"}, headers=admin).json()
    iid = r["results"][0]["image_id"]
    meta = client.get(f"{API}/images/{iid}", headers=admin).json()
    assert (meta["width"], meta["height"]) == (100, 200)


def test_phone_and_modern_formats_upload(client, admin, project):
    """Phone cameras write MPO JPEGs and HEIC; both (plus AVIF/GIF/WebP) must be accepted."""
    from PIL import Image

    def enc(fmt, **kw):
        img = Image.open(io.BytesIO(make_image(70 + len(fmt), size=(320, 240))))
        buf = io.BytesIO()
        img.save(buf, fmt, **kw)
        return buf.getvalue()

    mpo = enc("MPO", save_all=True, append_images=[Image.new("RGB", (320, 240), "blue")])
    files = [
        ("files", ("phone.jpg", mpo, "image/jpeg")),
        ("files", ("iphone.heic", enc("HEIF"), "image/heic")),
        ("files", ("photo.avif", enc("AVIF"), "image/avif")),
        ("files", ("anim.gif", enc("GIF"), "image/gif")),
        ("files", ("broken.jpg", b"\xff\xd8\xff\xe0 truncated", "image/jpeg")),
    ]
    r = client.post(f"{API}/projects/{project['id']}/images", files=files, data={"prelabel": "true"}, headers=admin)
    res = {x["file_name"]: x for x in r.json()["results"]}
    for name in ("phone.jpg", "iphone.heic", "photo.avif", "anim.gif"):
        assert res[name]["status"] == "created", res[name]
    assert res["broken.jpg"]["status"] == "error" and "not a readable image" in res["broken.jpg"]["detail"]
    # Non-browser formats are stored as JPEG so the editor can display them.
    img = client.get(f"{API}/images/{res['iphone.heic']['image_id']}", headers=admin).json()
    assert img["status"] == "PRELABELED" and ".jpg?" in img["url"]
    assert client.get(img["url"]).headers["content-type"] == "image/jpeg"


def test_same_object_two_classes_becomes_one_box_with_alternative(client, admin, project, monkeypatch):
    """Regression: YOLO saw one vehicle as car 0.42 + truck 0.41; relabeling produced a duplicate."""
    from backend.app.services import prelabel
    from ml.types import Detection

    class Fake:
        name, version = "fake", "fake:1"

        def class_names(self, classes):
            return ["car", "truck"]

        def predict(self, images, classes):
            return [[Detection((100, 100, 313, 335), "car", 0.42), Detection((99, 102, 314, 333), "truck", 0.41)]
                    for _ in images]

    monkeypatch.setattr(prelabel, "detector_for", lambda project: Fake())
    upload(client, admin, project["id"], [80])
    img = client.get(f"{API}/projects/{project['id']}/tasks/next", headers=admin).json()["image"]
    assert len(img["annotations"]) == 1
    box = img["annotations"][0]
    assert box["category"] == "car"
    assert [a["category"] for a in box["alternatives"]] == ["truck"]
    assert not img["issues"]
    # Switching to the alternative is a plain relabel; still one box, submit works.
    truck = box["alternatives"][0]["category_id"]
    r = client.put(f"{API}/images/{img['id']}/annotations", headers=admin, json={
        "version": img["version"], "annotations": [{**box, "category_id": truck}]})
    assert r.json()["annotations"][0]["category"] == "truck"
    assert client.post(f"{API}/images/{img['id']}/submit", json={"accept_all": True}, headers=admin).status_code == 200


def test_login_is_rate_limited(client, monkeypatch):
    from backend.app.api import auth

    auth._failures.clear()
    monkeypatch.setattr(auth.get_settings(), "login_max_failures", 3)
    for _ in range(3):
        assert client.post(f"{API}/auth/login", json={"username": "admin", "password": "nope"}).status_code == 401
    r = client.post(f"{API}/auth/login", json={"username": "admin", "password": "pw-admin"})
    assert r.status_code == 429, "correct password is still refused while throttled"
    auth._failures.clear()
    assert client.post(f"{API}/auth/login", json={"username": "admin", "password": "pw-admin"}).status_code == 200


def test_production_refuses_weak_admin_password(tmp_path, monkeypatch):
    import pytest

    from backend.app import config, db
    from backend.app.main import seed_admin

    monkeypatch.setenv("ANNOTATOR_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("ANNOTATOR_PRODUCTION", "1")
    monkeypatch.setenv("ANNOTATOR_ADMIN_PASSWORD", "admin")
    config.reset_settings()
    db.init_engine()
    with pytest.raises(RuntimeError, match="weak password"):
        seed_admin()
    monkeypatch.setenv("ANNOTATOR_ADMIN_PASSWORD", "a-long-enough-secret")
    config.reset_settings()
    seed_admin()
    db._engine = db._SessionLocal = None
    config.reset_settings()
