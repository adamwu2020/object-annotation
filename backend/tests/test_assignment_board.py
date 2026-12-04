"""Team tab assignment board: set nobody / one / several annotators on many images at once."""
from __future__ import annotations

from .conftest import add_user, make_image, upload

API = "/api/v1"


def setup(client, admin, project, n=3, users=("ann1", "ann2", "ann3", "ann4")):
    pid = project["id"]
    upload(client, admin, pid, list(range(500, 500 + n)))
    heads = {u: add_user(client, admin, u) for u in users}
    ids = [i["id"] for i in client.get(f"{API}/projects/{pid}/images", headers=admin).json()["items"]]
    return pid, heads, ids


def set_to(client, admin, pid, ids, users):
    r = client.post(f"{API}/projects/{pid}/assignments/set", json={"image_ids": ids, "users": users}, headers=admin)
    assert r.status_code == 200, r.text
    return r.json()


def board(client, admin, pid, **params):
    return {i["id"]: i for i in client.get(f"{API}/projects/{pid}/images", params=params, headers=admin).json()["items"]}


def people(row):
    return sorted(p["user"] for p in row["annotators"])


def test_one_person_and_unassign(client, admin, project):
    pid, h, ids = setup(client, admin, project)
    assert set_to(client, admin, pid, ids[:2], ["ann1"]) == {"updated": 2, "skipped": {}}
    b = board(client, admin, pid)
    assert people(b[ids[0]]) == ["ann1"] and b[ids[0]]["annotators"][0]["kind"] == "assigned"
    assert set(board(client, admin, pid, assigned="ann1")) == set(ids[:2])
    assert set(board(client, admin, pid, assigned="none")) == {ids[2]}
    set_to(client, admin, pid, ids[:1], [])
    assert people(board(client, admin, pid)[ids[0]]) == []


def test_several_people_starts_independent_labeling(client, admin, project):
    pid, h, ids = setup(client, admin, project)
    set_to(client, admin, pid, ids, ["ann1", "ann2", "ann3"])
    b = board(client, admin, pid)
    assert all(r["status"] == "CONSENSUS" and people(r) == ["ann1", "ann2", "ann3"] for r in b.values())
    assert all(p["kind"] == "shared" and p["status"] == "todo" for r in b.values() for p in r["annotators"])
    assert set(board(client, admin, pid, assigned="ann2")) == set(ids)


def test_reassign_keeps_work_of_people_who_stay(client, admin, project):
    pid, h, ids = setup(client, admin, project, n=1)
    set_to(client, admin, pid, ids, ["ann1", "ann2", "ann3"])
    img = client.get(f"{API}/projects/{pid}/tasks/next", headers=h["ann1"]).json()["image"]
    car = next(c["id"] for c in project["categories"] if c["name"] == "car")
    client.put(f"{API}/images/{img['id']}/annotations", headers=h["ann1"], json={
        "version": img["version"], "annotations": [{"category_id": car, "bbox": [5, 5, 50, 50]}]})
    set_to(client, admin, pid, ids, ["ann1", "ann4"])  # ann2, ann3 out; ann4 in
    row = board(client, admin, pid)[ids[0]]
    assert people(row) == ["ann1", "ann4"] and row["status"] == "CONSENSUS"
    mine = client.get(f"{API}/images/{ids[0]}", headers=h["ann1"]).json()
    live = [a["category"] for a in mine["annotations"] if a["status"] != "rejected"]
    assert live == ["car"], "ann1's edits survive the reassignment"
    assert client.get(f"{API}/projects/{pid}/tasks/next", headers=h["ann2"]).json()["image"] is None
    assert client.get(f"{API}/projects/{pid}/tasks/next", headers=h["ann4"]).json()["image"]["task"]


def test_removing_the_last_holdout_merges(client, admin, project):
    pid, h, ids = setup(client, admin, project, n=1)
    set_to(client, admin, pid, ids, ["ann1", "ann2", "ann3"])
    for u in ("ann1", "ann2"):
        img = client.get(f"{API}/projects/{pid}/tasks/next", headers=h[u]).json()["image"]
        client.post(f"{API}/images/{img['id']}/submit", json={"accept_all": True}, headers=h[u])
    set_to(client, admin, pid, ids, ["ann1", "ann2"])
    assert board(client, admin, pid)[ids[0]]["status"] == "REVIEWED"


def test_back_to_one_person_or_nobody(client, admin, project):
    pid, h, ids = setup(client, admin, project, n=2)
    set_to(client, admin, pid, ids, ["ann1", "ann2"])
    set_to(client, admin, pid, ids[:1], ["ann3"])
    set_to(client, admin, pid, ids[1:], [])
    b = board(client, admin, pid)
    assert b[ids[0]]["status"] == "PRELABELED" and people(b[ids[0]]) == ["ann3"]
    assert b[ids[1]]["status"] == "PRELABELED" and people(b[ids[1]]) == []
    img = client.get(f"{API}/projects/{pid}/tasks/next", headers=h["ann3"]).json()["image"]
    assert img["id"] == ids[0] and img["task"] is None


def test_skips_finished_busy_and_unlabeled(client, admin, project):
    pid, h, ids = setup(client, admin, project, n=3)
    done = client.get(f"{API}/projects/{pid}/tasks/next", headers=h["ann1"]).json()["image"]
    client.post(f"{API}/images/{done['id']}/submit", json={"accept_all": True}, headers=h["ann1"])
    busy = client.get(f"{API}/projects/{pid}/tasks/next", headers=h["ann2"]).json()["image"]  # leased, open
    upl = client.post(f"{API}/projects/{pid}/images", headers=admin, data={"prelabel": "false"},
                      files=[("files", ("raw.jpg", make_image(999), "image/jpeg"))]).json()
    raw = upl["results"][0]["image_id"]
    r = set_to(client, admin, pid, [done["id"], busy["id"], raw, "nope"], ["ann3", "ann4"])
    assert r["updated"] == 0
    assert r["skipped"] == {"already finished": 1, "open in someone's editor right now": 1,
                            "not pre-labeled yet (needed for several people)": 1, "not found": 1}
    # One person is fine for a not-yet-pre-labeled image.
    assert set_to(client, admin, pid, [raw], ["ann3"])["updated"] == 1


def test_board_filters_and_select_all(client, admin, project):
    pid, h, ids = setup(client, admin, project, n=3)
    img = client.get(f"{API}/projects/{pid}/tasks/next", headers=h["ann1"]).json()["image"]
    client.post(f"{API}/images/{img['id']}/submit", json={"accept_all": True}, headers=h["ann1"])
    unfinished = client.get(f"{API}/projects/{pid}/images", params={"status": "unfinished"}, headers=admin).json()
    assert unfinished["total"] == 2
    all_ids = client.get(f"{API}/projects/{pid}/images", params={"status": "unfinished", "ids_only": True},
                         headers=admin).json()["ids"]
    assert sorted(all_ids) == sorted(i for i in ids if i != img["id"])


def test_validation_and_permissions(client, admin, project):
    pid, h, ids = setup(client, admin, project, n=1, users=("ann1", "ann2", "ann3", "ann4", "ann5", "ann6"))
    r = client.post(f"{API}/projects/{pid}/assignments/set", headers=admin,
                    json={"image_ids": ids, "users": ["ann1", "ann2", "ann3", "ann4", "ann5", "ann6"]})
    assert r.status_code == 422
    r = client.post(f"{API}/projects/{pid}/assignments/set", headers=admin, json={"image_ids": ids, "users": ["ghost"]})
    assert r.status_code == 404
    r = client.post(f"{API}/projects/{pid}/assignments/set", headers=h["ann1"], json={"image_ids": ids, "users": []})
    assert r.status_code == 403
    other = client.post(f"{API}/auth/register", json={"org_name": "Other", "email": "o@o.io",
                                                       "admin_name": "o_admin", "password": "other-strong-pw"})
    oh = {"Authorization": f"Bearer {other.json()['token']}"}
    assert client.post(f"{API}/projects/{pid}/assignments/set", headers=oh,
                       json={"image_ids": ids, "users": []}).status_code == 404
