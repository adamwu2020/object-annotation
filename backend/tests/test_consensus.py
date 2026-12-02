"""Consensus labeling: one image, several independent annotators, automatic merge."""
from __future__ import annotations

from .conftest import add_user, upload

API = "/api/v1"


def setup_project(client, admin, project, n_images=1, users=("ann1", "ann2", "ann3")):
    pid = project["id"]
    upload(client, admin, pid, list(range(300, 300 + n_images)))
    heads = {u: add_user(client, admin, u) for u in users}
    return pid, heads


def take(client, h, pid):
    return client.get(f"{API}/projects/{pid}/tasks/next", headers=h).json()["image"]


def put(client, h, img, anns):
    r = client.put(f"{API}/images/{img['id']}/annotations", headers=h,
                   json={"version": img["version"], "annotations": anns})
    assert r.status_code == 200, r.text
    return r.json()


def submit(client, h, img, accept_all=True):
    return client.post(f"{API}/images/{img['id']}/submit", json={"accept_all": accept_all}, headers=h)


def cat_id(project, name):
    return next(c["id"] for c in project["categories"] if c["name"] == name)


def start_consensus(client, admin, pid, users, **kw):
    r = client.post(f"{API}/projects/{pid}/consensus", json={"users": list(users), **kw}, headers=admin)
    assert r.status_code == 200, r.text
    return r.json()


def test_each_annotator_gets_a_private_copy(client, admin, project):
    pid, h = setup_project(client, admin, project, users=("ann1", "ann2", "outsider"))
    assert start_consensus(client, admin, pid, ["ann1", "ann2"], count=1)["images"] == 1
    a = take(client, h["ann1"], pid)
    b = take(client, h["ann2"], pid)
    assert a["id"] == b["id"] and a["task"] and b["task"] and a["task"]["id"] != b["task"]["id"]
    assert a["status"] == "CONSENSUS"
    # ann1 adds a dog; ann2 must not see it.
    dog = {"category_id": cat_id(project, "dog"), "bbox": [10, 10, 60, 40], "status": "accepted"}
    put(client, h["ann1"], a, a["annotations"] + [dog])
    b2 = client.get(f"{API}/images/{b['id']}", headers=h["ann2"]).json()
    assert len(b2["annotations"]) == len(b["annotations"])
    # Someone not assigned never gets it and can't peek.
    assert take(client, h["outsider"], pid) is None
    assert client.get(f"{API}/images/{a['id']}", headers=h["outsider"]).status_code == 403
    # The image's own (final) set is untouched while labeling is in progress.
    final = client.get(f"{API}/images/{a['id']}", headers=admin).json()
    assert final["task"] is None and final["consensus"]["annotators"] == 2 and final["consensus"]["submitted"] == 0


def test_full_agreement_merges_to_reviewed(client, admin, project):
    pid, h = setup_project(client, admin, project)
    start_consensus(client, admin, pid, ["ann1", "ann2", "ann3"], count=1)
    for i, u in enumerate(("ann1", "ann2", "ann3")):
        img = take(client, h[u], pid)
        r = submit(client, h[u], img)
        assert r.status_code == 200, r.text
        assert r.json()["image_status"] == ("REVIEWED" if i == 2 else "CONSENSUS")
    final = client.get(f"{API}/images/{img['id']}", headers=admin).json()
    assert final["status"] == "REVIEWED" and final["consensus"]["agreement"] == 1.0
    accepted = [a for a in final["annotations"] if a["status"] == "accepted"]
    assert accepted and all(a["consensus"]["votes"] == 3 for a in accepted)
    assert all(a["source"] == "model" for a in accepted), "unchanged model boxes keep model credit"
    # Exportable like any reviewed image.
    job = client.post(f"{API}/projects/{pid}/exports", json={"format": "csv", "include_images": False}, headers=admin).json()
    assert client.get(f"{API}/jobs/{job['job_id']}", headers=admin).json()["result"]["images"] == 1


def test_majority_class_wins(client, admin, project):
    pid, h = setup_project(client, admin, project)
    start_consensus(client, admin, pid, ["ann1", "ann2", "ann3"], count=1)
    car, truck = cat_id(project, "car"), cat_id(project, "truck")
    box = [100, 100, 120, 80]
    for u, cls, dx in (("ann1", car, 0), ("ann2", car, 4), ("ann3", truck, -3)):
        img = take(client, h[u], pid)
        img = put(client, h[u], img, [{"category_id": cls, "bbox": [box[0] + dx, box[1], box[2], box[3]]}])
        assert submit(client, h[u], img).status_code == 200
    final = client.get(f"{API}/images/{img['id']}", headers=admin).json()
    live = [a for a in final["annotations"] if a["status"] != "rejected"]
    assert len(live) == 1 and live[0]["category"] == "car" and live[0]["status"] == "accepted"
    assert abs(live[0]["bbox"][0] - 102) < 0.01, "position is the mean of the majority's boxes"
    assert live[0]["consensus"]["classes"] == {"car": 2, "truck": 1}
    assert final["status"] == "REVIEWED" and final["consensus"]["agreement"] == 0.0  # not unanimous
    m = client.get(f"{API}/projects/{pid}/metrics", headers=admin).json()["consensus"]
    per = {r["user"]: r["agreement"] for r in m["per_annotator"]}
    assert per["ann1"] == 1.0 and per["ann2"] == 1.0 and per["ann3"] < 1.0


def test_disagreement_goes_to_reviewer(client, admin, project):
    pid, h = setup_project(client, admin, project, users=("ann1", "ann2"))
    rev = add_user(client, admin, "rita", role="reviewer")
    start_consensus(client, admin, pid, ["ann1", "ann2"], count=1)
    car, dog = cat_id(project, "car"), cat_id(project, "dog")
    a = take(client, h["ann1"], pid)
    a = put(client, h["ann1"], a, [{"category_id": car, "bbox": [50, 50, 100, 60]},
                                    {"category_id": dog, "bbox": [300, 200, 50, 40]}])  # only ann1 saw a dog
    submit(client, h["ann1"], a)
    b = take(client, h["ann2"], pid)
    b = put(client, h["ann2"], b, [{"category_id": car, "bbox": [52, 50, 100, 60]}])
    r = submit(client, h["ann2"], b)
    assert r.json()["image_status"] == "ADJUDICATION"

    # Participants can't settle it; a reviewer gets it first in the QA queue.
    assert client.get(f"{API}/projects/{pid}/qa/next", headers=h["ann1"]).status_code == 403
    q = client.get(f"{API}/projects/{pid}/qa/next", headers=rev).json()["image"]
    assert q["id"] == a["id"] and q["status"] == "ADJUDICATION" and sorted(q["consensus"]["users"]) == ["ann1", "ann2"]
    disputed = [x for x in q["annotations"] if x["status"] == "proposed"]
    agreed = [x for x in q["annotations"] if x["status"] == "accepted"]
    assert len(disputed) == 1 and disputed[0]["category"] == "dog" and disputed[0]["consensus"]["votes"] == 1
    assert len(agreed) == 1 and agreed[0]["category"] == "car"
    # Approving with an unsettled box is refused; reject isn't offered for adjudication.
    assert client.post(f"{API}/images/{q['id']}/qa", json={"approve": True}, headers=rev).status_code == 422
    assert client.post(f"{API}/images/{q['id']}/qa", json={"approve": False}, headers=rev).status_code == 400
    # Reviewer keeps the dog (confirms it), then approves.
    keep = [{**x, "status": "accepted"} for x in q["annotations"] if x["status"] != "rejected"]
    put(client, rev, q, keep)
    r = client.post(f"{API}/images/{q['id']}/qa", json={"approve": True}, headers=rev)
    assert r.status_code == 200 and r.json()["status"] == "QA_APPROVED"
    final = client.get(f"{API}/images/{q['id']}", headers=admin).json()
    assert sorted(x["category"] for x in final["annotations"] if x["status"] == "accepted") == ["car", "dog"]


def test_reopen_before_merge_only(client, admin, project):
    pid, h = setup_project(client, admin, project, users=("ann1", "ann2"))
    start_consensus(client, admin, pid, ["ann1", "ann2"], count=1)
    a = take(client, h["ann1"], pid)
    submit(client, h["ann1"], a)
    assert submit(client, h["ann1"], a).status_code == 409  # already submitted
    assert client.put(f"{API}/images/{a['id']}/annotations", headers=h["ann1"],
                      json={"version": 99, "annotations": []}).status_code == 409
    r = client.post(f"{API}/images/{a['id']}/open", headers=h["ann1"])
    assert r.status_code == 200 and r.json()["task"]["status"] == "in_progress"
    submit(client, h["ann1"], r.json())
    b = take(client, h["ann2"], pid)
    submit(client, h["ann2"], b)
    # Merged now: no more private task, so it behaves like a normal reviewed image.
    assert client.get(f"{API}/images/{a['id']}", headers=h["ann1"]).json()["task"] is None


def test_cancel_unfinished_annotator_merges_the_rest(client, admin, project):
    pid, h = setup_project(client, admin, project)
    start_consensus(client, admin, pid, ["ann1", "ann2", "ann3"], count=1)
    for u in ("ann1", "ann2"):
        submit(client, h[u], take(client, h[u], pid))
    team = {r["user"]: r for r in client.get(f"{API}/projects/{pid}/assignments", headers=admin).json()["users"]}
    assert team["ann3"]["consensus_todo"] == 1 and team["ann1"]["consensus_done"] == 1
    r = client.post(f"{API}/projects/{pid}/consensus/cancel", json={"user": "ann3"}, headers=admin)
    assert r.json() == {"cancelled": 1}
    imgs = client.get(f"{API}/projects/{pid}/images", headers=admin).json()["items"]
    assert imgs[0]["status"] == "REVIEWED"
    assert take(client, h["ann3"], pid) is None


def test_cancel_everyone_returns_image_to_queue(client, admin, project):
    pid, h = setup_project(client, admin, project, users=("ann1", "ann2"))
    start_consensus(client, admin, pid, ["ann1", "ann2"], count=1)
    client.post(f"{API}/projects/{pid}/consensus/cancel", json={}, headers=admin)
    img = client.get(f"{API}/projects/{pid}/images", headers=admin).json()["items"][0]
    assert img["status"] == "PRELABELED"
    assert take(client, h["ann1"], pid)["task"] is None  # normal single-annotator work again


def test_validation_and_permissions(client, admin, project):
    pid, h = setup_project(client, admin, project, n_images=2, users=("ann1", "ann2"))
    one = client.post(f"{API}/projects/{pid}/consensus", json={"users": ["ann1"], "count": 1}, headers=admin)
    assert one.status_code == 422
    dup = client.post(f"{API}/projects/{pid}/consensus", json={"users": ["ann1", "ann1"], "count": 1}, headers=admin)
    assert dup.status_code == 422
    ghost = client.post(f"{API}/projects/{pid}/consensus", json={"users": ["ann1", "ghost"], "count": 1}, headers=admin)
    assert ghost.status_code == 404
    by_annotator = client.post(f"{API}/projects/{pid}/consensus", json={"users": ["ann1", "ann2"], "count": 1},
                               headers=h["ann1"])
    assert by_annotator.status_code == 403
    # An image someone is already reviewing is not taken over.
    busy = take(client, admin, pid)
    r = start_consensus(client, admin, pid, ["ann1", "ann2"], image_ids=[busy["id"]])
    assert r["images"] == 0
    # Assigned-to-me counts include consensus tasks.
    start_consensus(client, admin, pid, ["ann1", "ann2"], count=5)
    assert client.get(f"{API}/projects", headers=h["ann1"]).json()[0]["assigned_to_me"] == 1


def test_other_org_cannot_use_consensus_endpoints(client, admin, project):
    pid, h = setup_project(client, admin, project, users=("ann1", "ann2"))
    other = client.post(f"{API}/auth/register", json={"org_name": "Other Org", "email": "o@o.io",
                                                       "admin_name": "other_admin", "password": "other-strong-pw"})
    oh = {"Authorization": f"Bearer {other.json()['token']}"}
    assert client.post(f"{API}/projects/{pid}/consensus", json={"users": ["ann1", "ann2"], "count": 1},
                       headers=oh).status_code == 404
    assert client.post(f"{API}/projects/{pid}/consensus/cancel", json={}, headers=oh).status_code == 404
