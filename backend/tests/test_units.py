from __future__ import annotations

import io
import json
import zipfile
from collections import Counter

from backend.app.exporters import WRITERS, ExAnnotation, ExCategory, ExImage
from backend.app.exporters.split import stratified_split
from backend.app.services.prelabel import apply_rider_heuristic, uncertainty_score
from backend.app.services.taxonomy import band_of
from ml.types import Detection


def test_uncertainty_prioritises_ambiguous_images():
    confident = uncertainty_score([0.95, 0.97, 0.9])
    ambiguous = uncertainty_score([0.5, 0.45, 0.55])
    assert ambiguous > confident
    assert uncertainty_score([]) == 0.5


def test_bands():
    assert band_of(0.8, 0.7, 0.4) == "high"
    assert band_of(0.5, 0.7, 0.4) == "medium"
    assert band_of(0.2, 0.7, 0.4) == "low"
    assert band_of(None, 0.7, 0.4) == "human"


def test_rider_heuristic():
    bike = Detection((100, 150, 200, 260), "bicycle", 0.9)
    on_bike = Detection((120, 60, 180, 220), "person", 0.9)
    walking = Detection((400, 60, 450, 250), "person", 0.9)
    out = apply_rider_heuristic([bike, on_bike, walking])
    assert [d.category for d in out] == ["bicycle", "rider", "person"]


def test_split_is_deterministic_stratified_and_group_aware():
    items = []
    for i in range(200):
        classes = ["car"] * 3 + (["dog"] if i % 10 == 0 else [])
        items.append((f"im{i}", classes, f"seq{i // 4}"))
    ratios = {"train": 0.8, "val": 0.1, "test": 0.1}
    a = stratified_split(items, ratios, seed=1)
    assert a == stratified_split(items, ratios, seed=1)
    sizes = Counter(a.values())
    assert 140 <= sizes["train"] <= 180 and sizes["val"] >= 10 and sizes["test"] >= 10
    dog_splits = Counter(a[i] for i, cls, _ in items if "dog" in cls)
    assert dog_splits["val"] >= 1 and dog_splits["test"] >= 1, dog_splits
    for i, _, g in items:  # groups never straddle splits
        assert all(a[j] == a[i] for j, _, h in items if h == g)


def _fixture():
    cats = [ExCategory(1, "person", "human"), ExCategory(11, "stop_sign", "traffic_control")]
    imgs = [ExImage("a", "a.jpg", 200, 100, "train", [
        ExAnnotation("1", "person", (10, 20, 30, 40), 0.9, "model", "alice", {"crowd": True}),
        ExAnnotation("2", "stop_sign", (100, 10, 20, 20), None, "human", "alice", {"difficult": True}),
    ])]
    return cats, imgs


def _write(fmt):
    cats, imgs = _fixture()
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        WRITERS[fmt](zf, imgs, cats, {})
    return zipfile.ZipFile(buf)


def test_coco_writer():
    coco = json.loads(_write("coco").read("annotations/instances_train.json"))
    assert {c["id"] for c in coco["categories"]} == {1, 11}
    a = coco["annotations"][0]
    assert a["bbox"] == [10, 20, 30, 40] and a["area"] == 1200 and a["iscrowd"] == 1
    assert coco["annotations"][1]["category_id"] == 11


def test_yolo_writer_normalizes():
    zf = _write("yolo")
    lines = zf.read("labels/train/a.txt").decode().splitlines()
    assert lines[0] == "0 0.125000 0.400000 0.150000 0.400000"
    assert lines[1].startswith("1 ")
    assert "1: stop_sign" in zf.read("data.yaml").decode()


def test_voc_writer():
    xml = _write("voc").read("Annotations/a.xml").decode()
    assert "<xmin>11</xmin>" in xml and "<xmax>40</xmax>" in xml and "<difficult>1</difficult>" in xml
