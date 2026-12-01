"""Box utilities: IoU, class-aware NMS and Weighted Box Fusion (README §6.2)."""
from __future__ import annotations

from collections import defaultdict

from .types import Detection

Box = tuple[float, float, float, float]


def iou(a: Box, b: Box) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def ioa(a: Box, b: Box) -> float:
    """Intersection over the area of ``a``."""
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area = (a[2] - a[0]) * (a[3] - a[1])
    return inter / area if area > 0 else 0.0


def nms(dets: list[Detection], iou_thr: float = 0.5) -> list[Detection]:
    """Per-class greedy non-maximum suppression."""
    by_cls: dict[str, list[Detection]] = defaultdict(list)
    for d in dets:
        by_cls[d.category].append(d)
    keep: list[Detection] = []
    for cls_dets in by_cls.values():
        cls_dets = sorted(cls_dets, key=lambda d: d.confidence, reverse=True)
        while cls_dets:
            best = cls_dets.pop(0)
            keep.append(best)
            cls_dets = [d for d in cls_dets if iou(best.bbox_xyxy, d.bbox_xyxy) < iou_thr]
    return sorted(keep, key=lambda d: d.confidence, reverse=True)


def cross_class_suppress(dets: list[Detection], iou_thr: float = 0.85) -> list[tuple[Detection, list[Detection]]]:
    """Collapse near-identical boxes with *different* classes (e.g. one vehicle seen as both
    "car" 0.42 and "truck" 0.41). The most confident box wins; the losers are returned as its
    alternatives so a reviewer can switch class with one click.
    """
    ordered = sorted(dets, key=lambda d: d.confidence, reverse=True)
    kept: list[tuple[Detection, list[Detection]]] = []
    for d in ordered:
        for winner, alts in kept:
            if winner.category != d.category and iou(winner.bbox_xyxy, d.bbox_xyxy) > iou_thr:
                if all(a.category != d.category for a in alts):
                    alts.append(d)
                break
        else:
            kept.append((d, []))
    return kept


def weighted_box_fusion(
    per_model: list[list[Detection]],
    iou_thr: float = 0.55,
    weights: list[float] | None = None,
) -> list[Detection]:
    """Weighted Box Fusion (Solovyev et al., 2019) across several models' outputs for one image.

    Boxes of the same class that overlap are averaged, weighted by confidence × model weight.
    The fused confidence is the mean confidence scaled by how many models agreed, so a box
    found by only one of N models is down-weighted.
    """
    n_models = len(per_model)
    if n_models == 0:
        return []
    weights = weights or [1.0] * n_models
    entries: list[tuple[Detection, float]] = [
        (d, w) for dets, w in zip(per_model, weights) for d in dets
    ]
    by_cls: dict[str, list[tuple[Detection, float]]] = defaultdict(list)
    for d, w in entries:
        by_cls[d.category].append((d, w))

    fused: list[Detection] = []
    for cls, items in by_cls.items():
        items.sort(key=lambda t: t[0].confidence * t[1], reverse=True)
        clusters: list[list[tuple[Detection, float]]] = []
        cluster_boxes: list[Box] = []
        for d, w in items:
            match = -1
            best = iou_thr
            for i, cb in enumerate(cluster_boxes):
                v = iou(cb, d.bbox_xyxy)
                if v > best:
                    best, match = v, i
            if match < 0:
                clusters.append([(d, w)])
                cluster_boxes.append(d.bbox_xyxy)
            else:
                clusters[match].append((d, w))
                cluster_boxes[match] = _fuse_box(clusters[match])
        for members, box in zip(clusters, cluster_boxes):
            total_w = sum(w for _, w in members)
            conf = sum(d.confidence * w for d, w in members) / total_w
            agreeing = min(len(members), n_models)
            conf = conf * agreeing / n_models
            fused.append(Detection(box, cls, float(conf)))
    return sorted(fused, key=lambda d: d.confidence, reverse=True)


def _fuse_box(members: list[tuple[Detection, float]]) -> Box:
    ws = [d.confidence * w for d, w in members]
    total = sum(ws) or 1.0
    coords = [sum(d.bbox_xyxy[k] * wi for (d, _), wi in zip(members, ws)) / total for k in range(4)]
    return (coords[0], coords[1], coords[2], coords[3])
