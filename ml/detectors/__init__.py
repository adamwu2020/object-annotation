"""Detector registry: build a detector (or ensemble) by name."""
from __future__ import annotations

from collections.abc import Callable
from functools import lru_cache

from PIL import Image

from ..fusion import nms, weighted_box_fusion
from .base import Detection, Detector
from .mock import MockDetector

__all__ = ["Detection", "Detector", "build_detector", "EnsembleDetector", "AVAILABLE"]

AVAILABLE = ("yolo", "yolo_world", "ensemble", "mock")


class EnsembleDetector:
    """Runs several detectors and merges their output with Weighted Box Fusion.

    Members emit different native class names (COCO names vs. prompts), so each member's
    output is first normalised through ``normalize`` (native name -> canonical category,
    or None to drop) before boxes are fused.
    """

    name = "ensemble"

    def __init__(self, members: list[Detector], weights: list[float] | None = None, iou_thr: float = 0.55):
        self.members = members
        self.weights = weights
        self.iou_thr = iou_thr
        self.version = "ensemble[" + ",".join(m.version for m in members) + "]"

    def predict(self, images: list[Image.Image], classes: list[str],
                normalize: Callable[[str], str | None] | None = None) -> list[list[Detection]]:
        normalize = normalize or (lambda name: name)
        outputs = [m.predict(images, classes) for m in self.members]
        coverage = [
            {c for c in (normalize(n) for n in m.class_names(classes)) if c is not None}
            for m in self.members
        ]
        fused = []
        for i in range(len(images)):
            per_model = []
            for out in outputs:
                dets = []
                for d in out[i]:
                    cat = normalize(d.category)
                    if cat is not None:
                        dets.append(Detection(d.bbox_xyxy, cat, d.confidence))
                per_model.append(dets)
            fused.append(_fuse_with_coverage(per_model, coverage, self.weights, self.iou_thr))
        return fused


def _fuse_with_coverage(per_model, coverage, weights, iou_thr):
    """Fuse each class only across the models able to detect it, so a class that only
    YOLO-World knows (e.g. "tree") is not penalised for YOLO's silence."""
    all_classes = {d.category for dets in per_model for d in dets}
    result: list[Detection] = []
    for cls in all_classes:
        idx = [i for i, cov in enumerate(coverage) if cls in cov]
        sub = [[d for d in per_model[i] if d.category == cls] for i in idx]
        w = [weights[i] for i in idx] if weights else None
        result.extend(weighted_box_fusion(sub, iou_thr=iou_thr, weights=w))
    return nms(result, 0.7)


@lru_cache(maxsize=8)
def build_detector(name: str, yolo_weights: str = "yolo11n.pt", world_weights: str = "yolov8s-worldv2.pt",
                   imgsz: int = 1280, conf: float = 0.15, device: str = "") -> Detector:
    if name == "mock":
        return MockDetector()
    from .ultralytics_det import YoloDetector, YoloWorldDetector

    if name == "yolo":
        return YoloDetector(yolo_weights, imgsz=imgsz, conf=conf, device=device)
    if name == "yolo_world":
        return YoloWorldDetector(world_weights, imgsz=imgsz, conf=conf, device=device)
    if name == "ensemble":
        return EnsembleDetector(
            [
                YoloDetector(yolo_weights, imgsz=imgsz, conf=conf, device=device),
                YoloWorldDetector(world_weights, imgsz=imgsz, conf=conf, device=device),
            ],
            weights=[1.0, 0.8],
        )
    raise ValueError(f"unknown detector {name!r}; choose one of {AVAILABLE}")
