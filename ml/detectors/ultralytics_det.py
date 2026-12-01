"""Detectors backed by the Ultralytics package: YOLO / RT-DETR (closed-set) and YOLO-World (open-vocab)."""
from __future__ import annotations

import threading
from pathlib import Path
from functools import lru_cache

from PIL import Image

from .base import Detection


def auto_device(requested: str = "") -> str:
    if requested:
        return requested
    try:
        import torch

        if torch.cuda.is_available():
            return "0"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available() and _mps_supports_nms():
            return "mps"
    except Exception:  # pragma: no cover - torch missing / broken
        pass
    return "cpu"


_MODEL_LOCKS: dict[tuple[str, str], threading.Lock] = {}
_LOCKS_GUARD = threading.Lock()


def _model_lock(kind: str, weights: str) -> threading.Lock:
    """One lock per loaded model: instances sharing a cached model must not run it concurrently."""
    with _LOCKS_GUARD:
        return _MODEL_LOCKS.setdefault((kind, weights), threading.Lock())


def _mps_supports_nms() -> bool:
    """Older torch/torchvision builds lack NMS on MPS, which YOLO post-processing needs."""
    try:
        import torch
        import torchvision

        boxes = torch.tensor([[0.0, 0.0, 1.0, 1.0]], device="mps")
        torchvision.ops.nms(boxes, torch.tensor([1.0], device="mps"), 0.5)
        return True
    except Exception:
        return False


@lru_cache(maxsize=4)
def _load(kind: str, weights: str):
    try:
        import ultralytics
    except ImportError as e:  # pragma: no cover - depends on env
        raise RuntimeError(
            "The 'ultralytics' package is required for YOLO detectors: pip install '.[ml]'"
        ) from e
    if kind == "world":
        return ultralytics.YOLOWorld(weights)
    if "rtdetr" in weights.lower():
        return ultralytics.RTDETR(weights)
    return ultralytics.YOLO(weights)


class _UltralyticsBase:
    kind = "closed"

    def __init__(self, weights: str, imgsz: int = 1280, conf: float = 0.15, device: str = ""):
        self.weights = weights
        self.imgsz = imgsz
        self.conf = conf
        self.device = auto_device(device)
        self._lock = _model_lock(self.kind, weights)
        self.version = f"{self.name}:{Path(weights).name}"

    @property
    def model(self):
        return _load(self.kind, self.weights)

    def _run(self, images: list[Image.Image]) -> list[list[Detection]]:
        results = self.model.predict(
            images, imgsz=self.imgsz, conf=self.conf, device=self.device, verbose=False
        )
        out: list[list[Detection]] = []
        for r in results:
            names = r.names
            dets: list[Detection] = []
            if r.boxes is not None and len(r.boxes):
                xyxy = r.boxes.xyxy.cpu().numpy()
                confs = r.boxes.conf.cpu().numpy()
                clss = r.boxes.cls.cpu().numpy().astype(int)
                for box, c, k in zip(xyxy, confs, clss):
                    dets.append(Detection(tuple(float(v) for v in box), str(names[int(k)]), float(c)))
            out.append(dets)
        return out


class YoloDetector(_UltralyticsBase):
    """COCO-pretrained (or fine-tuned) YOLO / RT-DETR. Class names are mapped via category aliases."""

    name = "yolo"
    kind = "closed"

    def class_names(self, classes: list[str]) -> list[str]:
        return [str(n) for n in self.model.names.values()]

    def predict(self, images: list[Image.Image], classes: list[str]) -> list[list[Detection]]:
        with self._lock:
            return self._run(images)


class YoloWorldDetector(_UltralyticsBase):
    """Open-vocabulary detector prompted with the project's category prompts (finds tree, pole, ...)."""

    name = "yolo_world"
    kind = "world"

    def class_names(self, classes: list[str]) -> list[str]:
        return list(classes)

    def predict(self, images: list[Image.Image], classes: list[str]) -> list[list[Detection]]:
        with self._lock:
            model = self.model
            # The prompt set lives on the shared model object, not on this instance.
            if getattr(model, "_annotator_classes", None) != tuple(classes):
                model.set_classes(list(classes))
                model._annotator_classes = tuple(classes)
            return self._run(images)
