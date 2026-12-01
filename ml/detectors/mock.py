"""Deterministic fake detector for tests, demos and machines without PyTorch."""
from __future__ import annotations

import hashlib
import random

from PIL import Image

from .base import Detection

_CLASSES = ["person", "car", "bicycle", "dog", "stop sign", "tree", "traffic light"]


class MockDetector:
    name = "mock"
    version = "mock:1"

    def __init__(self, max_boxes: int = 6):
        self.max_boxes = max_boxes

    def class_names(self, classes: list[str]) -> list[str]:
        return list(_CLASSES)

    def predict(self, images: list[Image.Image], classes: list[str]) -> list[list[Detection]]:
        out = []
        for img in images:
            seed = int(hashlib.md5(img.resize((16, 16)).tobytes()).hexdigest()[:8], 16)
            rng = random.Random(seed)
            w, h = img.size
            dets = []
            for _ in range(rng.randint(1, self.max_boxes)):
                bw, bh = rng.uniform(0.05, 0.3) * w, rng.uniform(0.05, 0.4) * h
                x, y = rng.uniform(0, w - bw), rng.uniform(0, h - bh)
                dets.append(Detection((x, y, x + bw, y + bh), rng.choice(_CLASSES), round(rng.uniform(0.2, 0.99), 3)))
            out.append(dets)
        return out
