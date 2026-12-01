"""Detector interface (README §6.1)."""
from __future__ import annotations

from typing import Protocol, runtime_checkable

from PIL import Image

from ..types import Detection

__all__ = ["Detection", "Detector"]


@runtime_checkable
class Detector(Protocol):
    name: str
    version: str

    def class_names(self, classes: list[str]) -> list[str]:
        """Native class names this detector can emit (given the project's prompts)."""
        ...

    def predict(self, images: list[Image.Image], classes: list[str]) -> list[list[Detection]]:
        """Run detection on a batch.

        ``classes`` are the text prompts wanted by the project; closed-set detectors may
        ignore them (their output is mapped via category aliases), open-vocabulary detectors
        use them as prompts.
        """
        ...
