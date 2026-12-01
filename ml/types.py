"""Shared ML data types (kept dependency-free to avoid import cycles)."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Detection:
    bbox_xyxy: tuple[float, float, float, float]  # absolute pixels
    category: str  # detector-native class name (mapped to the project taxonomy later)
    confidence: float
