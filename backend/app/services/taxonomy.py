"""Taxonomy loading and detector-class → category mapping."""
from __future__ import annotations

from pathlib import Path

import yaml

from ..config import ROOT_DIR
from ..models import Category, Project

TAXONOMY_DIR = ROOT_DIR / "configs" / "taxonomy"

DEFAULT_ATTRIBUTES = {
    "occluded": ["none", "partial", "heavy"],
    "truncated": "bool",
    "crowd": "bool",
    "difficult": "bool",
}

DEFAULT_PROJECT_SETTINGS = {
    "detector": None,  # filled from config default
    "low_threshold": 0.15,
    "bands": {"high": 0.70, "medium": 0.40},
    "auto_accept": {"enabled": False, "qa_sample_rate": 0.10},
    "min_box_size": 10,
    "duplicate_iou": 0.9,
    "cross_class_iou": 0.85,  # same object detected as two classes -> keep the more confident
    "rider_heuristic": True,
    # "pool": annotators get their assigned images first, then unassigned ones.
    # "assigned_only": annotators only get images assigned to them (managers still see the pool).
    "queue_mode": "pool",
    "attributes": DEFAULT_ATTRIBUTES,
}


def load_taxonomy(name: str = "street_default") -> dict:
    path = TAXONOMY_DIR / f"{name}.yaml"
    if not path.exists():
        raise FileNotFoundError(f"taxonomy {name!r} not found in {TAXONOMY_DIR}")
    return yaml.safe_load(Path(path).read_text())


def available_taxonomies() -> list[str]:
    return sorted(p.stem for p in TAXONOMY_DIR.glob("*.yaml"))


def categories_from_spec(spec: list[dict]) -> list[Category]:
    cats = []
    for i, c in enumerate(spec, start=1):
        cats.append(
            Category(
                name=c["name"],
                supercategory=c.get("supercategory", ""),
                color=c.get("color", "#999999"),
                hotkey=c.get("hotkey"),
                aliases=list(c.get("aliases", [])),
                prompt=c.get("prompt") or c["name"].replace("_", " "),
                thresholds=dict(c.get("thresholds", {})),
                export_id=int(c.get("id", i)),
            )
        )
    return cats


def bands_for(project: Project, category: Category | None) -> tuple[float, float]:
    """(high, medium) confidence thresholds for a category (per-class overrides win)."""
    bands = {**DEFAULT_PROJECT_SETTINGS["bands"], **(project.settings or {}).get("bands", {})}
    if category is not None and category.thresholds:
        bands = {**bands, **category.thresholds}
    return float(bands["high"]), float(bands["medium"])


def band_of(confidence: float | None, high: float, medium: float) -> str:
    if confidence is None:
        return "human"
    if confidence >= high:
        return "high"
    if confidence >= medium:
        return "medium"
    return "low"


class ClassMapper:
    """Maps detector-native class names (COCO names, text prompts) onto project categories."""

    def __init__(self, categories: list[Category]):
        self.by_key: dict[str, Category] = {}
        for c in categories:
            keys = {c.name, c.name.replace("_", " "), c.prompt, *c.aliases}
            for k in keys:
                if k:
                    self.by_key.setdefault(k.lower().strip(), c)

    def __call__(self, native: str) -> Category | None:
        return self.by_key.get(native.lower().strip())

    def name(self, native: str) -> str | None:
        c = self(native)
        return c.name if c else None
