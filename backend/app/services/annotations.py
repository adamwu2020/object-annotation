"""Annotation persistence, sanity checks and submit logic (README §7.4, §11)."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone

from sqlalchemy import select
from sqlalchemy.orm import Session

from ml.fusion import iou

from ..models import (
    Annotation,
    AnnotationEvent,
    AnnSource,
    AnnStatus,
    Category,
    Image,
    ImageStatus,
    Project,
    new_id,
    utcnow,
)
from .taxonomy import DEFAULT_PROJECT_SETTINGS, band_of, bands_for

ATTR_KEYS = {"occluded", "truncated", "crowd", "difficult"}


class ConflictError(Exception):
    """Optimistic-concurrency version mismatch."""


class ValidationError(Exception):
    def __init__(self, issues: list[dict]):
        super().__init__("validation failed")
        self.issues = issues


def aware(dt: datetime | None) -> datetime | None:
    """SQLite drops tzinfo; treat stored datetimes as UTC."""
    if dt is not None and dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt


def serialize(ann: Annotation, project: Project, cats: dict[int, Category]) -> dict:
    cat = cats.get(ann.category_id)
    high, medium = bands_for(project, cat)
    return {
        "id": ann.id,
        "category_id": ann.category_id,
        "category": cat.name if cat else None,
        "bbox": [ann.x, ann.y, ann.w, ann.h],
        "confidence": ann.confidence,
        "band": band_of(ann.confidence, high, medium) if ann.source != AnnSource.HUMAN.value else "human",
        "source": ann.source,
        "status": ann.status,
        "attributes": ann.attributes or {},
        "model_version": ann.model_version,
        "edited": ann.source == AnnSource.MODEL_EDITED.value,
        # Consensus labeling: how many annotators drew this box and which classes they chose.
        "consensus": (ann.original or {}).get("consensus"),
        # Other classes the model considered for this same box (e.g. truck for a car).
        "alternatives": [
            {"category_id": a["category_id"], "category": cats[a["category_id"]].name, "confidence": a["confidence"]}
            for a in (ann.original or {}).get("alternatives", []) if a["category_id"] in cats
        ],
    }


def category_map(db: Session, project_id: str) -> dict[int, Category]:
    return {c.id: c for c in db.scalars(select(Category).where(Category.project_id == project_id))}


def _clamp_bbox(bbox: list[float], w: int, h: int) -> tuple[float, float, float, float]:
    x, y, bw, bh = (float(v) for v in bbox)
    if bw < 0:
        x, bw = x + bw, -bw
    if bh < 0:
        y, bh = y + bh, -bh
    x1, y1 = max(0.0, min(x, w)), max(0.0, min(y, h))
    x2, y2 = max(0.0, min(x + bw, w)), max(0.0, min(y + bh, h))
    return round(x1, 2), round(y1, 2), round(x2 - x1, 2), round(y2 - y1, 2)


def _snapshot(a: Annotation) -> dict:
    return {
        "category_id": a.category_id,
        "bbox": [a.x, a.y, a.w, a.h],
        "status": a.status,
        "attributes": a.attributes or {},
    }


def _differs_from_model(a: Annotation) -> bool:
    if not a.original:
        return False
    ob = a.original["bbox"]
    moved = max(abs(p - q) for p, q in zip(ob, [a.x, a.y, a.w, a.h])) > 1.0
    return moved or a.original["category_id"] != a.category_id


@dataclass
class SaveResult:
    version: int
    changed: int = 0
    issues: list[dict] = field(default_factory=list)


def save_annotations(
    db: Session, image: Image, project: Project, user_id: str, items: list[dict], expected_version: int,
    target=None,
) -> SaveResult:
    """Replace an annotation set with ``items`` (the client's full view).

    ``target`` is what holds the set: the image itself (its final annotations, the default) or a
    ``LabelTask`` (one annotator's private copy during consensus labeling). Both have
    ``.annotations`` and ``.version``.

    - Model boxes missing from ``items`` are kept with status ``rejected`` (for precision metrics).
    - Human boxes missing from ``items`` are deleted.
    - Model boxes whose geometry/class changed become ``model_edited``.
    Every change is written to the audit log.
    """
    target = target if target is not None else image
    if target.version != expected_version:
        raise ConflictError(f"annotations are at version {target.version}, client sent {expected_version}")
    cats = category_map(db, project.id)
    existing = {a.id: a for a in target.annotations}
    seen: set[str] = set()
    changed = 0
    events: list[AnnotationEvent] = []

    for item in items:
        cat_id = int(item["category_id"])
        if cat_id not in cats:
            raise ValidationError([{"level": "error", "code": "unknown_category", "annotation_id": item.get("id")}])
        x, y, w, h = _clamp_bbox(item["bbox"], image.width, image.height)
        status = item.get("status", AnnStatus.ACCEPTED.value)
        if status not in {s.value for s in AnnStatus}:
            status = AnnStatus.ACCEPTED.value
        attrs = {k: v for k, v in (item.get("attributes") or {}).items() if k in ATTR_KEYS}
        ann_id = item.get("id")
        a = existing.get(ann_id) if ann_id else None
        if a is None:
            reuse = (ann_id and len(ann_id) <= 32 and ann_id not in seen
                     and db.get(Annotation, ann_id) is None)  # never collide with another set's box
            a = Annotation(
                id=ann_id if reuse else new_id(), image_id=image.id,
                category_id=cat_id, x=x, y=y, w=w, h=h, confidence=None,
                source=AnnSource.HUMAN.value, status=status, attributes=attrs,
                created_by=user_id, updated_by=user_id,
            )
            target.annotations.append(a)
            events.append(AnnotationEvent(image_id=image.id, annotation_id=a.id, user_id=user_id,
                                          action="create", after=_snapshot(a)))
            changed += 1
        else:
            before = _snapshot(a)
            a.category_id, a.x, a.y, a.w, a.h, a.status, a.attributes = cat_id, x, y, w, h, status, attrs
            after = _snapshot(a)
            if before != after:
                a.updated_by = user_id
                if a.source == AnnSource.MODEL.value and _differs_from_model(a):
                    a.source = AnnSource.MODEL_EDITED.value
                elif a.source == AnnSource.MODEL_EDITED.value and not _differs_from_model(a):
                    a.source = AnnSource.MODEL.value
                events.append(AnnotationEvent(image_id=image.id, annotation_id=a.id, user_id=user_id,
                                              action=_action(before, after), before=before, after=after))
                changed += 1
        seen.add(a.id)

    for ann_id, a in existing.items():
        if ann_id in seen:
            continue
        before = _snapshot(a)
        if a.source == AnnSource.HUMAN.value:
            target.annotations.remove(a)
        elif a.status != AnnStatus.REJECTED.value:
            a.status = AnnStatus.REJECTED.value
            a.updated_by = user_id
        else:
            continue
        events.append(AnnotationEvent(image_id=image.id, annotation_id=ann_id, user_id=user_id,
                                      action="delete", before=before))
        changed += 1

    if changed:
        target.version += 1
        db.add_all(events)
    return SaveResult(version=target.version, changed=changed,
                      issues=sanity_check(image, project, cats, target.annotations))


def _action(before: dict, after: dict) -> str:
    if before["category_id"] != after["category_id"]:
        return "relabel"
    if before["bbox"] != after["bbox"]:
        b, a = before["bbox"], after["bbox"]
        return "move" if (b[2], b[3]) == (a[2], a[3]) else "resize"
    if before["status"] != after["status"]:
        return "accept" if after["status"] == AnnStatus.ACCEPTED.value else "status"
    return "attributes"


def sanity_check(image: Image, project: Project, cats: dict[int, Category] | None = None,
                 annotations: list[Annotation] | None = None) -> list[dict]:
    """Automatic checks run on save/submit. ``error`` blocks submit, ``warning`` is advisory."""
    settings = {**DEFAULT_PROJECT_SETTINGS, **(project.settings or {})}
    min_size = float(settings["min_box_size"])
    dup_iou = float(settings["duplicate_iou"])
    issues: list[dict] = []
    anns = image.annotations if annotations is None else annotations
    live = [a for a in anns if a.status != AnnStatus.REJECTED.value]
    for a in live:
        if a.w <= 0 or a.h <= 0:
            issues.append({"level": "error", "code": "zero_area", "annotation_id": a.id,
                           "message": "Box has zero area (or lies outside the image)."})
        elif (a.w < min_size or a.h < min_size) and not (a.attributes or {}).get("difficult"):
            issues.append({"level": "warning", "code": "too_small", "annotation_id": a.id,
                           "message": f"Box smaller than {min_size:g}px; delete it or mark it 'difficult'."})
    for i, a in enumerate(live):
        for b in live[i + 1:]:
            if a.category_id == b.category_id and iou(
                (a.x, a.y, a.x + a.w, a.y + a.h), (b.x, b.y, b.x + b.w, b.y + b.h)
            ) > dup_iou:
                name = cats[b.category_id].name if cats and b.category_id in cats else "object"
                issues.append({"level": "error", "code": "duplicate", "annotation_id": b.id, "other_id": a.id,
                               "message": f"Two {name} boxes on the same object — remove one."})
    return issues


def finalize_set(db: Session, image: Image, project: Project, annotations: list[Annotation],
                 accept_all: bool) -> list[dict]:
    """Resolve proposed boxes before a set is submitted. Low-band suggestions nobody promoted are
    rejected; other proposed boxes are accepted with ``accept_all`` or reported. Raises
    ValidationError on blocking issues; returns warnings."""
    cats = category_map(db, project.id)
    pending = []
    for a in annotations:
        if a.status != AnnStatus.PROPOSED.value:
            continue
        high, medium = bands_for(project, cats.get(a.category_id))
        band = band_of(a.confidence, high, medium) if a.source != AnnSource.HUMAN.value else "human"
        if band == "low" and not (a.original or {}).get("consensus"):
            a.status = AnnStatus.REJECTED.value  # un-promoted suggestion
        elif accept_all:
            a.status = AnnStatus.ACCEPTED.value
        else:
            pending.append({"level": "error", "code": "needs_review", "annotation_id": a.id,
                            "message": "Box still needs to be confirmed or deleted."})
    issues = pending + sanity_check(image, project, cats, annotations)
    if any(i["level"] == "error" for i in issues):
        raise ValidationError(issues)
    return issues


def submit(db: Session, image: Image, project: Project, user_id: str, accept_all: bool) -> list[dict]:
    """Finish review of an image. Returns warnings; raises ValidationError on blocking issues."""
    issues = finalize_set(db, image, project, image.annotations, accept_all)

    now = utcnow()
    was_qa_rejected = image.status == ImageStatus.QA_REJECTED.value or bool(image.qa_comment)
    image.status = ImageStatus.REVIEWED.value
    image.reviewed_by = user_id
    image.reviewed_at = now
    started = aware(image.lease_started_at)
    image.review_seconds = round((now - started).total_seconds(), 2) if started else None
    image.assignee_id = None
    image.lease_expires_at = None
    image.lease_started_at = None
    if was_qa_rejected:
        image.qa_pending = True  # re-check the fix
    image.version += 1
    db.add(AnnotationEvent(image_id=image.id, user_id=user_id, action="submit",
                           after={"accept_all": accept_all, "review_seconds": image.review_seconds}))
    return issues
