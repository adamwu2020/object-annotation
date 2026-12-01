"""Auto-annotation pipeline (README §6.2–6.4)."""
from __future__ import annotations

import logging
import random

from PIL import Image as PILImage
from sqlalchemy import select

from ml.detectors import Detection, EnsembleDetector, build_detector
from ml.fusion import cross_class_suppress, ioa, nms

from ..config import get_settings
from ..db import session_scope
from ..models import (
    Annotation,
    AnnotationEvent,
    AnnSource,
    AnnStatus,
    Category,
    Image,
    ImageStatus,
    Project,
    utcnow,
)
from ..storage import get_storage
from . import jobs
from .taxonomy import DEFAULT_PROJECT_SETTINGS, ClassMapper, band_of, bands_for

log = logging.getLogger(__name__)

# Images in these states can be (re-)pre-labeled without discarding human work.
PRELABELABLE = (ImageStatus.PREPROCESSED.value, ImageStatus.PRELABELED.value)


def _weights_path(name: str) -> str:
    """Bare weight names (e.g. "yolo11n.pt") live in <data_dir>/models; Ultralytics downloads them there."""
    if "/" in name or "\\" in name:
        return name
    models = get_settings().data_dir / "models"
    models.mkdir(parents=True, exist_ok=True)
    return str(models / name)


def detector_for(project: Project):
    s = get_settings()
    name = (project.settings or {}).get("detector") or s.default_detector
    low = float((project.settings or {}).get("low_threshold", DEFAULT_PROJECT_SETTINGS["low_threshold"]))
    return build_detector(
        name,
        yolo_weights=_weights_path(s.yolo_weights),
        world_weights=_weights_path(s.yolo_world_weights),
        imgsz=s.inference_imgsz,
        conf=low,
        device=s.device,
    )


def uncertainty_score(confidences: list[float]) -> float:
    """Image-level uncertainty used to prioritise the review queue.

    Mean per-box uncertainty (1 - |2c - 1|, peaking at c = 0.5) plus 0.1 per box in the
    ambiguous 0.3-0.6 band. Images with no detections get 0.5: the model may have missed things.
    """
    if not confidences:
        return 0.5
    mean_u = sum(1 - abs(2 * c - 1) for c in confidences) / len(confidences)
    ambiguous = sum(1 for c in confidences if 0.3 <= c <= 0.6)
    return round(mean_u + 0.1 * ambiguous, 4)


def apply_rider_heuristic(dets: list[Detection]) -> list[Detection]:
    """COCO has no 'rider': relabel a person whose box sits on a bicycle/motorcycle."""
    vehicles = [d for d in dets if d.category in ("bicycle", "motorcycle")]
    if not vehicles:
        return dets
    out = []
    for d in dets:
        if d.category == "person":
            px1, py1, px2, py2 = d.bbox_xyxy
            cx = (px1 + px2) / 2
            for v in vehicles:
                vx1, vy1, vx2, vy2 = v.bbox_xyxy
                overlaps = ioa(v.bbox_xyxy, d.bbox_xyxy) > 0.15 or ioa(d.bbox_xyxy, v.bbox_xyxy) > 0.25
                if overlaps and vx1 <= cx <= vx2 and vy1 < py2 <= vy2 + 0.15 * (vy2 - vy1) and py1 < vy1:
                    d = Detection(d.bbox_xyxy, "rider", d.confidence)
                    break
        out.append(d)
    return out


def _clip(box, w: int, h: int):
    x1, y1, x2, y2 = box
    x1, x2 = max(0.0, min(x1, w)), max(0.0, min(x2, w))
    y1, y2 = max(0.0, min(y1, h)), max(0.0, min(y2, h))
    return x1, y1, x2, y2


@jobs.handler("prelabel")
def run_prelabel(job_id: str, params: dict) -> dict:
    project_id = params["project_id"]
    with session_scope() as db:
        project = db.get(Project, project_id)
        if project is None:
            raise ValueError("project not found")
        q = select(Image.id).where(Image.project_id == project_id, Image.status.in_(PRELABELABLE))
        if params.get("image_ids"):
            q = q.where(Image.id.in_(params["image_ids"]))
        if params.get("only_new", True):
            q = q.where(Image.status == ImageStatus.PREPROCESSED.value)
        image_ids = list(db.scalars(q.order_by(Image.created_at)))
        # Claim the images so they don't get leased mid-inference.
        if image_ids:
            db.query(Image).filter(Image.id.in_(image_ids)).update(
                {Image.status: ImageStatus.PRELABELING.value}, synchronize_session=False
            )
        detector = detector_for(project)

    batch = get_settings().inference_batch
    totals = {"images": 0, "boxes": 0, "auto_accepted": 0}
    try:
        for start in range(0, len(image_ids), batch):
            chunk = image_ids[start : start + batch]
            _prelabel_batch(project_id, chunk, detector, totals)
            jobs.set_progress(job_id, (start + len(chunk)) / len(image_ids))
    finally:
        # Anything not processed (failure mid-way) goes back to PREPROCESSED.
        with session_scope() as db:
            db.query(Image).filter(
                Image.id.in_(image_ids), Image.status == ImageStatus.PRELABELING.value
            ).update({Image.status: ImageStatus.PREPROCESSED.value}, synchronize_session=False)
    totals["model_version"] = detector.version
    return totals


def _prelabel_batch(project_id: str, image_ids: list[str], detector, totals: dict) -> None:
    storage = get_storage()
    with session_scope() as db:
        project = db.get(Project, project_id)
        settings = {**DEFAULT_PROJECT_SETTINGS, **(project.settings or {})}
        categories = list(db.scalars(select(Category).where(Category.project_id == project_id)))
        mapper = ClassMapper(categories)
        by_name = {c.name: c for c in categories}
        prompts = [c.prompt or c.name.replace("_", " ") for c in categories]
        images = [db.get(Image, i) for i in image_ids]
        pil_images = []
        for im in images:
            with PILImage.open(storage.path(im.storage_key)) as pim:
                pil_images.append(pim.convert("RGB"))

        if isinstance(detector, EnsembleDetector):
            raw = detector.predict(pil_images, prompts, normalize=mapper.name)
        else:
            raw = [
                [Detection(d.bbox_xyxy, n, d.confidence) for d in dets if (n := mapper.name(d.category))]
                for dets in detector.predict(pil_images, prompts)
            ]

        auto_cfg = settings.get("auto_accept") or {}
        low = float(settings["low_threshold"])
        for im, dets in zip(images, raw):
            if settings.get("rider_heuristic") and "rider" in by_name:
                dets = apply_rider_heuristic(dets)
            dets = nms([d for d in dets if d.confidence >= low and d.category in by_name], 0.5)
            groups = cross_class_suppress(dets, float(settings.get("cross_class_iou", 0.85)))
            # Replace any previous (unreviewed) model proposals.
            im.annotations.clear()  # delete-orphan cascade removes them
            bands = []
            for d, alts in groups:
                cat = by_name[d.category]
                x1, y1, x2, y2 = _clip(d.bbox_xyxy, im.width, im.height)
                if x2 - x1 < 1 or y2 - y1 < 1:
                    continue
                high, medium = bands_for(project, cat)
                band = band_of(d.confidence, high, medium)
                bands.append(band)
                ann = Annotation(
                    image_id=im.id,
                    category_id=cat.id,
                    x=round(x1, 2), y=round(y1, 2), w=round(x2 - x1, 2), h=round(y2 - y1, 2),
                    confidence=round(d.confidence, 4),
                    source=AnnSource.MODEL.value,
                    model_version=detector.version,
                    # High band is pre-accepted; medium needs a confirm; low is a hidden suggestion.
                    status=AnnStatus.ACCEPTED.value if band == "high" else AnnStatus.PROPOSED.value,
                    attributes={},
                )
                ann.original = {
                    "category_id": cat.id, "bbox": [ann.x, ann.y, ann.w, ann.h],
                    "alternatives": [{"category_id": by_name[a.category].id, "confidence": round(a.confidence, 4)}
                                     for a in alts],
                }
                im.annotations.append(ann)
            # Class confusion (car vs truck) is a strong signal that the image needs a careful look.
            im.uncertainty = uncertainty_score([d.confidence for d, _ in groups]) + 0.1 * sum(1 for _, a in groups if a)
            im.model_version = detector.version
            im.version += 1
            totals["images"] += 1
            totals["boxes"] += len(bands)

            # Auto-accept: at least one box, all visible boxes High band, none Medium (README §6.4).
            if auto_cfg.get("enabled") and "high" in bands and "medium" not in bands:
                im.status = ImageStatus.AUTO_ACCEPTED.value
                im.reviewed_at = utcnow()
                im.qa_pending = random.random() < float(auto_cfg.get("qa_sample_rate", 0.1))
                for a in im.annotations:
                    if a.status == AnnStatus.PROPOSED.value:  # low-band suggestions
                        a.status = AnnStatus.REJECTED.value
                totals["auto_accepted"] += 1
            else:
                im.status = ImageStatus.PRELABELED.value
            db.add(AnnotationEvent(image_id=im.id, action="prelabel", after={"boxes": len(bands), "model": detector.version}))
