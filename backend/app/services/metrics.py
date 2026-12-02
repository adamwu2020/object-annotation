"""Project metrics dashboard (README §11): throughput, review time, edit rate, model precision/recall, QA."""
from __future__ import annotations

import statistics
from collections import Counter, defaultdict
from datetime import timedelta

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from ..models import (
    APPROVED_STATUSES,
    Annotation,
    AnnotationEvent,
    AnnSource,
    AnnStatus,
    Category,
    Image,
    ImageStatus,
    LabelTask,
    Project,
    User,
    utcnow,
)
from .taxonomy import band_of, bands_for


def project_metrics(db: Session, project: Project) -> dict:
    pid = project.id
    status_counts = dict(db.execute(
        select(Image.status, func.count()).where(Image.project_id == pid).group_by(Image.status)
    ).all())
    now = utcnow()
    reviewed_1h = db.scalar(select(func.count()).where(Image.project_id == pid, Image.reviewed_at >= now - timedelta(hours=1)))
    reviewed_24h = db.scalar(select(func.count()).where(Image.project_id == pid, Image.reviewed_at >= now - timedelta(hours=24)))
    secs = [s for s in db.scalars(select(Image.review_seconds).where(
        Image.project_id == pid, Image.review_seconds.is_not(None))) if s is not None]

    cats = {c.id: c for c in db.scalars(select(Category).where(Category.project_id == pid))}
    approved = [s.value for s in APPROVED_STATUSES]
    rows = db.execute(
        select(Annotation.category_id, Annotation.source, Annotation.status, Annotation.confidence, Annotation.original)
        .join(Image, Image.id == Annotation.image_id)
        .where(Image.project_id == pid, Image.status.in_(approved), Annotation.task_id.is_(None))
    ).all()

    visible = accepted_unchanged = edited = rejected = human_added = model_kept = relabeled = 0
    per_class: dict[str, Counter] = defaultdict(Counter)
    for cat_id, source, status, conf, original in rows:
        name = cats[cat_id].name if cat_id in cats else "?"
        if source == AnnSource.HUMAN.value:
            if status == AnnStatus.ACCEPTED.value:
                human_added += 1
                per_class[name]["human_added"] += 1
            continue
        high, medium = bands_for(project, cats.get(cat_id))
        if band_of(conf, high, medium) == "low" and source == AnnSource.MODEL.value:
            # Hidden suggestions: promoted ones count as model recall, ignored ones don't count against precision.
            if status == AnnStatus.ACCEPTED.value:
                model_kept += 1
            continue
        visible += 1
        per_class[name]["model_boxes"] += 1
        if status == AnnStatus.REJECTED.value:
            rejected += 1
            per_class[name]["rejected"] += 1
        elif source == AnnSource.MODEL_EDITED.value:
            edited += 1
            model_kept += 1
            per_class[name]["edited"] += 1
            if original and original.get("category_id") != cat_id:
                relabeled += 1
        else:
            accepted_unchanged += 1
            model_kept += 1

    def ratio(a: float, b: float) -> float | None:
        return round(a / b, 4) if b else None

    qa_events = Counter(db.scalars(
        select(AnnotationEvent.action).join(Image, Image.id == AnnotationEvent.image_id)
        .where(Image.project_id == pid, AnnotationEvent.action.in_(["qa_approve", "qa_reject"]))
    ))
    qa_total = qa_events["qa_approve"] + qa_events["qa_reject"]

    users = {u.id: u.username for u in db.scalars(select(User))}
    per_annotator = []
    for uid, n, avg_s in db.execute(
        select(Image.reviewed_by, func.count(), func.avg(Image.review_seconds))
        .where(Image.project_id == pid, Image.reviewed_by.is_not(None)).group_by(Image.reviewed_by)
    ):
        rejects = db.scalar(
            select(func.count()).select_from(AnnotationEvent).join(Image, Image.id == AnnotationEvent.image_id)
            .where(Image.project_id == pid, Image.reviewed_by == uid, AnnotationEvent.action == "qa_reject")
        )
        per_annotator.append({"user": users.get(uid, uid), "images": n,
                              "avg_review_seconds": round(avg_s, 2) if avg_s else None, "qa_rejections": rejects})

    cons_rows = db.execute(
        select(LabelTask.user_id, func.avg(LabelTask.agreement), func.count())
        .join(Image, Image.id == LabelTask.image_id)
        .where(Image.project_id == pid, LabelTask.agreement.is_not(None)).group_by(LabelTask.user_id)
    ).all()
    agreements = [a for a in db.scalars(select(Image.agreement).where(
        Image.project_id == pid, Image.agreement.is_not(None))) if a is not None]

    return {
        "consensus": {
            "images_merged": len(agreements),
            "mean_agreement": round(statistics.fmean(agreements), 4) if agreements else None,
            "in_progress": status_counts.get(ImageStatus.CONSENSUS.value, 0),
            "needs_decision": status_counts.get(ImageStatus.ADJUDICATION.value, 0),
            "per_annotator": sorted(
                [{"user": users.get(uid, uid), "images": n, "agreement": round(a, 4)} for uid, a, n in cons_rows],
                key=lambda r: -r["images"]),
        },
        "status_counts": status_counts,
        "total_images": sum(status_counts.values()),
        "throughput": {"reviewed_last_hour": reviewed_1h, "reviewed_last_24h": reviewed_24h},
        "review_seconds": {
            "mean": round(statistics.fmean(secs), 2) if secs else None,
            "median": round(statistics.median(secs), 2) if secs else None,
        },
        "model": {
            "visible_boxes": visible,
            "accepted_unchanged": accepted_unchanged,
            "edited": edited,
            "relabeled": relabeled,
            "rejected": rejected,
            "human_added": human_added,
            # North-star metric: share of visible model boxes humans had to change or delete.
            "edit_rate": ratio(edited + rejected, visible),
            "precision": ratio(visible - rejected - relabeled, visible),
            "recall": ratio(model_kept, model_kept + human_added),
        },
        "per_class": {
            name: {**c, "edit_rate": ratio(c["edited"] + c["rejected"], c["model_boxes"])}
            for name, c in sorted(per_class.items())
        },
        "qa": {"approved": qa_events["qa_approve"], "rejected": qa_events["qa_reject"],
               "rejection_rate": ratio(qa_events["qa_reject"], qa_total)},
        "per_annotator": sorted(per_annotator, key=lambda r: -r["images"]),
    }
