"""Consensus labeling: several annotators label the same image independently, then the results
are merged automatically. Boxes a majority agree on are accepted; disagreements go to a reviewer.

Lifecycle of a consensus image:
    PRELABELED --assign to N annotators--> CONSENSUS --all N submit--> merge
        merge, everyone agreed      -> REVIEWED       (exportable)
        merge, some boxes disputed  -> ADJUDICATION   (reviewer confirms/deletes disputed boxes) -> QA_APPROVED
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

from sqlalchemy import case, func, or_, select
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
    LabelTask,
    Project,
    new_id,
    utcnow,
)
from .annotations import aware, finalize_set

MIN_ANNOTATORS, MAX_ANNOTATORS = 2, 5
MATCH_IOU = 0.5  # boxes from different annotators overlapping this much describe the same object
OPEN = ("todo", "in_progress")


class ConsensusError(Exception):
    pass


# ---------------------------------------------------------------- assignment
def create_consensus(db: Session, project: Project, user_ids: list[str], by_user_id: str,
                     image_ids: list[str] | None = None, count: int | None = None,
                     order: str = "uncertainty") -> int:
    """Give each image to every user in ``user_ids``; each gets a private copy of the pre-labels.

    Only pre-labeled images nobody is working on are eligible. Returns the number of images.
    """
    user_ids = list(dict.fromkeys(user_ids))
    if not MIN_ANNOTATORS <= len(user_ids) <= MAX_ANNOTATORS:
        raise ConsensusError(f"choose {MIN_ANNOTATORS} to {MAX_ANNOTATORS} different annotators")
    now = utcnow()
    q = select(Image).where(
        Image.project_id == project.id,
        Image.status == ImageStatus.PRELABELED.value,
        or_(Image.assignee_id.is_(None), Image.lease_expires_at < now),
    )
    if image_ids is not None:
        q = q.where(Image.id.in_(image_ids))
    else:
        q = q.where(Image.assigned_to.is_(None))
        q = q.order_by(Image.uncertainty.desc(), Image.created_at) if order == "uncertainty" else q.order_by(Image.created_at)
        q = q.limit(max(0, count or 0))
    n = 0
    for im in db.scalars(q):
        start_consensus_on(db, im, user_ids, by_user_id)
        n += 1
    db.commit()
    return n


def add_task(image: Image, user_id: str, by_user_id: str) -> LabelTask:
    """Give one annotator a private copy of the image's current (pre-label) annotations."""
    task = LabelTask(id=new_id(), image_id=image.id, user_id=user_id, assigned_by=by_user_id)
    for a in image.annotations:
        if a.status == AnnStatus.REJECTED.value:
            continue
        task.annotations.append(Annotation(
            id=new_id(), image_id=image.id, category_id=a.category_id, x=a.x, y=a.y, w=a.w, h=a.h,
            confidence=a.confidence, source=a.source, model_version=a.model_version, status=a.status,
            attributes=dict(a.attributes or {}),
            # Remember which model proposal this copy came from, so merging can credit the model.
            original={**(a.original or {}), "from": a.id} if a.source != AnnSource.HUMAN.value else None,
        ))
    image.tasks.append(task)
    return task


def start_consensus_on(db: Session, im: Image, user_ids: list[str], by_user_id: str) -> None:
    for uid in user_ids:
        add_task(im, uid, by_user_id)
    im.status = ImageStatus.CONSENSUS.value
    im.assigned_to = im.assigned_at = None
    im.assignee_id = im.lease_expires_at = im.lease_started_at = None
    im.agreement = None
    im.version += 1
    db.add(AnnotationEvent(image_id=im.id, user_id=by_user_id, action="consensus_assign",
                           after={"users": user_ids}))


def open_task_for(db: Session, image: Image, user_id: str) -> LabelTask | None:
    """The user's private task on this image, while the image is still being labeled independently."""
    if image.status != ImageStatus.CONSENSUS.value:
        return None
    return db.scalar(select(LabelTask).where(LabelTask.image_id == image.id, LabelTask.user_id == user_id))


def next_task(db: Session, project_id: str, user_id: str, exclude: list[str] | None = None) -> LabelTask | None:
    q = (select(LabelTask).join(Image, Image.id == LabelTask.image_id)
         .where(Image.project_id == project_id, Image.status == ImageStatus.CONSENSUS.value,
                LabelTask.user_id == user_id, LabelTask.status.in_(OPEN)))
    if exclude:
        q = q.where(LabelTask.image_id.not_in(exclude))
    q = q.order_by(case((LabelTask.status == "in_progress", 0), else_=1), LabelTask.created_at)
    task = db.scalar(q.limit(1))
    if task is not None:
        start(task)
        db.commit()
    return task


def start(task: LabelTask) -> None:
    if task.status == "todo":
        task.status = "in_progress"
    if task.started_at is None:
        task.started_at = utcnow()


def reopen(db: Session, task: LabelTask) -> None:
    if task.image.status != ImageStatus.CONSENSUS.value:
        raise ConsensusError("this image has already been merged")
    task.status = "in_progress"
    task.version += 1
    db.commit()


def submit_task(db: Session, task: LabelTask, image: Image, project: Project, user_id: str,
                accept_all: bool) -> list[dict]:
    if task.status not in OPEN:
        raise ConsensusError("already submitted; reopen it from your session history to change it")
    warnings = finalize_set(db, image, project, task.annotations, accept_all)
    now = utcnow()
    task.status = "submitted"
    task.submitted_at = now
    started = aware(task.started_at)
    task.review_seconds = round((now - started).total_seconds(), 2) if started else None
    task.version += 1
    db.add(AnnotationEvent(image_id=image.id, user_id=user_id, action="consensus_submit",
                           after={"task": task.id, "review_seconds": task.review_seconds}))
    db.flush()
    if all(t.status == "submitted" for t in image.tasks):
        merge(db, image, project)
    return warnings


def cancel_tasks(db: Session, project: Project, by_user_id: str, user_id: str | None = None,
                 image_ids: list[str] | None = None) -> int:
    """Remove unfinished tasks (e.g. an annotator left). Images whose remaining tasks are all
    submitted are merged with what was submitted; images left with no tasks go back to the queue."""
    q = (select(LabelTask).join(Image, Image.id == LabelTask.image_id)
         .where(Image.project_id == project.id, Image.status == ImageStatus.CONSENSUS.value,
                LabelTask.status.in_(OPEN)))
    if user_id:
        q = q.where(LabelTask.user_id == user_id)
    if image_ids is not None:
        q = q.where(LabelTask.image_id.in_(image_ids))
    tasks = list(db.scalars(q))
    images = {t.image_id: t.image for t in tasks}
    for t in tasks:
        db.add(AnnotationEvent(image_id=t.image_id, user_id=by_user_id, action="consensus_cancel",
                               before={"user": t.user_id}))
        t.image.tasks.remove(t)
    db.flush()
    for im in images.values():
        if not im.tasks:
            im.status = ImageStatus.PRELABELED.value
            im.version += 1
        elif all(t.status == "submitted" for t in im.tasks):
            merge(db, im, project)
    db.commit()
    return len(tasks)


# ---------------------------------------------------------------- merging
@dataclass
class _Cluster:
    members: list[tuple[LabelTask, Annotation]] = field(default_factory=list)
    box: tuple[float, float, float, float] = (0, 0, 0, 0)

    def add(self, task: LabelTask, a: Annotation) -> None:
        self.members.append((task, a))
        self.box = _mean_box([m for _, m in self.members])

    def has(self, task: LabelTask) -> bool:
        return any(t.id == task.id for t, _ in self.members)


def _xyxy(a: Annotation) -> tuple[float, float, float, float]:
    return (a.x, a.y, a.x + a.w, a.y + a.h)


def _mean_box(anns: list[Annotation]) -> tuple[float, float, float, float]:
    n = len(anns)
    return tuple(sum(_xyxy(a)[k] for a in anns) / n for k in range(4))  # type: ignore[return-value]


def cluster_boxes(per_task: list[tuple[LabelTask, list[Annotation]]], match_iou: float = MATCH_IOU) -> list[_Cluster]:
    """Greedy matching: each box joins the best-overlapping cluster that doesn't already hold a box
    from the same annotator (one vote per annotator per object). Class is ignored here so class
    disagreements are detected rather than split into separate objects."""
    clusters: list[_Cluster] = []
    for task, anns in per_task:
        for a in sorted(anns, key=lambda a: -(a.w * a.h)):
            best, best_iou = None, match_iou
            for c in clusters:
                if c.has(task):
                    continue
                v = iou(c.box, _xyxy(a))
                if v >= best_iou:
                    best, best_iou = c, v
            if best is None:
                best = _Cluster()
                clusters.append(best)
            best.add(task, a)
    return clusters


def merge(db: Session, image: Image, project: Project) -> None:
    """Merge the submitted tasks into the image's final annotation set."""
    cats = {c.id: c for c in db.scalars(select(Category).where(Category.project_id == project.id))}
    tasks = [t for t in image.tasks if t.status == "submitted"]
    n = len(tasks)
    majority = n // 2 + 1
    per_task = [(t, [a for a in t.annotations if a.status == AnnStatus.ACCEPTED.value]) for t in tasks]
    clusters = cluster_boxes(per_task)

    model_by_id = {a.id: a for a in image.annotations}
    used_model_ids: set[str] = set()
    merged: list[Annotation] = []
    disputed = unanimous = 0
    hits: Counter[str] = Counter()
    agreed_clusters: list[tuple[_Cluster, int]] = []

    for c in clusters:
        votes = len(c.members)
        class_votes = Counter(a.category_id for _, a in c.members)
        (top_cls, top_n), *rest = class_votes.most_common()
        tie = bool(rest) and rest[0][1] == top_n
        agreed = top_n >= majority and not tie
        winners = [a for _, a in c.members if a.category_id == top_cls] if not tie else [a for _, a in c.members]
        x1, y1, x2, y2 = _mean_box(winners)

        # Credit the model when the agreeing boxes all started from the same model proposal.
        froms = Counter((a.original or {}).get("from") for a in winners)
        origin_id, origin_n = froms.most_common(1)[0]
        origin = model_by_id.get(origin_id) if origin_id and origin_n == len(winners) else None
        consensus_info = {
            "votes": votes, "of": n,
            "classes": {cats[k].name if k in cats else str(k): v for k, v in class_votes.most_common()},
            "agreed": agreed,
        }
        if origin is not None:
            used_model_ids.add(origin.id)
            unchanged = all(a.source == AnnSource.MODEL.value for a in winners) and origin.category_id == top_cls
            source = AnnSource.MODEL.value if unchanged else AnnSource.MODEL_EDITED.value
            original = {**(origin.original or {}), "consensus": consensus_info}
            confidence, model_version = origin.confidence, origin.model_version
        else:
            source, original, confidence, model_version = AnnSource.HUMAN.value, {"consensus": consensus_info}, None, ""
        attrs: dict = {}
        for _, a in c.members:  # keep attributes most annotators set
            for k, v in (a.attributes or {}).items():
                attrs.setdefault(k, Counter())[v if not isinstance(v, list) else str(v)] += 1
        merged.append(Annotation(
            id=new_id(), image_id=image.id, category_id=top_cls,
            x=round(x1, 2), y=round(y1, 2), w=round(x2 - x1, 2), h=round(y2 - y1, 2),
            confidence=confidence, source=source, model_version=model_version,
            status=AnnStatus.ACCEPTED.value if agreed else AnnStatus.PROPOSED.value,
            attributes={k: cnt.most_common(1)[0][0] for k, cnt in attrs.items()},
            original=original,
        ))
        if agreed:
            agreed_clusters.append((c, top_cls))
            for t, a in c.members:
                if a.category_id == top_cls:
                    hits[t.id] += 1
        else:
            disputed += 1
        if votes == n and top_n == n:
            unanimous += 1

    # Replace the final set: model proposals represented by a merged box are superseded; the rest
    # were rejected by the annotators and are kept as rejected (for model precision metrics).
    for a in list(image.annotations):
        if a.id in used_model_ids or a.source == AnnSource.HUMAN.value:
            image.annotations.remove(a)
        elif a.status != AnnStatus.REJECTED.value:
            a.status = AnnStatus.REJECTED.value
    image.annotations.extend(merged)

    # Agreement: per image (share of objects everyone agreed on) and per annotator
    # (Jaccard of their boxes vs the agreed result: hits / (their boxes + agreed objects they missed)).
    image.agreement = round(unanimous / len(clusters), 4) if clusters else 1.0
    for t, anns in per_task:
        missed = sum(1 for c, cls in agreed_clusters
                     if not any(tt.id == t.id and a.category_id == cls for tt, a in c.members))
        denom = len(anns) + missed
        t.agreement = round(hits[t.id] / denom, 4) if denom else 1.0

    now = utcnow()
    image.reviewed_at = now
    image.reviewed_by = None
    secs = [t.review_seconds for t in tasks if t.review_seconds is not None]
    image.review_seconds = round(sum(secs) / len(secs), 2) if secs else None
    if disputed:
        image.status = ImageStatus.ADJUDICATION.value
        image.qa_pending = True
    else:
        image.status = ImageStatus.REVIEWED.value
    image.version += 1
    db.add(AnnotationEvent(image_id=image.id, action="consensus_merge", after={
        "annotators": n, "objects": len(clusters), "disputed": disputed, "agreement": image.agreement}))


# ---------------------------------------------------------------- summaries
def task_counts(db: Session, project_id: str) -> dict[str, dict[str, int]]:
    """Per user: consensus tasks still open / submitted in this project."""
    rows = db.execute(
        select(LabelTask.user_id,
               func.sum(case((LabelTask.status.in_(OPEN), 1), else_=0)),
               func.sum(case((LabelTask.status == "submitted", 1), else_=0)),
               func.avg(LabelTask.agreement))
        .join(Image, Image.id == LabelTask.image_id)
        .where(Image.project_id == project_id)
        .group_by(LabelTask.user_id)
    )
    return {uid: {"consensus_todo": int(todo or 0), "consensus_done": int(done or 0),
                  "consensus_agreement": round(float(agr), 4) if agr is not None else None}
            for uid, todo, done, agr in rows}


def open_task_count(db: Session, project_id: str, user_id: str) -> int:
    return db.scalar(
        select(func.count()).select_from(LabelTask).join(Image, Image.id == LabelTask.image_id)
        .where(Image.project_id == project_id, Image.status == ImageStatus.CONSENSUS.value,
               LabelTask.user_id == user_id, LabelTask.status.in_(OPEN))
    ) or 0


def annotator_ids(image: Image) -> set[str]:
    return {t.user_id for t in image.tasks}
