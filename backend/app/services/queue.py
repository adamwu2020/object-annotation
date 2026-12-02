"""Work queue with leases (README §7.4) and QA sampling (README §11)."""
from __future__ import annotations

import random
from datetime import timedelta

from sqlalchemy import and_, case, func, or_, select, update
from sqlalchemy.orm import Session

from ..config import get_settings
from ..models import AnnotationEvent, Image, ImageStatus, LabelTask, utcnow
from .annotations import aware

QUEUE_STATUSES = (ImageStatus.PRELABELED.value, ImageStatus.QA_REJECTED.value, ImageStatus.IN_REVIEW.value)
QA_STATUSES = (ImageStatus.REVIEWED.value, ImageStatus.AUTO_ACCEPTED.value, ImageStatus.ADJUDICATION.value)


class LeaseError(Exception):
    pass


def _lease_free(user_id: str):
    now = utcnow()
    return or_(Image.assignee_id.is_(None), Image.lease_expires_at < now, Image.assignee_id == user_id)


def _claim(db: Session, image_id: str, user_id: str, allowed_status: tuple[str, ...], new_status: str | None) -> bool:
    """Atomic compare-and-set lease claim (safe under concurrent requests)."""
    now = utcnow()
    values = {
        Image.assignee_id: user_id,
        Image.lease_expires_at: now + timedelta(minutes=get_settings().lease_minutes),
        # Keep the original start time when renewing your own lease.
        Image.lease_started_at: case((Image.assignee_id == user_id, Image.lease_started_at), else_=now),
    }
    if new_status:
        values[Image.status] = new_status
    res = db.execute(
        update(Image)
        .where(Image.id == image_id, Image.status.in_(allowed_status), _lease_free(user_id))
        .values(values)
        .execution_options(synchronize_session=False)
    )
    if res.rowcount == 1:
        db.commit()
        return True
    db.rollback()
    return False


def next_task(db: Session, project_id: str, user_id: str, exclude: list[str] | None = None,
              order: str = "uncertainty", assigned_only: bool = False) -> Image | None:
    """Lease the next image: own unfinished leases first, then images assigned to the user,
    then QA-rejected, then by uncertainty. Images assigned to someone else are never handed out;
    with ``assigned_only`` the shared (unassigned) pool is excluded too."""
    exclude = exclude or []
    now = utcnow()
    mine = Image.assigned_to == user_id
    eligible = and_(
        Image.project_id == project_id,
        Image.status.in_(QUEUE_STATUSES),
        or_(
            Image.status != ImageStatus.IN_REVIEW.value,
            Image.assignee_id == user_id,
            Image.lease_expires_at < now,
        ),
        _lease_free(user_id),
        mine if assigned_only else or_(Image.assigned_to.is_(None), mine),
    )
    if exclude:
        eligible = and_(eligible, Image.id.not_in(exclude))
    ordering = [
        case((Image.assignee_id == user_id, 0), else_=1),
        case((mine, 0), else_=1),
        case((Image.status == ImageStatus.QA_REJECTED.value, 0), else_=1),
    ]
    ordering += [Image.uncertainty.desc(), Image.created_at] if order == "uncertainty" else [Image.created_at]
    for _ in range(5):  # retry if another annotator grabs the same candidate
        candidates = list(db.scalars(select(Image.id).where(eligible).order_by(*ordering).limit(5)))
        if not candidates:
            return None
        for cid in candidates:
            if _claim(db, cid, user_id, QUEUE_STATUSES, ImageStatus.IN_REVIEW.value):
                return db.get(Image, cid, populate_existing=True)
    return None


def open_image(db: Session, image: Image, user_id: str, allow_statuses: tuple[str, ...] | None = None) -> None:
    """Lease a specific image (re-open from history). Reviewed images go back to IN_REVIEW."""
    allowed = allow_statuses or (*QUEUE_STATUSES, ImageStatus.REVIEWED.value, ImageStatus.AUTO_ACCEPTED.value,
                                 ImageStatus.FLAGGED.value, ImageStatus.QA_APPROVED.value)
    if not _claim(db, image.id, user_id, allowed, ImageStatus.IN_REVIEW.value):
        raise LeaseError("image is leased by someone else or not reviewable")
    db.refresh(image)


def renew(db: Session, image: Image, user_id: str) -> None:
    ensure_lease(image, user_id)
    image.lease_expires_at = utcnow() + timedelta(minutes=get_settings().lease_minutes)
    db.commit()


def ensure_lease(image: Image, user_id: str) -> None:
    exp = aware(image.lease_expires_at)
    if image.assignee_id != user_id or exp is None or exp < utcnow():
        raise LeaseError("you do not hold a valid lease on this image; reload it from the queue")


def release(db: Session, image: Image, user_id: str, to_status: str | None = None) -> None:
    if image.assignee_id == user_id:
        image.assignee_id = None
        image.lease_expires_at = None
        image.lease_started_at = None
        if to_status:
            image.status = to_status
        elif image.status == ImageStatus.IN_REVIEW.value:
            image.status = ImageStatus.QA_REJECTED.value if image.qa_comment else ImageStatus.PRELABELED.value
        db.commit()


# ---------------------------------------------------------------- QA
def sample_for_qa(db: Session, project_id: str, rate: float, annotator_id: str | None = None,
                  seed: int | None = None) -> int:
    """Mark a random ``rate`` fraction of reviewed (not yet audited) images for QA."""
    q = select(Image).where(Image.project_id == project_id, Image.status.in_(QA_STATUSES), Image.qa_pending.is_(False))
    if annotator_id:
        q = q.where(Image.reviewed_by == annotator_id)
    rng = random.Random(seed)
    n = 0
    for im in db.scalars(q):
        if rng.random() < rate:
            im.qa_pending = True
            n += 1
    db.commit()
    return n


def next_qa(db: Session, project_id: str, user_id: str, exclude: list[str] | None = None) -> Image | None:
    q = select(Image.id).where(
        Image.project_id == project_id,
        Image.status.in_(QA_STATUSES),
        Image.qa_pending.is_(True),
        or_(Image.reviewed_by.is_(None), Image.reviewed_by != user_id),  # no self-review
        _lease_free(user_id),
        # Nobody settles a disagreement they took part in.
        ~Image.tasks.any(LabelTask.user_id == user_id),
    )
    if exclude:
        q = q.where(Image.id.not_in(exclude))
    q = q.order_by(case((Image.assignee_id == user_id, 0), else_=1),
                   case((Image.status == ImageStatus.ADJUDICATION.value, 0), else_=1), Image.reviewed_at)
    for cid in list(db.scalars(q.limit(5))):
        if _claim(db, cid, user_id, QA_STATUSES, None):
            return db.get(Image, cid, populate_existing=True)
    return None


def qa_decide(db: Session, image: Image, user_id: str, approve: bool, comment: str) -> None:
    ensure_lease(image, user_id)
    image.qa_pending = False
    image.qa_reviewer_id = user_id
    if approve:
        image.status = ImageStatus.QA_APPROVED.value
        image.qa_comment = ""
    else:
        image.status = ImageStatus.QA_REJECTED.value
        image.qa_comment = comment or "Rejected by QA"
        # Send the rework back to the person who made the mistake.
        if image.reviewed_by:
            image.assigned_to = image.reviewed_by
            image.assigned_at = utcnow()
    image.assignee_id = image.lease_expires_at = image.lease_started_at = None
    image.version += 1
    db.add(AnnotationEvent(image_id=image.id, user_id=user_id, action="qa_approve" if approve else "qa_reject",
                           after={"comment": comment}))
    db.commit()


# ---------------------------------------------------------------- batch assignment
# Images that still need annotation work and can be (re)assigned.
ASSIGNABLE_STATUSES = (ImageStatus.PREPROCESSED.value, ImageStatus.PRELABELING.value, *QUEUE_STATUSES)


def assign_batch(db: Session, project_id: str, user_id: str, by_user_id: str, count: int | None = None,
                 image_ids: list[str] | None = None, order: str = "uncertainty", reassign: bool = False) -> int:
    """Reserve images for an annotator.

    With ``image_ids`` those images are assigned (if still unreviewed); otherwise the next ``count``
    unassigned images from the queue are taken (most uncertain or oldest first). Images someone
    else is actively editing are skipped. ``reassign`` allows taking images assigned to others.
    """
    now = utcnow()
    q = select(Image).where(
        Image.project_id == project_id,
        Image.status.in_(ASSIGNABLE_STATUSES),
        or_(Image.assignee_id.is_(None), Image.assignee_id == user_id, Image.lease_expires_at < now),
    )
    if image_ids is not None:
        q = q.where(Image.id.in_(image_ids))
        if not reassign:
            q = q.where(or_(Image.assigned_to.is_(None), Image.assigned_to == user_id))
    else:
        q = q.where(Image.assigned_to.is_(None))
        q = q.order_by(Image.uncertainty.desc(), Image.created_at) if order == "uncertainty" else q.order_by(Image.created_at)
        q = q.limit(max(0, count or 0))
    n = 0
    for im in db.scalars(q):
        if im.assigned_to != user_id:
            im.assigned_to, im.assigned_at = user_id, now
            n += 1
            db.add(AnnotationEvent(image_id=im.id, user_id=by_user_id, action="assign", after={"to": user_id}))
    db.commit()
    return n


def unassign(db: Session, project_id: str, user_id: str | None, by_user_id: str,
             image_ids: list[str] | None = None) -> int:
    """Return a user's *unfinished* assigned images (or specific images) to the shared pool."""
    q = select(Image).where(Image.project_id == project_id, Image.assigned_to.is_not(None),
                            Image.status.in_(ASSIGNABLE_STATUSES))
    if user_id:
        q = q.where(Image.assigned_to == user_id)
    if image_ids is not None:
        q = q.where(Image.id.in_(image_ids))
    n = 0
    for im in db.scalars(q):
        db.add(AnnotationEvent(image_id=im.id, user_id=by_user_id, action="unassign", before={"to": im.assigned_to}))
        im.assigned_to = im.assigned_at = None
        n += 1
    db.commit()
    return n


def assignment_summary(db: Session, project_id: str) -> dict[str, dict]:
    """Per assigned user: images still to do, images finished, and when work was last assigned."""
    todo = case((Image.status.in_(ASSIGNABLE_STATUSES), 1), else_=0)
    rows = db.execute(
        select(Image.assigned_to, func.sum(todo), func.count(), func.max(Image.assigned_at))
        .where(Image.project_id == project_id, Image.assigned_to.is_not(None))
        .group_by(Image.assigned_to)
    )
    out = {}
    for uid, remaining, total, last in rows:
        out[uid] = {"remaining": int(remaining or 0), "done": int(total - (remaining or 0)), "assigned_total": int(total),
                    "last_assigned_at": last}
    unassigned = db.scalar(select(func.count()).where(
        Image.project_id == project_id, Image.assigned_to.is_(None), Image.status.in_(ASSIGNABLE_STATUSES)))
    out["__pool__"] = {"remaining": int(unassigned or 0)}
    return out
