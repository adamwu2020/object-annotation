"""Set who works on a batch of images, replacing any current assignment.

    no one     -> back to the shared queue
    one user   -> ordinary assignment (reserved for that user)
    2-5 users  -> consensus labeling (each labels a private copy; merged automatically)
"""
from __future__ import annotations

from collections import Counter

from sqlalchemy import select
from sqlalchemy.orm import Session

from ..models import AnnotationEvent, Image, ImageStatus, Project, utcnow
from . import consensus
from .annotations import aware
from .queue import ASSIGNABLE_STATUSES

MAX_PEOPLE = consensus.MAX_ANNOTATORS

# Why an image was left alone (shown to the admin).
FINISHED = "already finished"
BUSY = "open in someone's editor right now"
NOT_PRELABELED = "not pre-labeled yet (needed for several people)"
REWORK = "QA sent it back for rework (one person only)"


class AssignmentError(Exception):
    pass


def _busy(im: Image) -> bool:
    exp = aware(im.lease_expires_at)
    return im.assignee_id is not None and exp is not None and exp > utcnow()


def set_assignments(db: Session, project: Project, image_ids: list[str], user_ids: list[str],
                    by_user_id: str) -> dict:
    user_ids = list(dict.fromkeys(user_ids))
    if len(user_ids) > MAX_PEOPLE:
        raise AssignmentError(f"at most {MAX_PEOPLE} people can share an image")
    images = list(db.scalars(select(Image).where(Image.project_id == project.id, Image.id.in_(image_ids))))
    updated, skipped = 0, Counter()
    now = utcnow()
    for im in images:
        if im.status == ImageStatus.CONSENSUS.value:
            _reassign_consensus(db, project, im, user_ids, by_user_id)
        elif im.status in ASSIGNABLE_STATUSES:
            if _busy(im):
                skipped[BUSY] += 1
                continue
            if len(user_ids) >= 2:
                if im.status == ImageStatus.QA_REJECTED.value:
                    skipped[REWORK] += 1
                    continue
                if im.status in (ImageStatus.PREPROCESSED.value, ImageStatus.PRELABELING.value):
                    skipped[NOT_PRELABELED] += 1
                    continue
                consensus.start_consensus_on(db, im, user_ids, by_user_id)
            else:
                im.assigned_to = user_ids[0] if user_ids else None
                im.assigned_at = now if user_ids else None
                if im.status == ImageStatus.IN_REVIEW.value:  # stale lease: back to the queue state
                    im.status = ImageStatus.QA_REJECTED.value if im.qa_comment else ImageStatus.PRELABELED.value
                    im.assignee_id = im.lease_expires_at = im.lease_started_at = None
                db.add(AnnotationEvent(image_id=im.id, user_id=by_user_id,
                                       action="assign" if user_ids else "unassign", after={"to": user_ids}))
        else:
            skipped[FINISHED] += 1
            continue
        updated += 1
    db.commit()
    missing = len(set(image_ids)) - len(images)
    if missing:
        skipped["not found"] += missing
    return {"updated": updated, "skipped": dict(skipped)}


def _reassign_consensus(db: Session, project: Project, im: Image, user_ids: list[str], by_user_id: str) -> None:
    """Change the people on an image that is being labeled independently. People who stay keep
    their work; people removed lose their private copy."""
    keep = set(user_ids)
    removed = [t for t in im.tasks if t.user_id not in keep]
    for t in removed:
        im.tasks.remove(t)
    db.add(AnnotationEvent(image_id=im.id, user_id=by_user_id, action="consensus_reassign",
                           before={"removed": [t.user_id for t in removed]}, after={"users": user_ids}))
    if len(user_ids) <= 1:
        # Back to ordinary single-person work, starting again from the pre-labels.
        for t in list(im.tasks):
            im.tasks.remove(t)
        im.status = ImageStatus.PRELABELED.value
        im.assigned_to = user_ids[0] if user_ids else None
        im.assigned_at = utcnow() if user_ids else None
        im.version += 1
        return
    present = {t.user_id for t in im.tasks}
    for uid in user_ids:
        if uid not in present:
            consensus.add_task(im, uid, by_user_id)
    db.flush()
    if all(t.status == "submitted" for t in im.tasks):
        consensus.merge(db, im, project)  # everyone still on it has finished


def image_annotators(db: Session, images: list[Image], users: dict[str, str]) -> dict[str, list[dict]]:
    """For the assignment board: who works on each image, and how far along they are."""
    out: dict[str, list[dict]] = {}
    for im in images:
        people = []
        if im.tasks:
            for t in im.tasks:
                people.append({"user": users.get(t.user_id, "?"), "kind": "shared", "status": t.status,
                               "agreement": t.agreement})
        elif im.assigned_to:
            people.append({"user": users.get(im.assigned_to, "?"), "kind": "assigned",
                           "status": "done" if im.status not in ASSIGNABLE_STATUSES else "todo"})
        out[im.id] = people
    return out
