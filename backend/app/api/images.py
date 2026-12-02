from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import FileResponse
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..db import get_db
from ..deps import MANAGERS, current_user, image_in_org, get_project, require_manager, require_reviewer
from ..models import AnnotationEvent, Image, ImageStatus, LabelTask, Project, User
from ..schemas import AnnotationSetIn, FlagIn, QADecisionIn, SubmitIn, UnflagIn
from ..security import sign_file_url, verify_file_signature
from ..services import consensus, queue
from ..services.annotations import (
    ConflictError,
    ValidationError,
    aware,
    category_map,
    finalize_set,
    sanity_check,
    save_annotations,
    serialize,
    submit,
)
from ..storage import get_storage

router = APIRouter(tags=["images"])


def image_out(db: Session, im: Image, project: Project, task: LabelTask | None = None) -> dict:
    """An image as the editor sees it. With ``task`` (consensus labeling) the annotations and
    version are that annotator's private copy, never the other annotators' work."""
    cats = category_map(db, project.id)
    task_user_ids = [t.user_id for t in im.tasks]
    users = {u.id: u.username for u in db.scalars(select(User).where(
        User.id.in_([x for x in (im.assignee_id, im.reviewed_by, im.assigned_to, *task_user_ids) if x])))}
    anns = task.annotations if task is not None else im.annotations
    consensus_info = None
    if im.tasks:
        consensus_info = {
            "annotators": len(im.tasks),
            "submitted": sum(1 for t in im.tasks if t.status == "submitted"),
            "agreement": im.agreement,
            # Who labeled it is shown to reviewers/managers only after the merge.
            "users": [users.get(t.user_id) for t in im.tasks] if task is None else None,
        }
    return {
        "id": im.id, "project_id": im.project_id, "file_name": im.file_name,
        "width": im.width, "height": im.height, "status": im.status,
        "version": task.version if task is not None else im.version,
        "task": {"id": task.id, "status": task.status} if task is not None else None,
        "consensus": consensus_info,
        "url": sign_file_url(im.storage_key), "thumb_url": sign_file_url(im.thumb_key) if im.thumb_key else None,
        "uncertainty": im.uncertainty, "model_version": im.model_version, "meta": im.meta or {},
        "assignee": users.get(im.assignee_id or ""), "lease_expires_at": aware(im.lease_expires_at),
        "assigned_to": users.get(im.assigned_to or ""),
        "reviewed_by": users.get(im.reviewed_by or ""), "qa_pending": im.qa_pending, "qa_comment": im.qa_comment,
        "flag_reason": im.flag_reason, "flag_note": im.flag_note, "near_duplicate_of": im.near_duplicate_of,
        "annotations": [serialize(a, project, cats) for a in anns],
        "issues": sanity_check(im, project, cats, anns),
    }


def _task(db: Session, im: Image, user: User) -> LabelTask | None:
    return consensus.open_task_for(db, im, user.id)




def _lease_or_409(im: Image, user: User) -> None:
    try:
        queue.ensure_lease(im, user.id)
    except queue.LeaseError as e:
        raise HTTPException(409, str(e)) from e


# ---------------------------------------------------------------- files (pre-signed)
@router.get("/files/{key:path}")
def get_file(key: str, exp: int = Query(...), sig: str = Query(...)):
    if not verify_file_signature(key, exp, sig):
        raise HTTPException(403, "invalid or expired signature")
    try:
        path = get_storage().path(key)
    except ValueError as e:
        raise HTTPException(400, "bad key") from e
    if not path.exists():
        raise HTTPException(404, "file not found")
    return FileResponse(path, headers={"Cache-Control": "private, max-age=600"})


# ---------------------------------------------------------------- work queue
@router.get("/projects/{project_id}/tasks/next")
def next_task(
    project: Project = Depends(get_project), db: Session = Depends(get_db), user: User = Depends(current_user),
    exclude: list[str] = Query(default=[]), order: str = "uncertainty",
):
    # Consensus tasks (independent labeling) come first: they block other annotators' merges.
    task = consensus.next_task(db, project.id, user.id, exclude)
    if task is not None:
        return {"image": image_out(db, task.image, project, task)}
    assigned_only = (project.settings or {}).get("queue_mode") == "assigned_only" and user.role not in MANAGERS
    im = queue.next_task(db, project.id, user.id, exclude, order, assigned_only=assigned_only)
    if im is None:
        return {"image": None}
    return {"image": image_out(db, im, project)}


@router.get("/projects/{project_id}/qa/next")
def next_qa(
    project: Project = Depends(get_project), db: Session = Depends(get_db), user: User = Depends(require_reviewer),
    exclude: list[str] = Query(default=[]),
):
    im = queue.next_qa(db, project.id, user.id, exclude)
    return {"image": image_out(db, im, project) if im else None}


@router.get("/images/{image_id}")
def get_image(image_id: str, db: Session = Depends(get_db), user: User = Depends(current_user)):
    im, project = image_in_org(db, image_id, user)
    task = _task(db, im, user)
    if im.status == ImageStatus.CONSENSUS.value and task is None and user.role not in MANAGERS:
        raise HTTPException(403, "this image is being labeled independently by other annotators")
    return image_out(db, im, project, task)


@router.post("/images/{image_id}/open")
def open_image(image_id: str, db: Session = Depends(get_db), user: User = Depends(current_user)):
    """Lease a specific image for editing (e.g. go back to a previously submitted one)."""
    im, project = image_in_org(db, image_id, user)
    task = _task(db, im, user)
    if task is not None:
        try:
            consensus.reopen(db, task)
        except consensus.ConsensusError as e:
            raise HTTPException(409, str(e)) from e
        return image_out(db, im, project, task)
    if user.role not in MANAGERS and im.reviewed_by not in (None, user.id) and im.assignee_id != user.id:
        raise HTTPException(403, "only the original annotator or a manager can re-open this image")
    try:
        queue.open_image(db, im, user.id)
    except queue.LeaseError as e:
        raise HTTPException(409, str(e)) from e
    return image_out(db, im, project)


@router.post("/images/{image_id}/lease")
def renew_lease(image_id: str, db: Session = Depends(get_db), user: User = Depends(current_user)):
    im, _ = image_in_org(db, image_id, user)
    if _task(db, im, user) is not None:
        return {"lease_expires_at": None}  # private consensus copies need no lease
    try:
        queue.renew(db, im, user.id)
    except queue.LeaseError as e:
        raise HTTPException(409, str(e)) from e
    return {"lease_expires_at": aware(im.lease_expires_at)}


@router.post("/images/{image_id}/release")
def release(image_id: str, db: Session = Depends(get_db), user: User = Depends(current_user)):
    im, _ = image_in_org(db, image_id, user)
    if _task(db, im, user) is None:
        queue.release(db, im, user.id)
    return {"status": im.status}


# ---------------------------------------------------------------- annotations
@router.put("/images/{image_id}/annotations")
def put_annotations(image_id: str, body: AnnotationSetIn, db: Session = Depends(get_db),
                    user: User = Depends(current_user)):
    im, project = image_in_org(db, image_id, user)
    task = _task(db, im, user)
    if task is not None:
        if task.status not in consensus.OPEN:
            raise HTTPException(409, "you already submitted this image; reopen it from your session history to edit")
    else:
        _lease_or_409(im, user)
    try:
        save_annotations(db, im, project, user.id, [a.model_dump() for a in body.annotations], body.version,
                         target=task)
    except ConflictError as e:
        db.rollback()
        raise HTTPException(409, str(e)) from e
    except ValidationError as e:
        db.rollback()
        raise HTTPException(422, {"issues": e.issues}) from e
    db.commit()
    return image_out(db, im, project, task)


@router.post("/images/{image_id}/submit")
def submit_image(image_id: str, body: SubmitIn, db: Session = Depends(get_db), user: User = Depends(current_user)):
    im, project = image_in_org(db, image_id, user)
    task = _task(db, im, user)
    if task is not None:
        if body.version is not None and body.version != task.version:
            raise HTTPException(409, f"annotations are at version {task.version}, client sent {body.version}")
        try:
            warnings = consensus.submit_task(db, task, im, project, user.id, body.accept_all)
        except consensus.ConsensusError as e:
            raise HTTPException(409, str(e)) from e
        except ValidationError as e:
            db.rollback()
            raise HTTPException(422, {"issues": e.issues}) from e
        db.commit()
        return {"status": "SUBMITTED", "warnings": warnings, "review_seconds": task.review_seconds,
                "image_status": im.status}
    _lease_or_409(im, user)
    if body.version is not None and body.version != im.version:
        raise HTTPException(409, f"image is at version {im.version}, client sent {body.version}")
    if im.status in (ImageStatus.REVIEWED.value, ImageStatus.AUTO_ACCEPTED.value, ImageStatus.ADJUDICATION.value):
        # Only QA leases hold images in these states (re-opened images go to IN_REVIEW).
        raise HTTPException(400, "this image is in QA; use the QA decision endpoint")
    try:
        warnings = submit(db, im, project, user.id, body.accept_all)
    except ValidationError as e:
        db.rollback()
        raise HTTPException(422, {"issues": e.issues}) from e
    db.commit()
    return {"status": im.status, "warnings": warnings, "review_seconds": im.review_seconds}


@router.post("/images/{image_id}/flag")
def flag_image(image_id: str, body: FlagIn, db: Session = Depends(get_db), user: User = Depends(current_user)):
    im, _ = image_in_org(db, image_id, user)
    if _task(db, im, user) is not None:
        raise HTTPException(400, "images labeled by several annotators can't be flagged individually; "
                                 "skip it or tell your admin")
    _lease_or_409(im, user)
    im.flag_reason, im.flag_note = body.reason, body.note
    db.add(AnnotationEvent(image_id=im.id, user_id=user.id, action="flag", after=body.model_dump()))
    queue.release(db, im, user.id, to_status=ImageStatus.FLAGGED.value)
    return {"status": im.status}


@router.post("/images/{image_id}/unflag")
def unflag_image(image_id: str, body: UnflagIn, db: Session = Depends(get_db), user: User = Depends(require_manager)):
    im, _ = image_in_org(db, image_id, user)
    if im.status != ImageStatus.FLAGGED.value:
        raise HTTPException(400, "image is not flagged")
    if body.action == "skip":
        im.status = ImageStatus.SKIPPED.value
    else:
        im.status = ImageStatus.PRELABELED.value if im.model_version else ImageStatus.PREPROCESSED.value
        im.flag_reason = im.flag_note = ""
    db.add(AnnotationEvent(image_id=im.id, user_id=user.id, action="unflag", after=body.model_dump()))
    db.commit()
    return {"status": im.status}


@router.post("/images/{image_id}/qa")
def qa_decision(image_id: str, body: QADecisionIn, db: Session = Depends(get_db),
                user: User = Depends(require_reviewer)):
    im, project = image_in_org(db, image_id, user)
    if not im.qa_pending:
        raise HTTPException(400, "image is not pending QA")
    if im.status == ImageStatus.ADJUDICATION.value:
        if not body.approve:
            raise HTTPException(400, "settle the disputed boxes (confirm or delete each), then approve")
        try:
            queue.ensure_lease(im, user.id)
            finalize_set(db, im, project, im.annotations, accept_all=False)
        except queue.LeaseError as e:
            raise HTTPException(409, str(e)) from e
        except ValidationError as e:
            db.rollback()
            raise HTTPException(422, {"issues": e.issues}) from e
    try:
        queue.qa_decide(db, im, user.id, body.approve, body.comment)
    except queue.LeaseError as e:
        raise HTTPException(409, str(e)) from e
    return {"status": im.status}


@router.get("/images/{image_id}/history")
def history(image_id: str, db: Session = Depends(get_db), user: User = Depends(current_user)):
    image_in_org(db, image_id, user)
    users = {u.id: u.username for u in db.scalars(select(User).where(User.org_id == user.org_id))}
    return [
        {"id": e.id, "action": e.action, "annotation_id": e.annotation_id, "user": users.get(e.user_id or ""),
         "before": e.before, "after": e.after, "at": e.at}
        for e in db.scalars(select(AnnotationEvent).where(AnnotationEvent.image_id == image_id)
                            .order_by(AnnotationEvent.id))
    ]
