from __future__ import annotations

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse
from sqlalchemy import and_, func, or_, select
from sqlalchemy.orm import Session, selectinload

from ml.detectors import AVAILABLE as DETECTORS

from ..config import get_settings
from ..db import get_db
from ..deps import current_user, get_project, job_in_org, require_manager, user_in_org, version_in_org
from ..models import Category, DatasetVersion, Image, ImageStatus, Job, LabelTask, Project, User
from ..schemas import AssignIn, CategoryIn, ConsensusCancelIn, ConsensusIn, SetAssignmentsIn, ExportIn, PrelabelIn, ProjectIn, ProjectPatch, QASampleIn, UnassignIn
from ..security import sign_file_url
from ..services import consensus, jobs, queue
from ..services.assignments import AssignmentError, image_annotators, set_assignments
from ..services.export import normalize_options
from ..services.metrics import project_metrics
from ..services.preprocess import ingest_image
from ..services.taxonomy import DEFAULT_PROJECT_SETTINGS, available_taxonomies, categories_from_spec, load_taxonomy
from ..storage import get_storage

router = APIRouter(tags=["projects"])

MAX_UPLOAD_BYTES = 50 * 1024 * 1024


def category_out(c: Category) -> dict:
    return {"id": c.id, "name": c.name, "supercategory": c.supercategory, "color": c.color, "hotkey": c.hotkey,
            "aliases": c.aliases, "prompt": c.prompt, "thresholds": c.thresholds, "export_id": c.export_id}


def project_out(db: Session, p: Project, with_counts: bool = True, user: User | None = None) -> dict:
    out = {
        "id": p.id, "name": p.name, "description": p.description,
        "settings": {**DEFAULT_PROJECT_SETTINGS, "detector": get_settings().default_detector, **(p.settings or {})},
        "categories": [category_out(c) for c in p.categories],
        "created_at": p.created_at,
    }
    if with_counts:
        out["status_counts"] = dict(db.execute(
            select(Image.status, func.count()).where(Image.project_id == p.id).group_by(Image.status)).all())
    if user is not None:
        out["assigned_to_me"] = db.scalar(select(func.count()).where(
            Image.project_id == p.id, Image.assigned_to == user.id, Image.status.in_(queue.ASSIGNABLE_STATUSES))
        ) + consensus.open_task_count(db, p.id, user.id)
    return out


def job_out(j: Job) -> dict:
    return {"id": j.id, "type": j.type, "status": j.status, "progress": j.progress, "result": j.result,
            "error": j.error.split("\n")[0] if j.error else "", "created_at": j.created_at,
            "finished_at": j.finished_at, "params": j.params}


@router.get("/taxonomies")
def taxonomies(_: User = Depends(current_user)):
    return {name: load_taxonomy(name) for name in available_taxonomies()}


@router.get("/detectors")
def detectors(_: User = Depends(current_user)):
    return {"available": list(DETECTORS), "default": get_settings().default_detector}


@router.get("/projects")
def list_projects(db: Session = Depends(get_db), user: User = Depends(current_user)):
    return [project_out(db, p, user=user) for p in db.scalars(
        select(Project).where(Project.org_id == user.org_id).order_by(Project.created_at.desc()))]


@router.post("/projects", status_code=201)
def create_project(body: ProjectIn, db: Session = Depends(get_db), user: User = Depends(require_manager)):
    if body.categories:
        spec = [c.model_dump() for c in body.categories]
        for i, c in enumerate(spec, 1):
            c["id"] = i
    else:
        try:
            spec = load_taxonomy(body.taxonomy)["categories"]
        except FileNotFoundError as e:
            raise HTTPException(400, str(e)) from e
    detector = body.settings.get("detector")
    if detector and detector not in DETECTORS:
        raise HTTPException(400, f"detector must be one of {DETECTORS}")
    p = Project(name=body.name, description=body.description, created_by=user.id, org_id=user.org_id,
                settings={**DEFAULT_PROJECT_SETTINGS, "detector": get_settings().default_detector, **body.settings})
    p.categories = categories_from_spec(spec)
    db.add(p)
    db.commit()
    return project_out(db, p)


@router.get("/projects/{project_id}")
def get_project_detail(project: Project = Depends(get_project), db: Session = Depends(get_db),
                       user: User = Depends(current_user)):
    return project_out(db, project, user=user)


@router.patch("/projects/{project_id}")
def patch_project(body: ProjectPatch, project: Project = Depends(get_project), db: Session = Depends(get_db),
                  _: User = Depends(require_manager)):
    if body.name is not None:
        project.name = body.name
    if body.description is not None:
        project.description = body.description
    if body.settings is not None:
        detector = body.settings.get("detector")
        if detector and detector not in DETECTORS:
            raise HTTPException(400, f"detector must be one of {DETECTORS}")
        if body.settings.get("queue_mode", "pool") not in ("pool", "assigned_only"):
            raise HTTPException(400, "queue_mode must be 'pool' or 'assigned_only'")
        project.settings = {**(project.settings or {}), **body.settings}
    db.commit()
    return project_out(db, project)


@router.post("/projects/{project_id}/categories", status_code=201)
def add_category(body: CategoryIn, project: Project = Depends(get_project), db: Session = Depends(get_db),
                 _: User = Depends(require_manager)):
    if any(c.name == body.name for c in project.categories):
        raise HTTPException(409, "category exists")
    next_id = max((c.export_id for c in project.categories), default=0) + 1
    c = categories_from_spec([{**body.model_dump(), "id": next_id}])[0]
    project.categories.append(c)
    db.commit()
    return category_out(c)


@router.patch("/projects/{project_id}/categories/{category_id}")
def update_category(category_id: int, body: CategoryIn, project: Project = Depends(get_project),
                    db: Session = Depends(get_db), _: User = Depends(require_manager)):
    c = db.get(Category, category_id)
    if c is None or c.project_id != project.id:
        raise HTTPException(404, "category not found")
    for k, v in body.model_dump().items():
        setattr(c, k, v)
    db.commit()
    return category_out(c)


# ---------------------------------------------------------------- images
@router.post("/projects/{project_id}/images")
async def upload_images(
    files: list[UploadFile] = File(...),
    prelabel: bool = Form(True),
    project: Project = Depends(get_project),
    db: Session = Depends(get_db),
    _: User = Depends(require_manager),
):
    results = []
    for f in files:
        data = await f.read(MAX_UPLOAD_BYTES + 1)
        name = (f.filename or "image").rsplit("/", 1)[-1]
        if len(data) > MAX_UPLOAD_BYTES:
            results.append({"file_name": name, "status": "error", "detail": "file too large"})
            continue
        r = ingest_image(db, project.id, name, data)
        db.commit()
        results.append(r.__dict__)
    created = [r["image_id"] for r in results if r["status"] == "created"]
    job_id = None
    if prelabel and created:
        job_id = jobs.enqueue("prelabel", {"project_id": project.id, "image_ids": created}, project.id)
    return {"results": results, "created": len(created), "prelabel_job_id": job_id}


@router.get("/projects/{project_id}/images")
def list_images(
    project: Project = Depends(get_project),
    db: Session = Depends(get_db),
    user: User = Depends(current_user),
    status: str | None = Query(None, description="an image status, or 'unfinished' (still needs labeling work)"),
    assigned: str | None = Query(None, description="username, 'me' or 'none' (includes shared/consensus work)"),
    offset: int = Query(0, ge=0),
    limit: int = Query(60, ge=1, le=500),
    ids_only: bool = Query(False, description="return only the ids of all matching images (for 'select all')"),
):
    q = select(Image).where(Image.project_id == project.id)
    cq = select(func.count()).select_from(Image).where(Image.project_id == project.id)
    if status == "unfinished":
        cond = Image.status.in_([*queue.ASSIGNABLE_STATUSES, ImageStatus.CONSENSUS.value])
        q, cq = q.where(cond), cq.where(cond)
    elif status:
        q, cq = q.where(Image.status == status), cq.where(Image.status == status)
    users = {u.id: u.username for u in db.scalars(select(User).where(User.org_id == user.org_id))}
    if assigned:
        if assigned == "none":
            cond = and_(Image.assigned_to.is_(None), ~Image.tasks.any())
        else:
            uid = user.id if assigned == "me" else next((i for i, n in users.items() if n == assigned), "-")
            cond = or_(Image.assigned_to == uid, Image.tasks.any(LabelTask.user_id == uid))
        q, cq = q.where(cond), cq.where(cond)
    if ids_only:
        return {"ids": list(db.scalars(q.with_only_columns(Image.id).order_by(Image.created_at.desc()).limit(10_000)))}
    page = list(db.scalars(q.options(selectinload(Image.tasks)).order_by(Image.created_at.desc())
                           .offset(offset).limit(limit)))
    people = image_annotators(db, page, users)
    items = []
    for im in page:
        items.append({
            "id": im.id, "file_name": im.file_name, "status": im.status, "width": im.width, "height": im.height,
            "uncertainty": im.uncertainty, "thumb_url": sign_file_url(im.thumb_key) if im.thumb_key else None,
            "reviewed_by": users.get(im.reviewed_by or ""), "assignee": users.get(im.assignee_id or ""),
            "assigned_to": users.get(im.assigned_to or ""), "agreement": im.agreement,
            "flag_reason": im.flag_reason, "qa_pending": im.qa_pending, "near_duplicate_of": im.near_duplicate_of,
            "annotators": people[im.id],
        })
    return {"total": db.scalar(cq), "items": items}


@router.post("/projects/{project_id}/prelabel")
def prelabel(body: PrelabelIn, project: Project = Depends(get_project), _: User = Depends(require_manager)):
    job_id = jobs.enqueue("prelabel", {"project_id": project.id, **body.model_dump()}, project.id)
    return {"job_id": job_id}


@router.get("/projects/{project_id}/jobs")
def list_jobs(project: Project = Depends(get_project), db: Session = Depends(get_db), limit: int = 20):
    return [job_out(j) for j in db.scalars(
        select(Job).where(Job.project_id == project.id).order_by(Job.created_at.desc()).limit(limit))]


@router.get("/jobs/{job_id}")
def get_job(job_id: str, db: Session = Depends(get_db), user: User = Depends(current_user)):
    return job_out(job_in_org(db, job_id, user))


@router.get("/projects/{project_id}/metrics")
def metrics(project: Project = Depends(get_project), db: Session = Depends(get_db),
            _: User = Depends(require_manager)):
    return project_metrics(db, project)


# ---------------------------------------------------------------- assignments
@router.get("/projects/{project_id}/assignments")
def list_assignments(project: Project = Depends(get_project), db: Session = Depends(get_db),
                     me: User = Depends(require_manager)):
    summary = queue.assignment_summary(db, project.id)
    pool = summary.pop("__pool__")
    users = list(db.scalars(select(User).where(User.active.is_(True), User.org_id == me.org_id)
                            .order_by(User.username)))
    tasks = consensus.task_counts(db, project.id)
    rows = []
    for u in users:
        s = summary.get(u.id, {"remaining": 0, "done": 0, "assigned_total": 0, "last_assigned_at": None})
        t = tasks.get(u.id, {"consensus_todo": 0, "consensus_done": 0, "consensus_agreement": None})
        rows.append({"user": u.username, "role": u.role, **s, **t})
    return {"unassigned": pool["remaining"], "users": rows,
            "queue_mode": (project.settings or {}).get("queue_mode", "pool")}


@router.post("/projects/{project_id}/assignments")
def assign(body: AssignIn, project: Project = Depends(get_project), db: Session = Depends(get_db),
           me: User = Depends(require_manager)):
    if (body.count is None) == (body.image_ids is None):
        raise HTTPException(400, "give either count or image_ids")
    target = user_in_org(db, body.user, me)
    n = queue.assign_batch(db, project.id, target.id, me.id, body.count, body.image_ids, body.order, body.reassign)
    return {"assigned": n, "user": target.username}


@router.post("/projects/{project_id}/assignments/set")
def set_image_assignments(body: SetAssignmentsIn, project: Project = Depends(get_project),
                          db: Session = Depends(get_db), me: User = Depends(require_manager)):
    """Replace who works on the given images: nobody, one person, or 2-5 people (independent labeling)."""
    user_ids = [user_in_org(db, name, me).id for name in body.users]
    try:
        return set_assignments(db, project, body.image_ids, user_ids, me.id)
    except AssignmentError as e:
        raise HTTPException(422, str(e)) from e


@router.post("/projects/{project_id}/assignments/release")
def release_assignments(body: UnassignIn, project: Project = Depends(get_project), db: Session = Depends(get_db),
                        me: User = Depends(require_manager)):
    uid = user_in_org(db, body.user, me).id if body.user else None
    return {"unassigned": queue.unassign(db, project.id, uid, me.id, body.image_ids)}


@router.post("/projects/{project_id}/consensus")
def create_consensus(body: ConsensusIn, project: Project = Depends(get_project), db: Session = Depends(get_db),
                     me: User = Depends(require_manager)):
    """Have several annotators label the same images independently; results are merged automatically."""
    if (body.count is None) == (body.image_ids is None):
        raise HTTPException(400, "give either count or image_ids")
    user_ids = [user_in_org(db, name, me).id for name in body.users]
    try:
        n = consensus.create_consensus(db, project, user_ids, me.id, body.image_ids, body.count, body.order)
    except consensus.ConsensusError as e:
        raise HTTPException(422, str(e)) from e
    return {"images": n, "users": body.users}


@router.post("/projects/{project_id}/consensus/cancel")
def cancel_consensus(body: ConsensusCancelIn, project: Project = Depends(get_project), db: Session = Depends(get_db),
                     me: User = Depends(require_manager)):
    uid = user_in_org(db, body.user, me).id if body.user else None
    return {"cancelled": consensus.cancel_tasks(db, project, me.id, uid, body.image_ids)}


@router.post("/projects/{project_id}/qa/sample")
def qa_sample(body: QASampleIn, project: Project = Depends(get_project), db: Session = Depends(get_db),
              me: User = Depends(require_manager)):
    annotator_id = None
    if body.annotator:
        annotator_id = user_in_org(db, body.annotator, me).id
    n = queue.sample_for_qa(db, project.id, body.rate, annotator_id, body.seed)
    pending = db.scalar(select(func.count()).where(Image.project_id == project.id, Image.qa_pending.is_(True)))
    return {"sampled": n, "qa_pending": pending}


# ---------------------------------------------------------------- exports
@router.post("/projects/{project_id}/exports")
def create_export(body: ExportIn, project: Project = Depends(get_project), user: User = Depends(require_manager)):
    opts = body.model_dump(exclude={"name"})
    try:
        normalize_options(opts)
    except ValueError as e:
        raise HTTPException(400, str(e)) from e
    if opts.get("statuses"):
        bad = set(opts["statuses"]) - {s.value for s in ImageStatus}
        if bad:
            raise HTTPException(400, f"unknown statuses: {sorted(bad)}")
    job_id = jobs.enqueue("export", {"project_id": project.id, "options": opts, "name": body.name,
                                     "user_id": user.id}, project.id)
    return {"job_id": job_id}


@router.get("/projects/{project_id}/exports")
def list_exports(project: Project = Depends(get_project), db: Session = Depends(get_db)):
    return [
        {"id": v.id, "name": v.name, "format": v.format, "stats": v.stats, "options": v.options,
         "created_at": v.created_at, "download_url": f"/api/v1/exports/{v.id}/download"}
        for v in db.scalars(select(DatasetVersion).where(DatasetVersion.project_id == project.id)
                            .order_by(DatasetVersion.created_at.desc()))
    ]


@router.get("/exports/{version_id}/download")
def download_export(version_id: str, db: Session = Depends(get_db), user: User = Depends(require_manager)):
    v = version_in_org(db, version_id, user)
    if not v.storage_key:
        raise HTTPException(404, "export not found")
    path = get_storage().path(v.storage_key)
    project = db.get(Project, v.project_id)
    safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in project.name)
    return FileResponse(path, media_type="application/zip", filename=f"{safe}_{v.name}_{v.format}.zip")
