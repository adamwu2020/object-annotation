"""Minimal background job runner.

The README targets Celery + Redis; for a single-node deployment we use thread pools with job
state persisted in the ``job`` table, behind the same ``enqueue`` interface. Inference runs on a
single worker so GPU work is serialised; exports run on a separate pool.
"""
from __future__ import annotations

import logging
import traceback
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

from ..config import get_settings
from ..db import session_scope
from ..models import Job, utcnow

log = logging.getLogger(__name__)

_HANDLERS: dict[str, Callable[[str, dict], dict]] = {}
_POOLS: dict[str, ThreadPoolExecutor] = {}
_POOL_FOR = {"prelabel": "gpu", "preprocess": "cpu", "export": "cpu"}


def handler(job_type: str):
    def deco(fn: Callable[[str, dict], dict]):
        _HANDLERS[job_type] = fn
        return fn

    return deco


def _pool(name: str) -> ThreadPoolExecutor:
    if name not in _POOLS:
        _POOLS[name] = ThreadPoolExecutor(max_workers=1 if name == "gpu" else 2, thread_name_prefix=f"job-{name}")
    return _POOLS[name]


def enqueue(job_type: str, params: dict, project_id: str | None = None) -> str:
    with session_scope() as db:
        job = Job(type=job_type, params=params, project_id=project_id)
        db.add(job)
        db.flush()
        job_id = job.id
    if get_settings().run_jobs_inline:
        _run(job_id)
    else:
        _pool(_POOL_FOR.get(job_type, "cpu")).submit(_run, job_id)
    return job_id


def set_progress(job_id: str, progress: float) -> None:
    with session_scope() as db:
        job = db.get(Job, job_id)
        if job:
            job.progress = max(0.0, min(1.0, progress))


def _run(job_id: str) -> None:
    with session_scope() as db:
        job = db.get(Job, job_id)
        if job is None:
            return
        job.status = "running"
        job_type, params = job.type, dict(job.params)
    try:
        result = _HANDLERS[job_type](job_id, params) or {}
        with session_scope() as db:
            job = db.get(Job, job_id)
            job.status, job.progress, job.result, job.finished_at = "done", 1.0, result, utcnow()
    except Exception as e:  # noqa: BLE001 - record any failure on the job
        log.exception("job %s (%s) failed", job_id, job_type)
        with session_scope() as db:
            job = db.get(Job, job_id)
            job.status, job.error, job.finished_at = "failed", f"{e}\n{traceback.format_exc()[-2000:]}", utcnow()


def recover_interrupted_jobs() -> None:
    """Jobs left 'running'/'queued' by a crashed process are marked failed on startup, and
    images stuck mid-prelabel go back to PREPROCESSED so they can be re-queued."""
    from ..models import Image, ImageStatus

    with session_scope() as db:
        for job in db.query(Job).filter(Job.status.in_(["queued", "running"])):
            job.status, job.error, job.finished_at = "failed", "interrupted by server restart", utcnow()
        db.query(Image).filter(Image.status == ImageStatus.PRELABELING.value).update(
            {Image.status: ImageStatus.PREPROCESSED.value}
        )


def shutdown() -> None:
    for pool in _POOLS.values():
        pool.shutdown(wait=False, cancel_futures=True)
    _POOLS.clear()
