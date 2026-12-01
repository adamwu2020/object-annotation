"""Export job: approved annotations → zip archive + immutable dataset version (README §10)."""
from __future__ import annotations

import hashlib
import json
import zipfile
from collections import Counter
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import selectinload

from ..db import session_scope
from ..exporters import FORMATS, WRITERS, ExAnnotation, ExCategory, ExImage, image_dir
from ..exporters.split import stratified_split
from ..models import (
    APPROVED_STATUSES,
    AnnStatus,
    Category,
    DatasetVersion,
    Image,
    Project,
    User,
    new_id,
    utcnow,
)
from ..storage import get_storage
from . import jobs

DEFAULT_OPTIONS = {
    "format": "coco",
    "statuses": [s.value for s in APPROVED_STATUSES],
    "include_images": True,
    "split": {"train": 0.8, "val": 0.1, "test": 0.1},
    "seed": 42,
    "group_by": None,       # image meta key, e.g. "sequence" or "location"
    "categories": None,     # subset of category names (None = all)
    "remap": {},            # {"truck": "car"} merge categories at export time
    "exclude_difficult": False,
}


def normalize_options(opts: dict) -> dict:
    o = {**DEFAULT_OPTIONS, **{k: v for k, v in opts.items() if v is not None}}
    if o["format"] not in FORMATS:
        raise ValueError(f"format must be one of {FORMATS}")
    return o


@jobs.handler("export")
def run_export(job_id: str, params: dict) -> dict:
    project_id = params["project_id"]
    opts = normalize_options(params.get("options", {}))
    storage = get_storage()
    with session_scope() as db:
        project = db.get(Project, project_id)
        cats = list(db.scalars(select(Category).where(Category.project_id == project_id).order_by(Category.export_id)))
        users = {u.id: u.username for u in db.scalars(select(User))}
        remap: dict[str, str] = opts["remap"] or {}
        wanted = set(opts["categories"] or [c.name for c in cats])
        # Final category list after subset + remap, keeping the target's stable id.
        by_name = {c.name: c for c in cats}
        final_names: list[str] = []
        for c in cats:
            target = remap.get(c.name, c.name)
            if c.name in wanted and target not in final_names and target in by_name:
                final_names.append(target)
        ex_cats = [ExCategory(by_name[n].export_id, n, by_name[n].supercategory) for n in final_names]
        cat_name = {c.id: c.name for c in cats}

        images = list(db.scalars(
            select(Image)
            .where(Image.project_id == project_id, Image.status.in_(opts["statuses"]))
            .options(selectinload(Image.annotations))
            .order_by(Image.created_at)
        ))
        ex_images: list[ExImage] = []
        used_names: set[str] = set()
        for im in images:
            anns = []
            for a in im.annotations:
                if a.status != AnnStatus.ACCEPTED.value:
                    continue
                name = cat_name[a.category_id]
                if name not in wanted:
                    continue
                name = remap.get(name, name)
                if name not in final_names:
                    continue
                if opts["exclude_difficult"] and (a.attributes or {}).get("difficult"):
                    continue
                anns.append(ExAnnotation(a.id, name, (a.x, a.y, a.w, a.h), a.confidence, a.source,
                                         users.get(a.updated_by or a.created_by or "", "model"), a.attributes or {}))
            ext = Path(im.storage_key).suffix
            fname = _unique_name(Path(im.file_name).stem, ext, im.id, used_names)
            ex_images.append(ExImage(im.id, fname, im.width, im.height, "", anns, im.storage_key))

        group_key = opts["group_by"]
        meta = {im.id: im.meta or {} for im in images}
        assignment = stratified_split(
            [(e.id, [a.category for a in e.annotations],
              str(meta[e.id].get(group_key)) if group_key and meta[e.id].get(group_key) is not None else None)
             for e in ex_images],
            opts["split"] or {"train": 1.0},
            seed=int(opts["seed"]),
        )
        for e in ex_images:
            e.split = assignment.get(e.id, "train")

        # Read-only until the archive is written: SQLite allows one writer, and progress
        # updates use their own sessions.
        version_id = new_id()
        name = params.get("name") or \
            f"v{db.query(DatasetVersion).filter(DatasetVersion.project_id == project_id).count() + 1}"
        info = {"description": project.name, "version": name, "date_created": utcnow().isoformat(),
                "dataset_version_id": version_id}

        key = f"exports/{project_id}/{version_id}.zip"
        out_path = storage.path(key)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_images = []
        sha_by_id = {im.id: im.sha256 for im in images}
        with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            WRITERS[opts["format"]](zf, ex_images, ex_cats, info)
            for n, e in enumerate(ex_images):
                if opts["include_images"] and e.storage_path:
                    zf.write(storage.path(e.storage_path), f"{image_dir(opts['format'], e)}/{e.file_name}",
                             compress_type=zipfile.ZIP_STORED)
                manifest_images.append({"id": e.id, "file_name": e.file_name, "split": e.split,
                                        "sha256": sha_by_id[e.id],
                                        "boxes": len(e.annotations)})
                if n % 200 == 0:
                    jobs.set_progress(job_id, 0.1 + 0.85 * n / max(1, len(ex_images)))
            stats = _stats(ex_images)
            stats["model_versions"] = sorted({im.model_version for im in images if im.model_version})
            manifest = {**info, "format": opts["format"], "options": opts, "stats": stats,
                        "categories": [c.__dict__ for c in ex_cats], "images": manifest_images}
            manifest["manifest_sha256"] = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
            zf.writestr("manifest.json", json.dumps(manifest, indent=1))

        db.add(DatasetVersion(id=version_id, project_id=project_id, name=name, format=opts["format"],
                              options=opts, stats=stats, storage_key=key, created_by=params.get("user_id")))
        now = utcnow()
        for im in images:
            im.last_exported_at = now
        return {"dataset_version_id": version_id, "name": name, **stats}


def _unique_name(stem: str, ext: str, image_id: str, used: set[str]) -> str:
    safe = "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in stem) or image_id
    name = f"{safe}{ext}"
    if name in used:
        name = f"{safe}_{image_id[:8]}{ext}"
    used.add(name)
    return name


def _stats(images: list[ExImage]) -> dict:
    per_class = Counter(a.category for e in images for a in e.annotations)
    per_split = Counter(e.split for e in images)
    return {
        "images": len(images),
        "boxes": sum(per_class.values()),
        "per_class": dict(sorted(per_class.items())),
        "per_split": dict(sorted(per_split.items())),
    }
