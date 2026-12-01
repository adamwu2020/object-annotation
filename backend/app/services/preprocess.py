"""Upload preprocessing: validate, normalise EXIF orientation, dedupe, thumbnail (README §4)."""
from __future__ import annotations

import hashlib
import io
from dataclasses import dataclass

import imagehash
from PIL import ExifTags, Image as PILImage, ImageOps, UnidentifiedImageError
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..models import Image, ImageStatus, new_id
from ..storage import get_storage

# MPO = multi-picture JPEG written by many phone cameras (Samsung, iPhone portrait/burst); it is
# a normal JPEG for browsers. HEIF/HEIC (iPhone default) needs the optional pillow-heif plugin.
ALLOWED_FORMATS = {"JPEG", "MPO", "PNG", "WEBP", "BMP", "TIFF", "GIF", "AVIF", "HEIF"}
# Formats served to the browser as-is (when already upright); everything else is re-encoded to JPEG.
BROWSER_NATIVE = {"JPEG": ".jpg", "MPO": ".jpg", "PNG": ".png"}

try:  # pragma: no cover - depends on optional package
    from pillow_heif import register_heif_opener

    register_heif_opener()
    HEIF_SUPPORTED = True
except ImportError:  # pragma: no cover
    HEIF_SUPPORTED = False
MAX_PIXELS = 100_000_000
THUMB_SIZE = 320
NEAR_DUP_HAMMING = 4

PILImage.MAX_IMAGE_PIXELS = MAX_PIXELS


@dataclass
class UploadResult:
    file_name: str
    status: str  # "created" | "duplicate" | "error"
    image_id: str | None = None
    detail: str = ""
    near_duplicate_of: str | None = None


def _exif_meta(img: PILImage.Image) -> dict:
    meta: dict = {}
    try:
        exif = img.getexif()
    except Exception:  # pragma: no cover - corrupt EXIF
        return meta
    tags = {ExifTags.TAGS.get(k, k): v for k, v in exif.items()}
    for src, dst in (("DateTime", "captured_at"), ("Make", "camera_make"), ("Model", "camera_model")):
        if src in tags:
            meta[dst] = str(tags[src]).strip("\x00 ")
    try:
        sub = exif.get_ifd(ExifTags.IFD.Exif)
        if ExifTags.Base.DateTimeOriginal in sub:
            meta["captured_at"] = str(sub[ExifTags.Base.DateTimeOriginal])
    except Exception:  # pragma: no cover
        pass
    return meta


def ingest_image(db: Session, project_id: str, file_name: str, data: bytes, meta: dict | None = None) -> UploadResult:
    sha = hashlib.sha256(data).hexdigest()
    existing = db.scalar(select(Image.id).where(Image.project_id == project_id, Image.sha256 == sha))
    if existing:
        return UploadResult(file_name, "duplicate", existing, "identical image already in project")

    try:
        img = PILImage.open(io.BytesIO(data))
        fmt = img.format
        img.load()
    except PILImage.DecompressionBombError:
        return UploadResult(file_name, "error", detail=f"image too large (over {MAX_PIXELS // 1_000_000} megapixels)")
    except (UnidentifiedImageError, OSError) as e:
        if file_name.lower().endswith((".heic", ".heif")) and not HEIF_SUPPORTED:
            return UploadResult(file_name, "error", detail="HEIC/HEIF needs the pillow-heif package (pip install pillow-heif)")
        return UploadResult(file_name, "error", detail=f"not a readable image ({type(e).__name__})")
    if fmt not in ALLOWED_FORMATS:
        return UploadResult(file_name, "error", detail=f"unsupported format {fmt}; use JPEG, PNG, WebP, HEIC, AVIF, TIFF or BMP")

    exif_meta = _exif_meta(img)
    orientation = img.getexif().get(0x0112, 1)
    upright = ImageOps.exif_transpose(img)
    if upright.mode not in ("RGB", "L"):
        upright = upright.convert("RGB")

    storage = get_storage()
    image = Image(id=new_id(), project_id=project_id, file_name=file_name, sha256=sha,
                  width=upright.width, height=upright.height)

    # Keep original bytes when they are already upright JPEG/PNG; otherwise store a normalised JPEG.
    if orientation == 1 and fmt in BROWSER_NATIVE:
        ext = BROWSER_NATIVE[fmt]
        storage.put_bytes(f"images/{project_id}/{image.id}{ext}", data)
    else:
        ext = ".jpg"
        buf = io.BytesIO()
        upright.convert("RGB").save(buf, "JPEG", quality=95)
        storage.put_bytes(f"images/{project_id}/{image.id}{ext}", buf.getvalue())
    image.storage_key = f"images/{project_id}/{image.id}{ext}"

    thumb = upright.convert("RGB")
    thumb.thumbnail((THUMB_SIZE, THUMB_SIZE))
    buf = io.BytesIO()
    thumb.save(buf, "JPEG", quality=80)
    image.thumb_key = f"thumbs/{project_id}/{image.id}.jpg"
    storage.put_bytes(image.thumb_key, buf.getvalue())

    ph = imagehash.phash(upright)
    image.phash = str(ph)
    image.near_duplicate_of = _find_near_duplicate(db, project_id, image.id, ph)
    image.meta = {**exif_meta, **(meta or {})}
    image.status = ImageStatus.PREPROCESSED.value
    db.add(image)
    return UploadResult(file_name, "created", image.id, near_duplicate_of=image.near_duplicate_of)


def _find_near_duplicate(db: Session, project_id: str, image_id: str, ph: imagehash.ImageHash) -> str | None:
    rows = db.execute(
        select(Image.id, Image.phash).where(Image.project_id == project_id, Image.id != image_id, Image.phash != "")
    )
    for other_id, other_hash in rows:
        if ph - imagehash.hex_to_hash(other_hash) <= NEAR_DUP_HAMMING:
            return other_id
    return None
