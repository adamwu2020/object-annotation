"""SQLAlchemy ORM models. See README §8 (Data Model)."""
from __future__ import annotations

import uuid
from datetime import datetime, timezone
from enum import Enum

from sqlalchemy import (
    JSON,
    BigInteger,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship
from sqlalchemy.types import TypeDecorator

from .db import Base


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class UTCDateTime(TypeDecorator):
    """Timezone-aware UTC datetimes on every backend (SQLite drops tzinfo on the way back)."""

    impl = DateTime(timezone=True)
    cache_ok = True

    def process_bind_param(self, value, dialect):
        if value is not None and value.tzinfo is not None:
            value = value.astimezone(timezone.utc)
            if dialect.name == "sqlite":
                value = value.replace(tzinfo=None)
        return value

    def process_result_value(self, value, dialect):
        if value is not None and value.tzinfo is None:
            value = value.replace(tzinfo=timezone.utc)
        return value


def new_id() -> str:
    return uuid.uuid4().hex


class Role(str, Enum):
    ADMIN = "admin"
    MANAGER = "manager"
    ANNOTATOR = "annotator"
    REVIEWER = "reviewer"


class ImageStatus(str, Enum):
    UPLOADED = "UPLOADED"
    PREPROCESSED = "PREPROCESSED"
    PRELABELING = "PRELABELING"
    PRELABELED = "PRELABELED"
    IN_REVIEW = "IN_REVIEW"
    REVIEWED = "REVIEWED"
    AUTO_ACCEPTED = "AUTO_ACCEPTED"
    QA_APPROVED = "QA_APPROVED"
    QA_REJECTED = "QA_REJECTED"
    FLAGGED = "FLAGGED"
    SKIPPED = "SKIPPED"
    # Consensus labeling: several annotators label the image independently ...
    CONSENSUS = "CONSENSUS"
    # ... and they disagreed, so a reviewer settles the disputed boxes.
    ADJUDICATION = "ADJUDICATION"


# Images an annotator can be handed from the work queue.
REVIEWABLE_STATUSES = (ImageStatus.PRELABELED, ImageStatus.QA_REJECTED, ImageStatus.IN_REVIEW)
# Images whose annotations count as approved ground truth.
APPROVED_STATUSES = (ImageStatus.REVIEWED, ImageStatus.QA_APPROVED, ImageStatus.AUTO_ACCEPTED)


class AnnSource(str, Enum):
    MODEL = "model"
    HUMAN = "human"
    MODEL_EDITED = "model_edited"


class AnnStatus(str, Enum):
    PROPOSED = "proposed"
    ACCEPTED = "accepted"
    REJECTED = "rejected"


class TimestampMixin:
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), default=utcnow)


class Organization(TimestampMixin, Base):
    """A tenant. Users and projects belong to exactly one organization; nothing is shared across them."""

    __tablename__ = "organization"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    name: Mapped[str] = mapped_column(String(120))
    # Lower-cased, whitespace-collapsed name: organization names are unique ignoring case.
    name_key: Mapped[str] = mapped_column(String(120), unique=True)
    email: Mapped[str] = mapped_column(String(254), default="")


class User(TimestampMixin, Base):
    __tablename__ = "user"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    # Usernames are global (they are the sign-in name), but users only ever see their own organization.
    username: Mapped[str] = mapped_column(String(64), unique=True)
    org_id: Mapped[str | None] = mapped_column(String(32), nullable=True, index=True)
    email: Mapped[str] = mapped_column(String(254), default="")
    password_hash: Mapped[str] = mapped_column(String(256))
    role: Mapped[str] = mapped_column(String(16), default=Role.ANNOTATOR.value)
    active: Mapped[bool] = mapped_column(Boolean, default=True)


class Project(TimestampMixin, Base):
    __tablename__ = "project"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    name: Mapped[str] = mapped_column(String(200))
    org_id: Mapped[str | None] = mapped_column(String(32), nullable=True, index=True)
    description: Mapped[str] = mapped_column(Text, default="")
    settings: Mapped[dict] = mapped_column(JSON, default=dict)
    created_by: Mapped[str | None] = mapped_column(String(32), nullable=True)

    categories: Mapped[list[Category]] = relationship(
        back_populates="project", order_by="Category.id", cascade="all, delete-orphan"
    )


class Category(Base):
    """A taxonomy category. Each project owns its own (editable) copy of the taxonomy."""

    __tablename__ = "category"
    __table_args__ = (UniqueConstraint("project_id", "name"),)
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    project_id: Mapped[str] = mapped_column(ForeignKey("project.id", ondelete="CASCADE"))
    name: Mapped[str] = mapped_column(String(64))
    supercategory: Mapped[str] = mapped_column(String(64), default="")
    color: Mapped[str] = mapped_column(String(16), default="#999999")
    hotkey: Mapped[int | None] = mapped_column(Integer, nullable=True)
    # Detector class names that map onto this category (e.g. "stop sign" -> stop_sign).
    aliases: Mapped[list] = mapped_column(JSON, default=list)
    # Text prompt for open-vocabulary detectors (defaults to the name with spaces).
    prompt: Mapped[str] = mapped_column(String(200), default="")
    # Per-class confidence band overrides: {"high": 0.7, "medium": 0.4}
    thresholds: Mapped[dict] = mapped_column(JSON, default=dict)
    export_id: Mapped[int] = mapped_column(Integer, default=0)  # stable id used in exports

    project: Mapped[Project] = relationship(back_populates="categories")


class Image(TimestampMixin, Base):
    __tablename__ = "image"
    __table_args__ = (
        Index("ix_image_queue", "project_id", "status", "uncertainty"),
        UniqueConstraint("project_id", "sha256"),
    )
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    project_id: Mapped[str] = mapped_column(ForeignKey("project.id", ondelete="CASCADE"), index=True)
    storage_key: Mapped[str] = mapped_column(String(300))
    thumb_key: Mapped[str] = mapped_column(String(300), default="")
    file_name: Mapped[str] = mapped_column(String(300))
    width: Mapped[int] = mapped_column(Integer, default=0)
    height: Mapped[int] = mapped_column(Integer, default=0)
    sha256: Mapped[str] = mapped_column(String(64))
    phash: Mapped[str] = mapped_column(String(32), default="")
    near_duplicate_of: Mapped[str | None] = mapped_column(String(32), nullable=True)
    status: Mapped[str] = mapped_column(String(20), default=ImageStatus.UPLOADED.value, index=True)
    uncertainty: Mapped[float] = mapped_column(Float, default=0.0)
    model_version: Mapped[str] = mapped_column(String(200), default="")
    # Batch assignment by a manager: reserved for this annotator (None = shared pool).
    assigned_to: Mapped[str | None] = mapped_column(String(32), nullable=True, index=True)
    assigned_at: Mapped[datetime | None] = mapped_column(UTCDateTime(), nullable=True)
    # Work-queue lease
    assignee_id: Mapped[str | None] = mapped_column(String(32), nullable=True)
    lease_expires_at: Mapped[datetime | None] = mapped_column(UTCDateTime(), nullable=True)
    lease_started_at: Mapped[datetime | None] = mapped_column(UTCDateTime(), nullable=True)
    # Review outcome
    reviewed_by: Mapped[str | None] = mapped_column(String(32), nullable=True)
    reviewed_at: Mapped[datetime | None] = mapped_column(UTCDateTime(), nullable=True)
    review_seconds: Mapped[float | None] = mapped_column(Float, nullable=True)
    # QA
    qa_pending: Mapped[bool] = mapped_column(Boolean, default=False)
    qa_reviewer_id: Mapped[str | None] = mapped_column(String(32), nullable=True)
    qa_comment: Mapped[str] = mapped_column(Text, default="")
    # Flagging
    flag_reason: Mapped[str] = mapped_column(String(32), default="")
    flag_note: Mapped[str] = mapped_column(Text, default="")
    meta: Mapped[dict] = mapped_column(JSON, default=dict)  # capture time, GPS, camera, sequence, ...
    # Consensus labeling: share of merged boxes all annotators agreed on (None = not a consensus image).
    agreement: Mapped[float | None] = mapped_column(Float, nullable=True)
    version: Mapped[int] = mapped_column(Integer, default=0)
    last_exported_at: Mapped[datetime | None] = mapped_column(UTCDateTime(), nullable=True)

    # The image's own (final / ground-truth) annotation set. Per-annotator consensus copies live on
    # LabelTask and are excluded here, so export, metrics and pre-labeling never see them.
    annotations: Mapped[list[Annotation]] = relationship(
        primaryjoin="and_(Image.id == foreign(Annotation.image_id), Annotation.task_id.is_(None))",
        cascade="all, delete-orphan", order_by="Annotation.created_at", overlaps="image,annotations",
    )
    tasks: Mapped[list[LabelTask]] = relationship(
        back_populates="image", cascade="all, delete-orphan", order_by="LabelTask.created_at"
    )


class LabelTask(TimestampMixin, Base):
    """One annotator's independent labeling of an image (consensus labeling)."""

    __tablename__ = "label_task"
    __table_args__ = (UniqueConstraint("image_id", "user_id"),)
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    image_id: Mapped[str] = mapped_column(ForeignKey("image.id", ondelete="CASCADE"), index=True)
    user_id: Mapped[str] = mapped_column(String(32), index=True)
    status: Mapped[str] = mapped_column(String(16), default="todo")  # todo | in_progress | submitted
    version: Mapped[int] = mapped_column(Integer, default=0)
    started_at: Mapped[datetime | None] = mapped_column(UTCDateTime(), nullable=True)
    submitted_at: Mapped[datetime | None] = mapped_column(UTCDateTime(), nullable=True)
    review_seconds: Mapped[float | None] = mapped_column(Float, nullable=True)
    # Share of this annotator's boxes that ended up in the agreed result (set when the image is merged).
    agreement: Mapped[float | None] = mapped_column(Float, nullable=True)
    assigned_by: Mapped[str | None] = mapped_column(String(32), nullable=True)

    image: Mapped[Image] = relationship(back_populates="tasks")
    annotations: Mapped[list[Annotation]] = relationship(
        cascade="all, delete-orphan", order_by="Annotation.created_at", overlaps="annotations"
    )


class Annotation(TimestampMixin, Base):
    __tablename__ = "annotation"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    image_id: Mapped[str] = mapped_column(ForeignKey("image.id", ondelete="CASCADE"), index=True)
    # Set for an annotator's private copy during consensus labeling; None for the image's final set.
    task_id: Mapped[str | None] = mapped_column(ForeignKey("label_task.id", ondelete="CASCADE"), nullable=True, index=True)
    category_id: Mapped[int] = mapped_column(ForeignKey("category.id"))
    # Absolute pixels, top-left origin.
    x: Mapped[float] = mapped_column(Float)
    y: Mapped[float] = mapped_column(Float)
    w: Mapped[float] = mapped_column(Float)
    h: Mapped[float] = mapped_column(Float)
    confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    source: Mapped[str] = mapped_column(String(16), default=AnnSource.HUMAN.value)
    model_version: Mapped[str] = mapped_column(String(200), default="")
    status: Mapped[str] = mapped_column(String(16), default=AnnStatus.PROPOSED.value)
    attributes: Mapped[dict] = mapped_column(JSON, default=dict)
    # Snapshot of the model's original proposal, to measure edit rate.
    original: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    created_by: Mapped[str | None] = mapped_column(String(32), nullable=True)
    updated_by: Mapped[str | None] = mapped_column(String(32), nullable=True)
    updated_at: Mapped[datetime] = mapped_column(UTCDateTime(), default=utcnow, onupdate=utcnow)

    image: Mapped[Image] = relationship(overlaps="annotations")
    category: Mapped[Category] = relationship()


class AnnotationEvent(Base):
    """Append-only audit trail."""

    __tablename__ = "annotation_event"
    id: Mapped[int] = mapped_column(BigInteger().with_variant(Integer, "sqlite"), primary_key=True, autoincrement=True)
    image_id: Mapped[str] = mapped_column(String(32), index=True)
    annotation_id: Mapped[str | None] = mapped_column(String(32), nullable=True)
    user_id: Mapped[str | None] = mapped_column(String(32), nullable=True)
    action: Mapped[str] = mapped_column(String(32))
    before: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    after: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    at: Mapped[datetime] = mapped_column(UTCDateTime(), default=utcnow)


class DatasetVersion(TimestampMixin, Base):
    """Immutable export snapshot."""

    __tablename__ = "dataset_version"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    project_id: Mapped[str] = mapped_column(ForeignKey("project.id", ondelete="CASCADE"), index=True)
    name: Mapped[str] = mapped_column(String(100))
    format: Mapped[str] = mapped_column(String(16))
    options: Mapped[dict] = mapped_column(JSON, default=dict)
    stats: Mapped[dict] = mapped_column(JSON, default=dict)
    storage_key: Mapped[str] = mapped_column(String(300), default="")
    created_by: Mapped[str | None] = mapped_column(String(32), nullable=True)


class Job(TimestampMixin, Base):
    """Background job (pre-labeling, export)."""

    __tablename__ = "job"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    project_id: Mapped[str | None] = mapped_column(String(32), nullable=True, index=True)
    type: Mapped[str] = mapped_column(String(32))
    status: Mapped[str] = mapped_column(String(16), default="queued")  # queued|running|done|failed
    progress: Mapped[float] = mapped_column(Float, default=0.0)
    params: Mapped[dict] = mapped_column(JSON, default=dict)
    result: Mapped[dict] = mapped_column(JSON, default=dict)
    error: Mapped[str] = mapped_column(Text, default="")
    finished_at: Mapped[datetime | None] = mapped_column(UTCDateTime(), nullable=True)
