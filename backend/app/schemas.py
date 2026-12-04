"""Pydantic request/response schemas."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator


class LoginIn(BaseModel):
    username: str
    password: str


USERNAME_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9._-]{1,63}$"


class UserIn(BaseModel):
    """A user created by an organization's admin. Each organization has exactly one admin."""

    username: str = Field(pattern=USERNAME_PATTERN)
    password: str = Field(min_length=8, max_length=200)
    role: Literal["annotator", "reviewer"] = "annotator"
    email: str = Field(default="", max_length=254)


class RegisterIn(BaseModel):
    org_name: str = Field(min_length=2, max_length=120)
    email: str = Field(min_length=3, max_length=254)
    admin_name: str = Field(pattern=USERNAME_PATTERN)
    password: str = Field(min_length=10, max_length=200)


class CategoryIn(BaseModel):
    name: str = Field(pattern=r"^[a-z0-9_]+$", max_length=64)
    supercategory: str = ""
    color: str = "#999999"
    hotkey: int | None = Field(default=None, ge=1, le=9)
    aliases: list[str] = []
    prompt: str = ""
    thresholds: dict[str, float] = {}


class ProjectIn(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    description: str = ""
    taxonomy: str = "street_default"
    categories: list[CategoryIn] | None = None  # overrides taxonomy file
    settings: dict = {}


class ProjectPatch(BaseModel):
    name: str | None = None
    description: str | None = None
    settings: dict | None = None


class AnnotationIn(BaseModel):
    id: str | None = None
    category_id: int
    bbox: list[float] = Field(min_length=4, max_length=4)  # [x, y, w, h] absolute pixels
    status: Literal["proposed", "accepted", "rejected"] = "accepted"
    attributes: dict = {}

    @field_validator("bbox")
    @classmethod
    def finite(cls, v: list[float]) -> list[float]:
        if any(x != x or abs(x) > 1e7 for x in v):  # NaN / absurd values
            raise ValueError("bbox values must be finite")
        return v


class AnnotationSetIn(BaseModel):
    version: int
    annotations: list[AnnotationIn]


class SubmitIn(BaseModel):
    version: int | None = None
    accept_all: bool = False


class FlagIn(BaseModel):
    reason: Literal["ambiguous", "poor_quality", "privacy", "wrong_project", "other"]
    note: str = ""


class UnflagIn(BaseModel):
    action: Literal["requeue", "skip"] = "requeue"


class PrelabelIn(BaseModel):
    image_ids: list[str] | None = None
    only_new: bool = True


class AssignIn(BaseModel):
    user: str  # username
    count: int | None = Field(default=None, ge=1, le=100_000)  # take N from the unassigned queue...
    image_ids: list[str] | None = Field(default=None, max_length=10_000)  # ...or these images
    order: Literal["uncertainty", "oldest"] = "uncertainty"
    reassign: bool = False  # with image_ids: also take images assigned to someone else


class ConsensusIn(BaseModel):
    users: list[str] = Field(min_length=2, max_length=5)  # usernames, labeled independently
    count: int | None = Field(default=None, ge=1, le=100_000)
    image_ids: list[str] | None = Field(default=None, max_length=10_000)
    order: Literal["uncertainty", "oldest"] = "uncertainty"


class SetAssignmentsIn(BaseModel):
    image_ids: list[str] = Field(min_length=1, max_length=10_000)
    users: list[str] = Field(default=[], max_length=5)  # [] = unassign, 1 = assign, 2-5 = independent labeling


class ConsensusCancelIn(BaseModel):
    user: str | None = None  # remove this annotator's unfinished consensus tasks
    image_ids: list[str] | None = None


class UnassignIn(BaseModel):
    user: str | None = None  # username; None = everyone
    image_ids: list[str] | None = None


class QASampleIn(BaseModel):
    rate: float = Field(default=0.1, gt=0, le=1)
    annotator: str | None = None  # username
    seed: int | None = None


class QADecisionIn(BaseModel):
    approve: bool
    comment: str = ""


class ExportIn(BaseModel):
    format: Literal["coco", "yolo", "voc", "csv"] = "coco"
    name: str | None = None
    statuses: list[str] | None = None
    include_images: bool = True
    split: dict[str, float] | None = None
    seed: int = 42
    group_by: str | None = None
    categories: list[str] | None = None
    remap: dict[str, str] = {}
    exclude_difficult: bool = False
