# Street Object Annotation Platform

A data annotation platform for **street-scene images**. A detection model automatically proposes **bounding boxes and category labels** for street objects (people, trees, stop signs, dogs, cars, bikes, …). Human annotators then **quickly review, correct, and approve** those proposals before the dataset is **exported** to standard formats (COCO, YOLO, Pascal VOC, CSV).

> **Status:** MVP and most of v1 are implemented (see [Implementation Status](#implementation-status)). The rest of this document is the design the code follows. Where the code deliberately differs from the design, that is noted.

## Quick Start

Requirements: Python ≥ 3.10, Node ≥ 18.

```bash
# 1. Backend + ML dependencies
pip install -e ".[ml,dev]"        # ml = Ultralytics/PyTorch. Skip it and use ANNOTATOR_DETECTOR=mock to try the UI without ML.
#    Intel Macs: PyTorch stops at 2.2.x, which needs: pip install "numpy<2" "opencv-python<4.11"

# 2. Build the web UI (served by the API server from frontend/dist)
cd frontend && npm install && npm run build && cd ..

# 3. Run
uvicorn backend.app.main:app --port 8000
# open http://localhost:8000 and sign in as admin / admin
# (set ANNOTATOR_ADMIN_PASSWORD before the first start to choose another password)
```

Then: **create a project → drop street images onto "Add images" → wait for pre-labeling → Start annotating.**
YOLO weights (`yolo11n.pt`, ~5 MB) download into `data/models/` on first use.

**UI development:** run `npm run dev` in `frontend/` (Vite on :5173, proxies `/api` to :8000; if the backend runs on another port, use e.g. `API_PORT=8001 npm run dev`).
**Port 8000 busy?** Start the server with another port, e.g. `uvicorn backend.app.main:app --port 8001`.
**Tests:** `pytest` (backend + ML, uses the mock detector) · `cd frontend && npm run typecheck`.
**Users:** add users on the Projects page (as admin), or with `python -m backend.app.cli create-user alice secret --role annotator`.

### Configuration (environment variables)

| Variable | Default | Meaning |
|----------|---------|---------|
| `ANNOTATOR_DATA_DIR` | `./data` | Database, images, thumbnails, exports, model weights |
| `ANNOTATOR_DATABASE_URL` | SQLite in data dir | e.g. `postgresql+psycopg://user:pw@host/db` (`pip install -e ".[postgres]"`) |
| `ANNOTATOR_DETECTOR` | `yolo` | Default detector for new projects: `yolo`, `yolo_world`, `ensemble`, `mock` |
| `ANNOTATOR_YOLO_WEIGHTS` | `yolo11n.pt` | Any Ultralytics YOLO/RT-DETR weights (name or path), e.g. a fine-tuned model |
| `ANNOTATOR_YOLO_WORLD_WEIGHTS` | `yolov8s-worldv2.pt` | Open-vocabulary model, for classes like tree / pole / traffic_sign |
| `ANNOTATOR_INFERENCE_IMGSZ` | `640` | Inference size. COCO-pretrained models do best at 640; use 1280 only with high-res fine-tuned weights |
| `ANNOTATOR_DEVICE` | auto | `cpu`, `mps`, `0` (CUDA). Auto picks CUDA, then MPS (if it supports NMS), then CPU |
| `ANNOTATOR_LEASE_MINUTES` | `10` | Work-queue lease length (renewed automatically while the editor is open) |
| `ANNOTATOR_ADMIN_PASSWORD` | `admin` | Password of the `admin` user created on first start |
| `ANNOTATOR_SECRET_KEY` | generated | Signs auth tokens and image URLs. Stored in `data/.secret_key` if not set |

The interactive API docs are at `http://localhost:8000/docs`.

---

## Table of Contents

1. [Goals & Non-Goals](#1-goals--non-goals)
2. [Users & Roles](#2-users--roles)
3. [End-to-End Workflow](#3-end-to-end-workflow)
4. [System Architecture](#4-system-architecture)
5. [Label Taxonomy](#5-label-taxonomy)
6. [Auto-Annotation (Pre-labeling)](#6-auto-annotation-pre-labeling)
7. [Human Review & Editing UI](#7-human-review--editing-ui)
8. [Data Model](#8-data-model)
9. [API Design](#9-api-design)
10. [Export Formats](#10-export-formats)
11. [Quality Control](#11-quality-control)
12. [Active Learning Loop](#12-active-learning-loop)
13. [Non-Functional Requirements](#13-non-functional-requirements)
14. [Tech Stack](#14-tech-stack)
15. [Project Layout](#15-project-layout)
16. [Roadmap](#16-roadmap) · [Implementation Status](#implementation-status)
17. [Open Questions](#17-open-questions)

---

## 1. Goals & Non-Goals

### Goals
- **Automate the first pass**: every uploaded image gets model-generated bounding boxes + category labels + confidence scores, with no human effort.
- **Make review fast**: an annotator should be able to confirm a correctly pre-labeled image in **≤ 3 seconds** and fix a typical error in **≤ 10 seconds**, mostly from the keyboard.
- **Keep humans in control**: nothing is exported until a human has reviewed (or a configured policy has auto-accepted) the annotation.
- **Produce clean, standard exports** that drop straight into common training pipelines.
- **Improve over time**: corrected labels feed back into model fine-tuning so pre-labels get better.

### Non-Goals (v1)
- Instance/semantic segmentation masks, polygons, keypoints (possible v2).
- Video / temporal tracking across frames.
- 3D / LiDAR annotation.
- A public crowdsourcing marketplace.

---

## 2. Users & Roles

| Role | Responsibilities |
|------|------------------|
| **Admin** | Manage users, projects, taxonomy, model versions, storage. |
| **Project Manager** | Create projects, upload datasets, configure auto-label thresholds, assign batches, run exports, monitor quality metrics. |
| **Annotator** | Review pre-labeled images; accept, edit, add, or delete boxes; flag ambiguous images. |
| **Reviewer (QA)** | Audit a sample of annotator output; approve or send back with comments. |

---

## 3. End-to-End Workflow

```
 ┌──────────┐   ┌──────────────┐   ┌──────────────┐   ┌──────────────┐   ┌──────────┐   ┌────────┐
 │  Upload  │──▶│ Preprocess   │──▶│ Auto-label   │──▶│ Human review │──▶│ QA audit │──▶│ Export │
 │  images  │   │ (dedupe,     │   │ (detector +  │   │ (accept/edit │   │ (sampled)│   │ COCO / │
 │          │   │  resize,     │   │  confidence) │   │  /add/delete)│   │          │   │ YOLO / │
 └──────────┘   │  EXIF, blur) │   └──────────────┘   └──────┬───────┘   └────┬─────┘   │ VOC    │
                └──────────────┘                             │  rejected      │         └────────┘
                                                             ◀────────────────┘
                     corrected labels ──▶ training set ──▶ fine-tune model ──▶ new model version
```

### Image lifecycle states

```
UPLOADED → PREPROCESSED → PRELABELED → IN_REVIEW → REVIEWED → (QA_APPROVED | QA_REJECTED → IN_REVIEW) → EXPORTED
                                  └──▶ AUTO_ACCEPTED (optional, high-confidence policy)
Any state ──▶ FLAGGED (ambiguous / bad image / privacy issue) ──▶ SKIPPED or back to IN_REVIEW
```

---

## 4. System Architecture

```
                         ┌─────────────────────────────────────────┐
                         │           Web Annotation UI             │
                         │  (React + Canvas/Konva, keyboard-first) │
                         └───────────────┬─────────────────────────┘
                                         │ REST / WebSocket
                         ┌───────────────▼─────────────────────────┐
                         │              API Server                 │
                         │  (FastAPI) auth, projects, tasks,       │
                         │  annotations, locking, export jobs      │
                         └──┬──────────────┬────────────────┬──────┘
                            │              │                │
                ┌───────────▼───┐  ┌───────▼───────┐  ┌─────▼──────────────┐
                │  PostgreSQL   │  │  Job Queue    │  │  Object Storage    │
                │ (metadata,    │  │ (Redis +      │  │ (S3 / MinIO):      │
                │  annotations, │  │  Celery/RQ)   │  │  raw images,       │
                │  audit log)   │  └───────┬───────┘  │  thumbnails,       │
                └───────────────┘          │          │  exports, models   │
                                           │          └────────────────────┘
                     ┌─────────────────────┼──────────────────────┐
                     │                     │                      │
             ┌───────▼───────┐    ┌────────▼────────┐    ┌────────▼────────┐
             │ Preprocess    │    │ Inference       │    │ Export worker   │
             │ worker        │    │ worker (GPU)    │    │ (COCO/YOLO/VOC) │
             │ dedupe, thumb,│    │ detector +      │    └─────────────────┘
             │ face/plate    │    │ optional        │
             │ blur          │    │ zero-shot model │
             └───────────────┘    └─────────────────┘
```

### Components

| Component | Responsibility |
|-----------|----------------|
| **Web UI** | Image queue, canvas editor, shortcuts, project dashboards, export page. |
| **API Server** | Stateless REST API; auth (JWT/OIDC); task assignment and locking; annotation CRUD with versioning. |
| **Preprocess worker** | Validate format, strip/normalize EXIF orientation, perceptual-hash dedupe, generate thumbnails, optional face/license-plate blurring for privacy. |
| **Inference worker** | Runs the detector on GPU in batches; writes proposed boxes with `source=model`, `model_version`, and `confidence`. |
| **Export worker** | Builds export files from approved annotations; snapshots dataset versions. |
| **PostgreSQL** | Source of truth for projects, images, annotations, history. |
| **Object storage** | Images, thumbnails, model weights, export archives. |
| **Queue** | Decouples long-running jobs (inference, export) from the API. |

---

## 5. Label Taxonomy

Taxonomy is **configurable per project**. Default street-scene taxonomy (aligned with COCO where possible to reuse pretrained weights):

| ID | Category | Super-category | COCO equivalent | Notes |
|----|----------|----------------|-----------------|-------|
| 1 | `person` | human | person | Pedestrians, people standing/sitting. |
| 2 | `rider` | human | — (person on bike) | Person riding a bicycle/motorcycle. |
| 3 | `car` | vehicle | car | Sedans, SUVs, vans. |
| 4 | `truck` | vehicle | truck | |
| 5 | `bus` | vehicle | bus | |
| 6 | `motorcycle` | vehicle | motorcycle | |
| 7 | `bicycle` | vehicle | bicycle | Parked or ridden. |
| 8 | `dog` | animal | dog | |
| 9 | `cat` | animal | cat | |
| 10 | `tree` | vegetation | — | Not in COCO → needs open-vocabulary model or fine-tuning. |
| 11 | `stop_sign` | traffic_control | stop sign | |
| 12 | `traffic_light` | traffic_control | traffic light | |
| 13 | `traffic_sign` | traffic_control | — | Other signs. |
| 14 | `fire_hydrant` | street_furniture | fire hydrant | |
| 15 | `bench` | street_furniture | bench | |
| 16 | `pole` | street_furniture | — | |

### Per-box attributes (optional, configurable)
- `occluded`: none / partial / heavy
- `truncated`: boolean (object cut off by image edge)
- `crowd`: boolean (group of objects in one box, COCO `iscrowd`)
- `difficult`: boolean (too small/blurry; excluded from some evals)

### Labeling guidelines (summary)
- Box must be **tight** around the visible extent of the object.
- Minimum box size: **10×10 px** (smaller → ignore or mark `difficult`).
- Label occluded objects by their **visible** region.
- Reflections, posters, and billboards depicting objects are **not** labeled.
- A full guideline doc with visual examples lives in `docs/guidelines.md` and is shown in the UI help panel.

---

## 6. Auto-Annotation (Pre-labeling)

### 6.1 Models

A pluggable `Detector` interface lets projects choose or combine models:

| Model | Use | Pros | Cons |
|-------|-----|------|------|
| **YOLO (v8/v11) / RT-DETR**, COCO-pretrained, fine-tuned on street data | Default closed-set detector | Fast, accurate on COCO classes | Misses non-COCO classes (tree, pole) |
| **Open-vocabulary detector** (Grounding DINO / OWL-ViT / YOLO-World) | Classes not in COCO; new taxonomies with zero training data | Text-prompted, flexible | Slower, lower precision |
| **Ensemble** | Run both, merge with class-aware NMS / Weighted Box Fusion | Best recall | Most compute |

```python
class Detector(Protocol):
    name: str
    version: str
    def predict(self, images: list[Image], classes: list[str]) -> list[list[Detection]]: ...

@dataclass
class Detection:
    bbox_xyxy: tuple[float, float, float, float]  # absolute pixels
    category: str
    confidence: float
```

### 6.2 Pipeline
1. Batch images (e.g., 16–32 per GPU batch).
2. Run detector(s) at a **low** threshold (e.g., 0.15) to maximize recall.
3. Map model class names → project taxonomy (configurable mapping table; unmapped classes dropped).
4. Merge ensemble outputs with **Weighted Box Fusion**; apply per-class NMS (IoU 0.5).
5. Store every proposal with `confidence`, `model_version`, `source=model`.
6. Compute an **image-level uncertainty score** (e.g., mean of `1 - |2·conf − 1|` across boxes, plus count of boxes in the 0.3–0.6 band) used for prioritization.

### 6.3 Confidence banding (drives the UI)

| Band | Default range | Display | Default action |
|------|---------------|---------|----------------|
| **High** | ≥ 0.70 | Solid box | Pre-accepted; annotator just glances |
| **Medium** | 0.40 – 0.70 | Dashed box, highlighted | Needs explicit confirm |
| **Low** | 0.15 – 0.40 | Hidden by default, toggle with `H` | Shown as "suggestions" |

Thresholds are **per-class** and tunable per project (e.g., stop signs are usually high-precision; trees lower).

### 6.4 Optional auto-accept policy
For mature models, a PM can enable: *"Auto-accept images where every box is High band and no box is in the Medium band."* A random **5–10 % of auto-accepted images still go to QA** to monitor drift.

---

## 7. Human Review & Editing UI

The UI is optimized for **speed of verification**, not drawing from scratch.

### 7.1 Layout

```
┌──────────────────────────────────────────────────────────────────────────────┐
│ Project: SF Streets ▾   Batch 12  ·  143 / 500  ·  ⏱ 4.2 s/img avg     [?] │
├───────────────┬──────────────────────────────────────────────┬───────────────┤
│ QUEUE         │                                              │ OBJECTS (7)   │
│ ▣ img_0142 ✓  │                                              │ ● person  .94 │
│ ▣ img_0143 ●  │      ┌─────┐                                 │ ● person  .91 │
│ ▢ img_0144    │      │ car │      ┌──┐                       │ ● car     .88 │
│ ▢ img_0145    │      │ .88 │      │🛑│ stop_sign .97         │ ◌ dog     .52 │
│ ▢ img_0146    │      └─────┘      └──┘                       │ ● bicycle .77 │
│               │   ┌──┐  ┌──┐                                 │ ● tree    .71 │
│ Filters:      │   │p │  │p │   ┌ ─ ┐                         │ ◌ tree    .45 │
│ ☑ medium conf │   └──┘  └──┘   dog .52                       │               │
│ ☐ flagged     │                └ ─ ┘                         │ Attributes:   │
│ Sort: uncert. │                                              │ occluded ▾    │
├───────────────┴──────────────────────────────────────────────┴───────────────┤
│ [Space] Accept all & next  [B] new box  [S]kip  [F]lag      Tab · 1-9 · D · H │
└──────────────────────────────────────────────────────────────────────────────┘
```

### 7.2 Core interactions
- **Accept all & next** (`Space` / `Enter`): marks every visible box accepted, saves, loads the next image (next image is **prefetched**).
- **Confirm one box** (`A`): accepts the selected box and jumps to the next one needing review.
- **Cycle boxes** (`Tab` / `Shift+Tab`): jumps between boxes, Medium-band boxes first.
- **Change class** (`1`–`9` or type-ahead `C`): applies to the selected box.
- **Adjust box**: drag handles; arrow keys nudge 1 px (`Shift` = 10 px). Snap-to-edge assist optional.
- **Draw new box** (`B`, then click-drag): class defaults to last-used. *(Planned: a **"click-to-box"** assist, SAM-style point prompt → tight box.)*
- **Resize from the keyboard** (`Alt` + arrows): moves the right/bottom edge.
- **Delete box** (`D` / `Backspace`).
- **Toggle low-confidence suggestions** (`H`); click a suggestion to promote it.
- **Hide all boxes** (hold `` ` ``) to see the raw image.
- **Zoom/pan**: scroll wheel, `Z` to zoom to selected box.
- **Undo/redo** (`Ctrl+Z` / `Ctrl+Shift+Z`), full per-image history.
- **Flag image** (`F`) with reason: ambiguous, poor quality, privacy, wrong project.
- **Skip** (`S`): releases the image back to the queue; it won't come back in the same session.
- **Class picker** (`C`): type-ahead search over all classes.
- **Help** (`?`): shortcut sheet, box-style legend and labeling guidelines.
- **Bulk mode** (grid view, *planned*): show 12–24 thumbnails with boxes; select many and accept in one click — ideal for High-confidence batches.

### 7.3 Visual design
- Color per class (colorblind-safe palette), label chip shows class + confidence.
- Solid stroke = accepted/high, dashed = needs review, dotted ghost = low suggestion.
- Edited boxes show a small ✎ marker so QA can focus on human changes.

### 7.4 Task assignment & concurrency
- **Batch assignment:** in the **Team** tab an admin or manager gives an annotator N images (most uncertain or oldest first), or hand-picks images in the **Images** tab. They can also create a new annotator and hand them a first batch in one step. Assigned images are reserved: the queue never gives them to anyone else. QA rejections are reassigned to the annotator who made them.
- **Queue mode** (per project): *Shared queue*, where annotators get their assigned images first and then any unassigned image, or *Assigned only*, where annotators only see what was assigned to them (useful for trial batches with new annotators). Managers always work from the pool.
- Images are served from a **work queue** ordered by priority (uncertainty, then upload time).
- When an annotator opens an image it is **leased** (e.g., 10 min, auto-renewed while active) so two people never edit the same image.
- Autosave on every change (debounced 500 ms) with optimistic concurrency (`version` field) to prevent lost writes.

---

## 8. Data Model

Core PostgreSQL tables (simplified):

```sql
CREATE TABLE project (
  id            UUID PRIMARY KEY,
  name          TEXT NOT NULL,
  taxonomy_id   UUID REFERENCES taxonomy(id),
  settings      JSONB,          -- thresholds, auto-accept policy, model config
  created_at    TIMESTAMPTZ DEFAULT now()
);

CREATE TABLE taxonomy_category (
  id            SERIAL PRIMARY KEY,
  taxonomy_id   UUID,
  name          TEXT NOT NULL,   -- 'stop_sign'
  supercategory TEXT,
  color         TEXT,
  hotkey        SMALLINT,
  attributes    JSONB            -- allowed per-box attributes
);

CREATE TABLE image (
  id            UUID PRIMARY KEY,
  project_id    UUID REFERENCES project(id),
  storage_key   TEXT NOT NULL,
  width         INT, height INT,
  sha256        TEXT, phash BIGINT,
  status        TEXT NOT NULL,   -- UPLOADED | PRELABELED | IN_REVIEW | REVIEWED | ...
  uncertainty   REAL,
  assignee_id   UUID, lease_expires_at TIMESTAMPTZ,
  metadata      JSONB,           -- capture time, GPS, camera, weather...
  version       INT DEFAULT 0
);

CREATE TABLE annotation (
  id            UUID PRIMARY KEY,
  image_id      UUID REFERENCES image(id),
  category_id   INT REFERENCES taxonomy_category(id),
  x REAL, y REAL, w REAL, h REAL, -- absolute pixels, top-left origin
  confidence    REAL,            -- NULL for human-drawn
  source        TEXT,            -- 'model' | 'human' | 'model_edited'
  model_version TEXT,
  status        TEXT,            -- 'proposed' | 'accepted' | 'rejected'
  attributes    JSONB,           -- occluded, truncated, crowd, difficult
  created_by    UUID, updated_by UUID,
  updated_at    TIMESTAMPTZ
);

CREATE TABLE annotation_event (   -- append-only audit trail
  id            BIGSERIAL PRIMARY KEY,
  annotation_id UUID, image_id UUID, user_id UUID,
  action        TEXT,            -- create | move | resize | relabel | delete | accept
  before        JSONB, after JSONB,
  at            TIMESTAMPTZ DEFAULT now()
);

CREATE TABLE dataset_version (    -- immutable export snapshot
  id            UUID PRIMARY KEY,
  project_id    UUID,
  name          TEXT,            -- 'v1.3'
  filter        JSONB,           -- which images/statuses were included
  stats         JSONB,
  created_at    TIMESTAMPTZ DEFAULT now()
);
```

Keeping rejected model proposals (`status='rejected'`) and the event log lets us measure model precision/recall against human ground truth and train on hard negatives.

---

## 9. API Design

REST, JSON, versioned under `/api/v1`.

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/projects` | Create project (taxonomy, thresholds, model). |
| `POST` | `/projects/{id}/images` | Get pre-signed upload URLs / register uploaded images. |
| `POST` | `/projects/{id}/prelabel` | Enqueue auto-labeling for images (all or filtered). |
| `GET`  | `/projects/{id}/tasks/next` | Lease the next image for the current annotator (their assigned images first). |
| `GET`  | `/projects/{id}/assignments` | Per-user assigned / remaining / done, and the size of the unassigned pool. |
| `POST` | `/projects/{id}/assignments` | Assign `count` images from the queue (most uncertain or oldest first), or specific `image_ids`, to a user. |
| `POST` | `/projects/{id}/assignments/release` | Return a user's unfinished (or specific) images to the shared pool. |
| `GET`  | `/images/{id}` | Image metadata + annotations. |
| `PUT`  | `/images/{id}/annotations` | Replace annotation set (with `If-Match: version`). |
| `PATCH`| `/annotations/{id}` | Edit a single box. |
| `POST` | `/images/{id}/submit` | Mark reviewed; releases lease. |
| `POST` | `/images/{id}/flag` | Flag with reason. |
| `POST` | `/projects/{id}/qa/sample` | Create a QA batch. |
| `POST` | `/projects/{id}/exports` | Start export job (format, filters, split). |
| `GET`  | `/exports/{id}` | Export job status + download URL. |
| `GET`  | `/projects/{id}/metrics` | Throughput, agreement, model precision/recall. |

Example annotation payload:

```json
{
  "image_id": "7f3c...",
  "version": 4,
  "annotations": [
    {
      "id": "a1",
      "category": "stop_sign",
      "bbox": [812.0, 233.5, 64.0, 66.0],
      "confidence": 0.97,
      "source": "model",
      "status": "accepted",
      "attributes": { "occluded": "none", "truncated": false }
    },
    {
      "id": "a2",
      "category": "dog",
      "bbox": [402.0, 610.0, 88.0, 70.0],
      "confidence": null,
      "source": "human",
      "status": "accepted",
      "attributes": { "occluded": "partial" }
    }
  ]
}
```

---

## 10. Export Formats

Exports only include images in an approved state (`REVIEWED`, `QA_APPROVED`, or `AUTO_ACCEPTED`, configurable) and only `accepted` annotations.

| Format | Output | Notes |
|--------|--------|-------|
| **COCO JSON** | `annotations.json` (+ images) | `bbox = [x, y, w, h]` absolute px; categories, `iscrowd`, attributes in `extra`. |
| **YOLO TXT** | one `.txt` per image + `data.yaml` | `class_id cx cy w h`, normalized 0–1. |
| **Pascal VOC XML** | one `.xml` per image | `xmin ymin xmax ymax`, `difficult`, `truncated`. |
| **CSV** | `annotations.csv` | `image,category,x,y,w,h,confidence,source,annotator` — handy for analysis. |

Export options:
- **Train/val/test split** (e.g., 80/10/10), stratified by class, deterministic via seed; optional group-by location/sequence to avoid leakage between near-duplicate frames.
- **Include images** or labels-only.
- **Category subset / remapping** at export time.
- **Dataset versioning**: every export creates an immutable `dataset_version` with a manifest (image hashes, annotation counts, taxonomy, model versions used) so training runs are reproducible.

Example COCO snippet:

```json
{
  "images": [{ "id": 1, "file_name": "img_0142.jpg", "width": 1920, "height": 1080 }],
  "categories": [{ "id": 11, "name": "stop_sign", "supercategory": "traffic_control" }],
  "annotations": [{
    "id": 1, "image_id": 1, "category_id": 11,
    "bbox": [812.0, 233.5, 64.0, 66.0], "area": 4224.0, "iscrowd": 0
  }]
}
```

---

## 11. Quality Control

- **Gold-standard images**: a hidden set of expertly labeled images is mixed into annotator queues (~2–5 %). Scores (mAP / IoU-matched F1 vs. gold) are tracked per annotator.
- **Consensus / overlap**: optionally route a % of images to 2 annotators; compute inter-annotator agreement (box IoU ≥ 0.5 + class match). Disagreements go to a reviewer.
- **QA sampling**: reviewers audit a random sample per annotator per batch; reject → back to queue with comments pinned to boxes.
- **Automatic sanity checks** on submit: zero-area/out-of-bounds boxes, duplicate boxes (IoU > 0.9, same class), boxes below min size, missing required attributes.
- **Speed anomaly detection**: flag annotators who "accept all" far faster than peers with lower gold scores.
- **Metrics dashboard**: throughput (img/hr), avg review time, edit rate per class, model precision/recall vs. human labels, QA rejection rate.

---

## 12. Active Learning Loop

1. Human-approved annotations accumulate in a dataset version.
2. Periodically (e.g., every N = 2,000 new approved images) a training job fine-tunes the detector.
3. New model is evaluated on a fixed held-out set; promoted only if mAP improves and no class regresses beyond tolerance.
4. Remaining unreviewed images are **re-prelabeled** with the new model.
5. Queue prioritizes images with highest **uncertainty** or rare classes (e.g., `dog`, `stop_sign`) to maximize value per human second.

The **edit rate** (share of model boxes humans changed) is the key north-star metric: it should drop over time.

---

## 13. Non-Functional Requirements

| Area | Target |
|------|--------|
| **UI latency** | Next image displayed < 300 ms (prefetch + thumbnails/tiles); box edits render at 60 fps. |
| **Inference throughput** | ≥ 20 img/s per GPU for the default detector at 640 px (measured: ~4 img/s on a laptop CPU with `yolo11n`). |
| **Scale** | 10M images, 200M boxes per deployment; horizontal scaling of API and workers. |
| **Durability** | Autosave; no annotation loss on browser crash; DB backups + point-in-time recovery. |
| **Security** | SSO/OIDC, RBAC per project, pre-signed short-lived storage URLs, audit log of every change. |
| **Privacy** | Optional automatic face & license-plate blurring before images reach annotators; configurable retention; GDPR deletion support. |
| **Accessibility** | Full keyboard operation, colorblind-safe palette, adjustable box stroke width. |
| **Observability** | Structured logs, Prometheus metrics, tracing on API and workers. |

---

## 14. Tech Stack

| Layer | Choice |
|-------|--------|
| Frontend | React + TypeScript, Konva.js (canvas), Zustand (state), TanStack Query |
| Backend API | Python, FastAPI, SQLAlchemy, Pydantic |
| Workers | Celery (or RQ) with Redis |
| ML | PyTorch, Ultralytics YOLO / RT-DETR, Grounding DINO or YOLO-World (open-vocab), SAM (click-to-box), ONNX Runtime / TensorRT for serving |
| Database | PostgreSQL 16 |
| Storage | S3-compatible (AWS S3 / MinIO for local dev) |
| Auth | OIDC (Keycloak / Auth0) |
| Deployment | Docker Compose (dev), Kubernetes + GPU node pool (prod) |
| CI | GitHub Actions: lint, tests, image build |

---

## 15. Project Layout

```
object-annotation/
├── README.md
├── pyproject.toml
├── configs/taxonomy/street_default.yaml   # default classes, colors, hotkeys, detector aliases/prompts
├── backend/
│   ├── app/
│   │   ├── main.py            # FastAPI app; serves the built UI from frontend/dist
│   │   ├── config.py · db.py · models.py · schemas.py · security.py · storage.py · deps.py · cli.py
│   │   ├── api/               # auth.py, projects.py (upload, prelabel, jobs, metrics, QA sampling, exports), images.py (queue, annotations, submit, flag, QA)
│   │   ├── services/          # preprocess, prelabel, annotations (save/sanity/submit), queue (leases, QA), export, metrics, jobs, taxonomy
│   │   └── exporters/         # COCO / YOLO / VOC / CSV writers + stratified, group-aware split
│   └── tests/                 # end-to-end API workflow + unit tests
├── ml/
│   ├── types.py               # Detection
│   ├── fusion.py              # IoU, class-aware NMS, Weighted Box Fusion
│   ├── detectors/             # Detector protocol, YOLO/RT-DETR, YOLO-World, ensemble, mock, registry
│   └── tests/
└── frontend/                  # React + TypeScript + Konva (Vite)
    └── src/
        ├── pages/             # Login, Projects, ProjectDetail (overview, images, export, settings), Annotate (review + QA)
        ├── components/        # AnnotationCanvas, ClassPicker, HelpOverlay, Toasts
        ├── editorStore.ts     # annotation state, edit semantics, undo/redo (zustand)
        └── api.ts · types.ts
```

---

## 16. Roadmap

| Phase | Scope |
|-------|-------|
| **MVP** | Upload, YOLO pre-labeling (COCO classes), single-image review editor with shortcuts, COCO + YOLO export, basic auth. |
| **v1** | Open-vocab detector for non-COCO classes (tree, pole), confidence bands, task leasing, QA sampling, VOC/CSV export, dataset versioning, metrics dashboard. |
| **v1.5** | Bulk grid review, click-to-box (SAM), auto-accept policy, gold-standard scoring, privacy blurring. |
| **v2** | Active-learning retraining loop, consensus labeling, polygon/segmentation masks, video sequences with tracking. |

---

## Implementation Status

| Area | Status |
|------|--------|
| Upload, EXIF orientation fix, exact + near-duplicate detection (pHash), thumbnails | ✅ |
| Pre-labeling: YOLO / RT-DETR, YOLO-World (open-vocab), ensemble with Weighted Box Fusion, class mapping, rider heuristic | ✅ |
| Confidence bands (per-class overrides), uncertainty-ordered queue, auto-accept policy with QA sampling | ✅ |
| Review editor: keyboard-first, prefetch of the next image, autosave, optimistic concurrency, undo/redo, attributes, flagging | ✅ |
| Work-queue leases (atomic claim, heartbeat renewal), reopen from session history | ✅ |
| Batch assignment to annotators (count- or hand-picked), assigned-only queue mode, rework routed to the original annotator | ✅ |
| Sanity checks (zero-area, too small, duplicates, unconfirmed boxes), audit log | ✅ |
| QA sampling, reviewer approve/reject with comment, rework loop | ✅ |
| Export: COCO, YOLO, Pascal VOC, CSV; stratified group-aware split; immutable dataset versions with manifest | ✅ |
| Metrics: throughput, review time, edit rate, model precision/recall, per class, per annotator, QA rate | ✅ |
| Roles: admin / manager / annotator / reviewer; signed short-lived image URLs | ✅ (all projects visible to all users; per-project RBAC not yet) |
| Bulk grid review, click-to-box (SAM), gold-standard scoring, consensus labeling, privacy blurring | ⏳ planned |
| Active-learning retraining loop | ⏳ planned (re-pre-labeling with new weights is available: "Re-label unreviewed") |

**Deliberate simplifications versus the design** (each sits behind an interface, so it can be swapped later):
- **Jobs:** in-process thread pools with job state in the `job` table, instead of Celery + Redis. Inference runs on one worker, so GPU work is serialised.
- **Storage:** local filesystem (`LocalStorage`) instead of S3/MinIO. Images are served through HMAC-signed, short-lived URLs.
- **Database:** SQLite by default. PostgreSQL works via `ANNOTATOR_DATABASE_URL`.
- **Auth:** username/password with signed bearer tokens instead of OIDC.
- **Taxonomy:** each project owns its own copy of the categories (`category.project_id`), rather than a shared `taxonomy` table.
- **Export state:** exporting does not move images to an `EXPORTED` state; `image.last_exported_at` is set instead, so the same images can go into several dataset versions.
- **Schema changes:** new columns are added to existing databases automatically at startup (`db._add_missing_columns`). Alembic would be needed for renames or type changes.
- **Upload:** direct multipart upload to the API instead of pre-signed upload URLs.

---

## 17. Open Questions

- Expected dataset size and annotator headcount (drives GPU and DB sizing)?
- Is `tree` a box per tree, or per tree cluster (use `crowd`)?
- Should parked vs. moving vehicles / riders be distinguished as attributes?
- On-prem requirement for privacy, or is cloud storage acceptable?
- Which export format is primary for the downstream training team?
