"""Dataset exporters (README §10). Each writer adds files to an open zip archive."""
from __future__ import annotations

import csv
import io
import json
import zipfile
from dataclasses import dataclass, field
from xml.etree import ElementTree as ET

FORMATS = ("coco", "yolo", "voc", "csv")


@dataclass
class ExCategory:
    export_id: int  # stable id (COCO category_id)
    name: str
    supercategory: str


@dataclass
class ExAnnotation:
    id: str
    category: str
    bbox: tuple[float, float, float, float]  # x, y, w, h absolute px
    confidence: float | None
    source: str
    annotator: str
    attributes: dict = field(default_factory=dict)


@dataclass
class ExImage:
    id: str
    file_name: str  # unique name inside the export
    width: int
    height: int
    split: str
    annotations: list[ExAnnotation]
    storage_path: str | None = None  # source file for include_images


def _split_dir(img: ExImage) -> str:
    return img.split or "train"


# ---------------------------------------------------------------- COCO
def write_coco(zf: zipfile.ZipFile, images: list[ExImage], categories: list[ExCategory], info: dict) -> None:
    cat_id = {c.name: c.export_id for c in categories}
    splits = sorted({_split_dir(i) for i in images})
    ann_counter = 0
    for split in splits:
        coco = {
            "info": info,
            "licenses": [],
            "categories": [{"id": c.export_id, "name": c.name, "supercategory": c.supercategory} for c in categories],
            "images": [],
            "annotations": [],
        }
        for n, img in enumerate((i for i in images if _split_dir(i) == split), start=1):
            coco["images"].append({"id": n, "file_name": img.file_name, "width": img.width, "height": img.height,
                                   "extra": {"platform_id": img.id}})
            for a in img.annotations:
                ann_counter += 1
                x, y, w, h = a.bbox
                attrs = a.attributes or {}
                coco["annotations"].append({
                    "id": ann_counter,
                    "image_id": n,
                    "category_id": cat_id[a.category],
                    "bbox": [round(x, 2), round(y, 2), round(w, 2), round(h, 2)],
                    "area": round(w * h, 2),
                    "iscrowd": 1 if attrs.get("crowd") else 0,
                    "extra": {k: v for k, v in attrs.items() if k != "crowd"} | {"source": a.source},
                })
        zf.writestr(f"annotations/instances_{split}.json", json.dumps(coco, indent=1))


# ---------------------------------------------------------------- YOLO
def write_yolo(zf: zipfile.ZipFile, images: list[ExImage], categories: list[ExCategory], info: dict) -> None:
    # YOLO needs contiguous 0-based ids.
    idx = {c.name: i for i, c in enumerate(categories)}
    splits = sorted({_split_dir(i) for i in images})
    for img in images:
        lines = []
        for a in img.annotations:
            x, y, w, h = a.bbox
            cx, cy = (x + w / 2) / img.width, (y + h / 2) / img.height
            lines.append(f"{idx[a.category]} {cx:.6f} {cy:.6f} {w / img.width:.6f} {h / img.height:.6f}")
        stem = img.file_name.rsplit(".", 1)[0]
        zf.writestr(f"labels/{_split_dir(img)}/{stem}.txt", "\n".join(lines) + ("\n" if lines else ""))
    yaml_lines = ["path: .", *[f"{s}: images/{s}" for s in splits], "names:"]
    yaml_lines += [f"  {i}: {c.name}" for i, c in enumerate(categories)]
    zf.writestr("data.yaml", "\n".join(yaml_lines) + "\n")


# ---------------------------------------------------------------- Pascal VOC
def write_voc(zf: zipfile.ZipFile, images: list[ExImage], categories: list[ExCategory], info: dict) -> None:
    for img in images:
        root = ET.Element("annotation")
        ET.SubElement(root, "folder").text = _split_dir(img)
        ET.SubElement(root, "filename").text = img.file_name
        size = ET.SubElement(root, "size")
        ET.SubElement(size, "width").text = str(img.width)
        ET.SubElement(size, "height").text = str(img.height)
        ET.SubElement(size, "depth").text = "3"
        ET.SubElement(root, "segmented").text = "0"
        for a in img.annotations:
            x, y, w, h = a.bbox
            attrs = a.attributes or {}
            obj = ET.SubElement(root, "object")
            ET.SubElement(obj, "name").text = a.category
            ET.SubElement(obj, "pose").text = "Unspecified"
            ET.SubElement(obj, "truncated").text = "1" if attrs.get("truncated") else "0"
            ET.SubElement(obj, "difficult").text = "1" if attrs.get("difficult") else "0"
            ET.SubElement(obj, "occluded").text = str(attrs.get("occluded", "none"))
            bb = ET.SubElement(obj, "bndbox")
            # VOC uses 1-based inclusive pixel coordinates.
            ET.SubElement(bb, "xmin").text = str(int(round(x)) + 1)
            ET.SubElement(bb, "ymin").text = str(int(round(y)) + 1)
            ET.SubElement(bb, "xmax").text = str(int(round(x + w)))
            ET.SubElement(bb, "ymax").text = str(int(round(y + h)))
        ET.indent(root)
        stem = img.file_name.rsplit(".", 1)[0]
        zf.writestr(f"Annotations/{stem}.xml", ET.tostring(root, encoding="unicode"))
    for split in sorted({_split_dir(i) for i in images}):
        names = [i.file_name.rsplit(".", 1)[0] for i in images if _split_dir(i) == split]
        zf.writestr(f"ImageSets/Main/{split}.txt", "\n".join(names) + "\n")


# ---------------------------------------------------------------- CSV
def write_csv(zf: zipfile.ZipFile, images: list[ExImage], categories: list[ExCategory], info: dict) -> None:
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["image", "split", "width", "height", "category", "x", "y", "w", "h", "confidence", "source",
                "annotator", "occluded", "truncated", "crowd", "difficult"])
    for img in images:
        for a in img.annotations:
            x, y, bw, bh = a.bbox
            attrs = a.attributes or {}
            w.writerow([img.file_name, _split_dir(img), img.width, img.height, a.category,
                        round(x, 2), round(y, 2), round(bw, 2), round(bh, 2),
                        "" if a.confidence is None else a.confidence, a.source, a.annotator,
                        attrs.get("occluded", ""), int(bool(attrs.get("truncated"))),
                        int(bool(attrs.get("crowd"))), int(bool(attrs.get("difficult")))])
    zf.writestr("annotations.csv", buf.getvalue())


WRITERS = {"coco": write_coco, "yolo": write_yolo, "voc": write_voc, "csv": write_csv}


def image_dir(fmt: str, img: ExImage) -> str:
    return "JPEGImages" if fmt == "voc" else f"images/{_split_dir(img)}"
