"""LILA BC Caltech Camera Traps selective acquisition and annotation validation."""

from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
import hashlib
import json
from pathlib import Path
import shutil
import time
from typing import Any
import zipfile

import imagehash
import numpy as np
import pandas as pd
from PIL import Image
import requests
from tqdm import tqdm

CALTECH_BBOX_URL = "https://storage.googleapis.com/public-datasets-lila/caltechcameratraps/labels/caltech_bboxes_20200316.json"
CALTECH_IMAGES_ZIP_URL = "https://storage.googleapis.com/public-datasets-lila/caltechcameratraps/labels/caltech_camera_traps.json.zip"
CALTECH_IMAGE_BASE_URLS = (
    "https://storage.googleapis.com/public-datasets-lila/caltech-unzipped/cct_images/",
    "https://lilawildlife.blob.core.windows.net/lila-wildlife/caltech-unzipped/cct_images/",
)
CALTECH_LICENCE = "Community Data License Agreement - Permissive - Version 1.0"
EXCLUDED_HUMAN_LABELS = frozenset({"human", "person", "people"})


def _compute_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def ensure_caltech_metadata(meta_dir: Path) -> tuple[Path, Path]:
    """Download Caltech Camera Traps COCO JSON metadata if not already cached locally."""
    meta_dir.mkdir(parents=True, exist_ok=True)
    bbox_json = meta_dir / "caltech_bboxes_20200316.json"
    img_zip = meta_dir / "caltech_camera_traps.json.zip"
    img_json = meta_dir / "caltech_images_20210113.json"

    if not bbox_json.is_file():
        r = requests.get(CALTECH_BBOX_URL, timeout=90)
        r.raise_for_status()
        bbox_json.write_bytes(r.content)

    if not img_json.is_file():
        if not img_zip.is_file():
            r = requests.get(CALTECH_IMAGES_ZIP_URL, timeout=90)
            r.raise_for_status()
            img_zip.write_bytes(r.content)
        with zipfile.ZipFile(img_zip, "r") as zf:
            for member in zf.namelist():
                if member.endswith(".json"):
                    with zf.open(member) as src, img_json.open("wb") as dst:
                        shutil.copyfileobj(src, dst)
                    break

    return bbox_json, img_json


def _parse_hour(date_captured: Any) -> int | None:
    if not date_captured:
        return None
    try:
        return datetime.strptime(str(date_captured).strip(), "%Y-%m-%d %H:%M:%S").hour
    except ValueError:
        return None


def _is_edge_or_small_bbox(bbox: list[float], img_w: int, img_h: int) -> bool:
    if img_w <= 0 or img_h <= 0 or len(bbox) < 4:
        return False
    x, y, w, h = [float(v) for v in bbox[:4]]
    area_ratio = (w * h) / float(img_w * img_h)
    touches_edge = x <= 5.0 or y <= 5.0 or (x + w) >= (img_w - 5.0) or (y + h) >= (img_h - 5.0)
    return area_ratio < 0.025 or touches_edge


def build_caltech_sampling_plan(
    bbox_json_path: Path,
    images_json_path: Path,
    per_bucket_target: int = 60,
) -> pd.DataFrame:
    """Select ~300 diverse camera-trap frames across 5 evaluation buckets without sequence duplicates."""
    bdata = json.loads(bbox_json_path.read_text(encoding="utf-8"))
    idata = json.loads(images_json_path.read_text(encoding="utf-8"))

    b_cat_map = {int(c["id"]): str(c["name"]).lower() for c in bdata.get("categories", [])}
    i_cat_map = {int(c["id"]): str(c["name"]).lower() for c in idata.get("categories", [])}

    boxes_by_img: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for ann in bdata.get("annotations", []):
        boxes_by_img[str(ann["image_id"])].append(ann)

    # Candidate pools by scenario
    pools: dict[str, list[dict[str, Any]]] = {
        "SINGLE_ANIMAL": [],
        "MULTI_ANIMAL": [],
        "EMPTY_FRAME": [],
        "LOW_LIGHT_OR_IR": [],
        "PARTIAL_OR_DIFFICULT": [],
    }

    for img in bdata.get("images", []):
        img_id = str(img["id"])
        anns = boxes_by_img.get(img_id, [])
        cats = [b_cat_map.get(int(a["category_id"]), "unknown") for a in anns]
        if any(c in EXCLUDED_HUMAN_LABELS for c in cats):
            continue
        animal_anns = [a for a, c in zip(anns, cats) if c != "empty"]
        animal_cats = [b_cat_map.get(int(a["category_id"]), "unknown") for a in animal_anns]
        if not animal_anns:
            continue

        w = int(img.get("width") or 0)
        h = int(img.get("height") or 0)
        hour = _parse_hour(img.get("date_captured"))
        is_night = hour is not None and (hour >= 20 or hour <= 5)
        has_partial_or_small = any(_is_edge_or_small_bbox(a.get("bbox", []), w, h) for a in animal_anns)

        base_rec = {
            "image_id": img_id,
            "file_name": str(img["file_name"]),
            "location": str(img.get("location") or ""),
            "seq_id": str(img.get("seq_id") or img_id),
            "date_captured": str(img.get("date_captured") or ""),
            "rights_holder": str(img.get("rights_holder") or ""),
            "width_meta": w,
            "height_meta": h,
            "categories": ",".join(sorted(set(animal_cats))),
            "bbox_count": len(animal_anns),
            "bboxes_json": json.dumps([a.get("bbox", []) for a in animal_anns]),
        }

        if len(animal_anns) >= 2:
            pools["MULTI_ANIMAL"].append(
                {
                    **base_rec,
                    "scenario_bucket": "MULTI_ANIMAL",
                    "annotation_type": "ground_truth_bbox",
                    "annotation_confidence": "verified_ground_truth",
                }
            )
        elif is_night:
            pools["LOW_LIGHT_OR_IR"].append(
                {
                    **base_rec,
                    "scenario_bucket": "LOW_LIGHT_OR_IR",
                    "annotation_type": "heuristic_night_timestamp_plus_gt_bbox",
                    "annotation_confidence": "estimated_night_condition",
                }
            )
        elif has_partial_or_small:
            pools["PARTIAL_OR_DIFFICULT"].append(
                {
                    **base_rec,
                    "scenario_bucket": "PARTIAL_OR_DIFFICULT",
                    "annotation_type": "estimated_small_or_edge_bbox",
                    "annotation_confidence": "estimated_partial_visibility",
                }
            )
        else:
            # Prefer bird category first inside single-animal pool, then diverse wildlife
            pools["SINGLE_ANIMAL"].append(
                {
                    **base_rec,
                    "scenario_bucket": "SINGLE_ANIMAL",
                    "annotation_type": "ground_truth_bbox",
                    "annotation_confidence": "verified_ground_truth",
                }
            )

    # Empty frames from caltech_images_20210113.json
    img_ann_map = {str(a["image_id"]): i_cat_map.get(int(a["category_id"]), "") for a in idata.get("annotations", [])}
    for img in idata.get("images", []):
        img_id = str(img["id"])
        if img_ann_map.get(img_id) != "empty":
            continue
        pools["EMPTY_FRAME"].append(
            {
                "image_id": img_id,
                "file_name": str(img["file_name"]),
                "location": str(img.get("location") or ""),
                "seq_id": str(img.get("seq_id") or img_id),
                "date_captured": str(img.get("date_captured") or ""),
                "rights_holder": str(img.get("rights_holder") or ""),
                "width_meta": int(img.get("width") or 0),
                "height_meta": int(img.get("height") or 0),
                "categories": "empty",
                "bbox_count": 0,
                "bboxes_json": "[]",
                "scenario_bucket": "EMPTY_FRAME",
                "annotation_type": "ground_truth_empty",
                "annotation_confidence": "verified_ground_truth",
            }
        )

    # Sample up to per_bucket_target from each pool with max 1 frame per seq_id and location diversity
    selected: list[dict[str, Any]] = []
    used_seq: set[str] = set()
    used_img: set[str] = set()

    for bucket, items in pools.items():
        # Prioritize 'bird' inside SINGLE_ANIMAL and MULTI_ANIMAL while keeping diversity
        if bucket in {"SINGLE_ANIMAL", "MULTI_ANIMAL"}:
            items.sort(key=lambda r: ("bird" not in r["categories"], r["location"], r["image_id"]))
        else:
            items.sort(key=lambda r: (r["location"], r["image_id"]))

        # Round-robin across locations so images come from many camera traps
        by_loc: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for it in items:
            by_loc[it["location"]].append(it)
        loc_keys = sorted(by_loc.keys())
        loc_pos = {loc: 0 for loc in loc_keys}

        taken = 0
        while taken < per_bucket_target:
            progressed = False
            for loc in loc_keys:
                if taken >= per_bucket_target:
                    break
                lst = by_loc[loc]
                while loc_pos[loc] < len(lst):
                    cand = lst[loc_pos[loc]]
                    loc_pos[loc] += 1
                    if cand["image_id"] in used_img or cand["seq_id"] in used_seq:
                        continue
                    used_img.add(cand["image_id"])
                    used_seq.add(cand["seq_id"])
                    selected.append(cand)
                    taken += 1
                    progressed = True
                    break
            if not progressed:
                break

    return pd.DataFrame(selected)


def validate_camera_trap_image(path: Path) -> dict[str, Any]:
    """Validate downloaded camera-trap image, compute hashes, and estimate luminance/sharpness."""
    if not path.is_file():
        return {"valid": False, "error": "file_missing"}
    size = path.stat().st_size
    if size <= 0:
        return {"valid": False, "error": "zero_byte_file", "file_size_bytes": 0}
    try:
        with Image.open(path) as img:
            img.load()
            width, height = img.size
            fmt = str(img.format or "").upper()
            phash = str(imagehash.phash(img))
            gray = np.asarray(img.convert("L"), dtype=np.float32)
            mean_luma = float(gray.mean())
            rgb = np.asarray(img.convert("RGB"), dtype=np.int16)
            max_channel_diff = float(np.max(np.abs(rgb[:, :, 0] - rgb[:, :, 1])))
            is_grayscale_ir = max_channel_diff <= 8.0
        return {
            "valid": True,
            "error": "",
            "width": int(width),
            "height": int(height),
            "image_format": fmt,
            "file_size_bytes": size,
            "sha256": _compute_sha256(path),
            "phash": phash,
            "estimated_mean_luminance": round(mean_luma, 2),
            "estimated_grayscale_ir": is_grayscale_ir,
        }
    except Exception as exc:
        return {"valid": False, "error": f"decode_error:{type(exc).__name__}:{exc}", "file_size_bytes": size}


def acquire_caltech_camera_traps(
    plan_df: pd.DataFrame,
    out_dir: Path,
    project_root: Path,
    max_workers: int = 6,
) -> pd.DataFrame:
    """Download and validate selected Caltech Camera Traps images with resumption support."""
    out_dir.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.headers.setdefault("User-Agent", "ECHOES-Phase3B/0.3b")

    def _download_one(row: dict[str, Any]) -> dict[str, Any]:
        bucket = str(row["scenario_bucket"]).lower()
        img_id = str(row["image_id"])
        fn = str(row["file_name"])
        ext = Path(fn).suffix or ".jpg"
        dest = out_dir / bucket / f"{img_id}{ext}"
        dest.parent.mkdir(parents=True, exist_ok=True)

        if dest.is_file() and dest.stat().st_size > 0:
            check = validate_camera_trap_image(dest)
            if check["valid"]:
                return {
                    **row,
                    "dataset_source": "LILA-CaltechCameraTraps",
                    "licence": CALTECH_LICENCE,
                    "source_url": CALTECH_IMAGE_BASE_URLS[0] + fn,
                    "local_path": dest.relative_to(project_root).as_posix(),
                    "width": check["width"],
                    "height": check["height"],
                    "file_size_bytes": check["file_size_bytes"],
                    "sha256": check["sha256"],
                    "phash": check["phash"],
                    "estimated_mean_luminance": check["estimated_mean_luminance"],
                    "estimated_grayscale_ir": check["estimated_grayscale_ir"],
                    "validation_status": "VALID",
                    "download_status": "SKIPPED_EXISTING_VALID",
                    "error_message": "",
                }

        tmp = dest.with_suffix(dest.suffix + ".part")
        last_err = ""
        used_url = ""
        for base_url in CALTECH_IMAGE_BASE_URLS:
            url = base_url + fn
            for attempt in range(3):
                try:
                    with session.get(url, stream=True, timeout=25) as resp:
                        resp.raise_for_status()
                        with tmp.open("wb") as handle:
                            for chunk in resp.iter_content(chunk_size=32768):
                                if chunk:
                                    handle.write(chunk)
                    check = validate_camera_trap_image(tmp)
                    if check["valid"]:
                        tmp.replace(dest)
                        used_url = url
                        return {
                            **row,
                            "dataset_source": "LILA-CaltechCameraTraps",
                            "licence": CALTECH_LICENCE,
                            "source_url": used_url,
                            "local_path": dest.relative_to(project_root).as_posix(),
                            "width": check["width"],
                            "height": check["height"],
                            "file_size_bytes": check["file_size_bytes"],
                            "sha256": check["sha256"],
                            "phash": check["phash"],
                            "estimated_mean_luminance": check["estimated_mean_luminance"],
                            "estimated_grayscale_ir": check["estimated_grayscale_ir"],
                            "validation_status": "VALID",
                            "download_status": "DOWNLOADED",
                            "error_message": "",
                        }
                    last_err = str(check["error"])
                    tmp.unlink(missing_ok=True)
                except requests.RequestException as exc:
                    last_err = f"{type(exc).__name__}:{exc}"
                    tmp.unlink(missing_ok=True)
                    time.sleep(1.0 * (attempt + 1))

        return {
            **row,
            "dataset_source": "LILA-CaltechCameraTraps",
            "licence": CALTECH_LICENCE,
            "source_url": CALTECH_IMAGE_BASE_URLS[0] + fn,
            "local_path": "",
            "width": None,
            "height": None,
            "file_size_bytes": 0,
            "sha256": "",
            "phash": "",
            "estimated_mean_luminance": None,
            "estimated_grayscale_ir": None,
            "validation_status": "FAILED",
            "download_status": "FAILED",
            "error_message": last_err[:300],
        }

    records: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [pool.submit(_download_one, r) for r in plan_df.to_dict(orient="records")]
        for fut in tqdm(as_completed(futures), total=len(futures), desc="Camera-trap images"):
            records.append(fut.result())

    return pd.DataFrame(records).sort_values(
        by=["scenario_bucket", "image_id"]
    ).reset_index(drop=True)
