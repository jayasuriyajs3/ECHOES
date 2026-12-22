"""ESC-50 environmental noise acquisition, categorization, and validation."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
from typing import Any
import zipfile

import pandas as pd
import requests
from tqdm import tqdm

from echoes.ingestion.audio_downloader import validate_audio_file

ESC50_ARCHIVE_URL = "https://github.com/karolpiczak/ESC-50/archive/refs/heads/master.zip"
ESC50_REPO_URL = "https://github.com/karolpiczak/ESC-50"

NATURAL_ENVIRONMENTAL_CATEGORIES = frozenset(
    {
        "rain",
        "sea_waves",
        "crackling_fire",
        "wind",
        "pouring_water",
        "water_drops",
        "thunderstorm",
    }
)

ANTHROPOGENIC_CATEGORIES = frozenset(
    {
        "footsteps",
        "helicopter",
        "chainsaw",
        "siren",
        "car_horn",
        "engine",
        "train",
        "church_bells",
        "airplane",
        "fireworks",
        "hand_saw",
    }
)

NON_TARGET_BIOLOGICAL_CATEGORIES = frozenset(
    {
        "insects",
        "crickets",
        "frog",
        "dog",
        "cat",
        "pig",
        "cow",
        "sheep",
    }
)

BIRD_RELATED_CATEGORIES = frozenset(
    {
        "chirping_birds",
        "crow",
        "rooster",
        "hen",
    }
)


def categorize_esc50_sound(category: str) -> str:
    """Categorize an ESC-50 category into ECHOES noise/signal groups."""
    cat = str(category).strip().lower()
    if cat in NATURAL_ENVIRONMENTAL_CATEGORIES:
        return "NATURAL_ENVIRONMENTAL"
    if cat in ANTHROPOGENIC_CATEGORIES:
        return "ANTHROPOGENIC"
    if cat in NON_TARGET_BIOLOGICAL_CATEGORIES:
        return "NON_TARGET_BIOLOGICAL"
    if cat in BIRD_RELATED_CATEGORIES:
        return "BIRD_RELATED"
    return "OTHER"


def is_clean_non_bird_noise(echoes_category: str) -> bool:
    """Return True only for non-biological forest-relevant noise categories."""
    return echoes_category in {"NATURAL_ENVIRONMENTAL", "ANTHROPOGENIC"}


def download_esc50_archive(archive_path: Path, url: str = ESC50_ARCHIVE_URL) -> Path:
    """Stream the official ESC-50 GitHub archive if not already present."""
    if archive_path.is_file() and archive_path.stat().st_size > 100_000_000 and zipfile.is_zipfile(archive_path):
        return archive_path

    archive_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = archive_path.with_suffix(".zip.part")
    with requests.get(url, stream=True, timeout=60) as resp:
        resp.raise_for_status()
        total = int(resp.headers.get("Content-Length") or 0)
        with tmp_path.open("wb") as handle, tqdm(
            total=total if total > 0 else None,
            unit="B",
            unit_scale=True,
            desc="Downloading ESC-50 archive",
        ) as pbar:
            for chunk in resp.iter_content(chunk_size=1 << 16):
                if chunk:
                    handle.write(chunk)
                    pbar.update(len(chunk))
    tmp_path.replace(archive_path)
    return archive_path


def extract_esc50_archive(archive_path: Path, target_dir: Path) -> Path:
    """Extract ESC-50 audio, metadata, and license files preserving original layout."""
    target_dir.mkdir(parents=True, exist_ok=True)
    meta_csv = target_dir / "meta" / "esc50.csv"
    audio_dir = target_dir / "audio"
    if meta_csv.is_file() and audio_dir.is_dir() and len(list(audio_dir.glob("*.wav"))) >= 2000:
        return target_dir

    with zipfile.ZipFile(archive_path, "r") as zf:
        members = zf.namelist()
        for member in tqdm(members, desc="Extracting ESC-50"):
            if member.endswith("/"):
                continue
            parts = Path(member).parts
            if len(parts) < 2:
                continue
            rel_parts = parts[1:]  # strip top-level ESC-50-master/
            rel_path = Path(*rel_parts)
            if rel_parts[0] not in {"audio", "meta"} and rel_path.name not in {"LICENSE", "README.md"}:
                continue
            dest = target_dir / rel_path
            if dest.is_file() and dest.stat().st_size > 0:
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(member) as src, dest.open("wb") as dst:
                shutil.copyfileobj(src, dst)
    return target_dir


def build_esc50_manifest(
    esc50_root: Path,
    project_root: Path,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Validate all ESC-50 audio clips and build esc50_manifest.csv + summary."""
    meta_csv = esc50_root / "meta" / "esc50.csv"
    if not meta_csv.is_file():
        raise FileNotFoundError(f"Missing ESC-50 metadata: {meta_csv}")

    df = pd.read_csv(meta_csv)
    rows: list[dict[str, Any]] = []
    valid_count = 0
    invalid_count = 0

    for _, r in tqdm(df.iterrows(), total=len(df), desc="Validating ESC-50 WAVs"):
        filename = str(r["filename"]).strip()
        category = str(r["category"]).strip()
        echoes_cat = categorize_esc50_sound(category)
        aug_eligible = is_clean_non_bird_noise(echoes_cat)
        is_esc10 = bool(r.get("esc10", False))
        # Per official ESC-50 license: ESC-10 is CC BY 3.0; full ESC-50 is CC BY-NC 3.0
        licence = "CC BY 3.0 (ESC-10) / CC BY-NC 3.0 (ESC-50)" if is_esc10 else "CC BY-NC 3.0"

        wav_path = esc50_root / "audio" / filename
        check = validate_audio_file(wav_path)
        if check["valid"]:
            valid_count += 1
            val_status = "VALID"
        else:
            invalid_count += 1
            val_status = "INVALID"

        rel_path = wav_path.relative_to(project_root).as_posix()
        rows.append(
            {
                "filename": filename,
                "category": category,
                "target": int(r["target"]),
                "fold": int(r["fold"]),
                "esc10": is_esc10,
                "src_file": str(r["src_file"]),
                "take": str(r["take"]),
                "source_group_id": f"esc50_fold{int(r['fold'])}_src{r['src_file']}",
                "echoes_noise_group": echoes_cat,
                "is_biological": echoes_cat in {"NON_TARGET_BIOLOGICAL", "BIRD_RELATED"},
                "is_bird_related": echoes_cat == "BIRD_RELATED",
                "noise_augmentation_eligible": aug_eligible,
                "environmental_eval_eligible": echoes_cat in {
                    "NATURAL_ENVIRONMENTAL",
                    "ANTHROPOGENIC",
                    "NON_TARGET_BIOLOGICAL",
                },
                "licence": licence,
                "local_path": rel_path,
                "duration_sec": check.get("duration_sec"),
                "sample_rate": check.get("sample_rate"),
                "channels": check.get("channels"),
                "file_size_bytes": check.get("file_size_bytes", 0),
                "sha256": check.get("sha256", ""),
                "validation_status": val_status,
                "error_message": check.get("error", ""),
            }
        )

    manifest_df = pd.DataFrame(rows)
    group_counts = manifest_df["echoes_noise_group"].value_counts().to_dict()
    summary = {
        "source_url": ESC50_REPO_URL,
        "total_metadata_rows": int(len(manifest_df)),
        "validated_audio_count": valid_count,
        "invalid_audio_count": invalid_count,
        "unique_categories": int(manifest_df["category"].nunique()),
        "group_distribution": {str(k): int(v) for k, v in group_counts.items()},
        "clean_non_bird_augmentation_eligible": int(manifest_df["noise_augmentation_eligible"].sum()),
        "bird_related_excluded_count": int(manifest_df["is_bird_related"].sum()),
        "non_target_biological_count": int((manifest_df["echoes_noise_group"] == "NON_TARGET_BIOLOGICAL").sum()),
        "total_duration_hours": round(float(manifest_df["duration_sec"].fillna(0).sum()) / 3600.0, 4),
        "total_storage_mb": round(float(manifest_df["file_size_bytes"].fillna(0).sum()) / (1024**2), 2),
        "sha256_duplicates": int(manifest_df["sha256"].replace("", pd.NA).dropna().duplicated().sum()),
        "folds": sorted(manifest_df["fold"].unique().tolist()),
    }
    return manifest_df, summary
