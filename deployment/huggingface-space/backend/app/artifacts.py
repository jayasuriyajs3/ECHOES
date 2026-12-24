"""Model & runtime artifact verification and pinned Hugging Face Hub bootstrap."""

from __future__ import annotations

import hashlib
import json
import logging
import os
from pathlib import Path
import shutil
from typing import Any

from backend.app.config import BackendSettings

LOGGER = logging.getLogger("echoes.backend.artifacts")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1 << 16):
            h.update(chunk)
    return h.hexdigest()


def ensure_and_verify_artifacts(settings: BackendSettings) -> dict[str, Any]:
    """Ensure required model & configuration artifacts exist locally and match SHA-256 checksums."""
    root = settings.project_root
    manifest_path = root / "models" / "artifact_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing required artifact manifest: {manifest_path}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    items = manifest.get("artifacts") or []

    # Optional cloud download from Hugging Face Hub with pinned revision if files are missing
    missing_before = [it for it in items if not (root / it["path"]).is_file()]
    downloaded: list[str] = []
    if missing_before and settings.hf_model_repo:
        from huggingface_hub import hf_hub_download

        LOGGER.info(
            "Downloading %d missing runtime artifact(s) from HF Hub repo=%s revision=%s",
            len(missing_before),
            settings.hf_model_repo,
            settings.hf_model_revision,
        )
        hf_token = os.getenv("HF_TOKEN") or None
        for it in missing_before:
            rel_path = it["path"]
            target = root / rel_path
            target.parent.mkdir(parents=True, exist_ok=True)
            cached = Path(
                hf_hub_download(
                    repo_id=settings.hf_model_repo,
                    filename=rel_path,
                    revision=settings.hf_model_revision,
                    token=hf_token,
                )
            )
            shutil.copy2(cached, target)
            downloaded.append(rel_path)

    verified: list[dict[str, Any]] = []
    missing_after: list[str] = []
    hash_mismatches: list[dict[str, str]] = []

    for it in items:
        rel_path = it["path"]
        target = root / rel_path
        if not target.is_file():
            missing_after.append(rel_path)
            continue
        actual_size = target.stat().st_size
        entry = {"path": rel_path, "role": it["role"], "size_bytes": actual_size, "hash_verified": False}
        if settings.verify_artifact_hashes and it.get("sha256"):
            actual_hash = _sha256_file(target)
            if actual_hash != it["sha256"]:
                hash_mismatches.append(
                    {"path": rel_path, "expected": it["sha256"], "actual": actual_hash}
                )
            else:
                entry["hash_verified"] = True
        verified.append(entry)

    status = "OK" if (not missing_after and not hash_mismatches) else "FAILED"
    report = {
        "status": status,
        "manifest_version": manifest.get("schema_version"),
        "verified_count": len(verified),
        "downloaded_from_hf": downloaded,
        "missing_artifacts": missing_after,
        "hash_mismatches": hash_mismatches,
        "artifacts": verified,
    }
    if status != "OK":
        raise RuntimeError(
            f"Artifact verification failed: missing={missing_after}, hash_mismatches={hash_mismatches}"
        )
    return report
