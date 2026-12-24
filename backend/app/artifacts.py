"""Model & runtime artifact verification and pinned Hugging Face Hub self-healing bootstrap."""

from __future__ import annotations

import hashlib
import json
import logging
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any

from backend.app.config import BackendSettings

LOGGER = logging.getLogger("echoes.backend.artifacts")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1 << 16):
            h.update(chunk)
    return h.hexdigest()


def _atomic_verified_download(
    *,
    repo_id: str,
    rel_path: str,
    revision: str,
    token: str | None,
    target: Path,
    expected_sha256: str | None,
    verify_hashes: bool,
) -> str:
    """Download from pinned HF revision into staging temp file, verify SHA-256, and replace atomically."""
    from huggingface_hub import hf_hub_download

    target.parent.mkdir(parents=True, exist_ok=True)
    cached = Path(
        hf_hub_download(
            repo_id=repo_id,
            filename=rel_path,
            revision=revision,
            token=token,
            force_download=True,
        )
    )

    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent))
    tmp_path = Path(tmp_name)
    try:
        os.close(fd)
        shutil.copyfile(cached, tmp_path)
        actual_hash = _sha256_file(tmp_path)
        if verify_hashes and expected_sha256 and actual_hash != expected_sha256:
            raise RuntimeError(
                f"Downloaded Hugging Face artifact failed SHA-256 check for {rel_path}: "
                f"expected={expected_sha256}, actual={actual_hash}"
            )
        os.replace(tmp_path, target)
        return actual_hash
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def ensure_and_verify_artifacts(settings: BackendSettings) -> dict[str, Any]:
    """Ensure all required artifacts exist, self-heal missing/mismatched files from pinned HF Hub, and verify SHA-256."""
    root = settings.project_root
    manifest_path = settings.resolved_artifact_manifest_path
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing required artifact manifest: {manifest_path}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    items = manifest.get("artifacts") or []

    # Identify BOTH missing files AND existing files whose SHA-256 differs from the trusted manifest
    to_fetch: list[tuple[dict[str, Any], str]] = []
    for it in items:
        rel_path = it["path"]
        target = root / rel_path
        expected = it.get("sha256")
        if not target.is_file():
            to_fetch.append((it, "missing"))
        elif settings.verify_artifact_hashes and expected:
            actual = _sha256_file(target)
            if actual != expected:
                to_fetch.append((it, "checksum_mismatch"))

    downloaded: list[str] = []
    replaced_mismatched: list[str] = []
    if to_fetch and settings.hf_model_repo:
        LOGGER.warning(
            "Recovering %d missing/mismatched runtime artifact(s) from pinned HF Hub repo=%s revision=%s",
            len(to_fetch),
            settings.hf_model_repo,
            settings.hf_model_revision,
        )
        hf_token = os.getenv("HF_TOKEN") or os.getenv("HF_READ_TOKEN") or None
        for it, reason in to_fetch:
            rel_path = it["path"]
            target = root / rel_path
            _atomic_verified_download(
                repo_id=settings.hf_model_repo,
                rel_path=rel_path,
                revision=settings.hf_model_revision,
                token=hf_token,
                target=target,
                expected_sha256=it.get("sha256"),
                verify_hashes=settings.verify_artifact_hashes,
            )
            downloaded.append(rel_path)
            if reason == "checksum_mismatch":
                replaced_mismatched.append(rel_path)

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
        "replaced_mismatched_from_hf": replaced_mismatched,
        "missing_artifacts": missing_after,
        "hash_mismatches": hash_mismatches,
        "artifacts": verified,
    }
    if status != "OK":
        raise RuntimeError(
            f"Artifact verification failed: missing={missing_after}, hash_mismatches={hash_mismatches}"
        )
    return report
