"""Phase 10D — Retrieve existing AutoScientist run metadata, download & inspect LoRA adapter."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
from typing import Any
import zipfile

from adaption import Adaption
from dotenv import load_dotenv
import zstandard as zstd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TARGET_DATASET_ID = "b8e77853-e39d-4f4f-8c38-4056b9a72620"
EXPECTED_BASE_MODEL = "google/gemma-3-4b-pt"
EXPECTED_MODEL_NAME = "adaption_gemma_3_4b_pt_echoes_autoscientist_fcd9a25e"

ADAPTION_DIR = PROJECT_ROOT / "models" / "trained" / "adaption"
ARCHIVE_PATH = ADAPTION_DIR / "adapter.tar.gz"
EXTRACT_DIR = ADAPTION_DIR / "extracted"
METADATA_PATH = PROJECT_ROOT / "reports" / "phase10d_adapter_metadata.json"


def _to_jsonable(val: Any) -> Any:
    if val is None or isinstance(val, (str, int, float, bool)):
        return val
    if hasattr(val, "model_dump"):
        return val.model_dump(mode="json")
    if isinstance(val, dict):
        return {str(k): _to_jsonable(v) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return [_to_jsonable(v) for v in val]
    return str(val)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def safe_extract_archive(archive_path: Path, dest_dir: Path) -> tuple[str, list[dict[str, Any]]]:
    """Safely extract tar/gzip/zstd/zip archive validating all member paths against traversal."""
    dest_resolved = dest_dir.resolve()
    dest_resolved.mkdir(parents=True, exist_ok=True)
    extracted_files: list[dict[str, Any]] = []

    magic = archive_path.open("rb").read(4)

    def _validate_and_extract_tar(tf: tarfile.TarFile) -> None:
        members = tf.getmembers()
        for member in members:
            target_path = (dest_resolved / member.name).resolve()
            if not str(target_path).startswith(str(dest_resolved) + os.sep) and target_path != dest_resolved:
                raise RuntimeError(f"Unsafe archive member path blocked: {member.name}")
            if member.issym() or member.islnk():
                raise RuntimeError(f"Unsafe symlink/hardlink blocked in archive: {member.name}")
        tf.extractall(dest_resolved, members=members)

    if magic == b"\x28\xb5\x2f\xfd":
        detected_format = "tar.zst (Zstandard)"
        dctx = zstd.ZstdDecompressor()
        temp_tar = dest_resolved.parent / "_tmp_extracted_adapter.tar"
        try:
            with archive_path.open("rb") as src_f, temp_tar.open("wb") as tar_f:
                dctx.copy_stream(src_f, tar_f)
            with tarfile.open(temp_tar, "r:") as tf:
                _validate_and_extract_tar(tf)
        finally:
            if temp_tar.exists():
                temp_tar.unlink()
    elif zipfile.is_zipfile(archive_path):
        detected_format = "zip"
        with zipfile.ZipFile(archive_path) as zf:
            for info in zf.infolist():
                target_path = (dest_resolved / info.filename).resolve()
                if not str(target_path).startswith(str(dest_resolved) + os.sep) and target_path != dest_resolved:
                    raise RuntimeError(f"Unsafe zip member blocked: {info.filename}")
            zf.extractall(dest_resolved)
    else:
        detected_format = "tar.gz/compressed"
        with tarfile.open(archive_path, "r:*") as tf:
            _validate_and_extract_tar(tf)

    for p in sorted(dest_resolved.rglob("*")):
        if p.is_file():
            extracted_files.append(
                {
                    "relative_path": str(p.relative_to(dest_resolved)).replace("\\", "/"),
                    "size_bytes": p.stat().st_size,
                    "sha256": _sha256_file(p),
                }
            )
    return detected_format, extracted_files


def main() -> None:
    root_env = PROJECT_ROOT / ".env"
    if root_env.is_file():
        load_dotenv(root_env, override=True)
    if not os.getenv("ADAPTION_API_KEY"):
        fe_env = PROJECT_ROOT / "frontend" / ".env"
        if fe_env.is_file():
            load_dotenv(fe_env, override=False)
    if not (os.getenv("ADAPTION_API_KEY") or "").strip():
        raise RuntimeError("ADAPTION_API_KEY missing in environment / .env")

    client = Adaption()

    # 1. Retrieve existing run matching dataset_id & model (no new training!)
    runs_page = client.autoscientist.list(dataset_id=TARGET_DATASET_ID)
    runs = getattr(runs_page, "runs", getattr(runs_page, "data", [])) or []
    matched_run = None
    for r in runs:
        if getattr(r, "dataset_id", None) == TARGET_DATASET_ID and getattr(r, "model", None) == EXPECTED_BASE_MODEL:
            matched_run = r
            break
    if matched_run is None:
        raise RuntimeError(f"No AutoScientist run found for dataset_id={TARGET_DATASET_ID}")

    run_details = client.autoscientist.get(matched_run.id)
    run_dict = _to_jsonable(run_details)

    if str(run_details.status).lower() != "succeeded" or not bool(run_details.download_available):
        raise RuntimeError(
            f"Run {run_details.id} is not downloadable (status={run_details.status}, download_available={run_details.download_available})"
        )

    # 2. Check hosted models & existing inference stacks (strictly read-only!)
    hosted_models_pg = client.models.list()
    hosted_model_ids = [
        getattr(m, "id", "") for m in (getattr(hosted_models_pg, "data", []) or [])
    ]
    stacks_pg = client.stacks.list()
    existing_stacks = _to_jsonable(getattr(stacks_pg, "data", []) or [])

    # 3. Download trained adapter archive cleanly without re-downloading if already saved
    ADAPTION_DIR.mkdir(parents=True, exist_ok=True)
    downloaded_fresh = False
    if not ARCHIVE_PATH.is_file() or ARCHIVE_PATH.stat().st_size == 0:
        with client.autoscientist.with_streaming_response.download(run_details.id) as resp:
            resp.stream_to_file(ARCHIVE_PATH)
        downloaded_fresh = True

    archive_bytes = ARCHIVE_PATH.stat().st_size
    archive_sha256 = _sha256_file(ARCHIVE_PATH)

    # 4. Safely extract and inspect contents
    archive_format, extracted_files = safe_extract_archive(ARCHIVE_PATH, EXTRACT_DIR)

    adapter_cfg = None
    cfg_matches = list(EXTRACT_DIR.rglob("adapter_config.json"))
    if cfg_matches:
        adapter_cfg = json.loads(cfg_matches[0].read_text(encoding="utf-8"))

    # Check Git exclusion of downloaded model weights
    git_ignored = False
    try:
        chk = subprocess.run(
            ["git", "check-ignore", "-q", str(ARCHIVE_PATH.relative_to(PROJECT_ROOT))],
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            timeout=5,
        )
        git_ignored = chk.returncode == 0
    except (OSError, subprocess.SubprocessError):
        git_ignored = False

    summary = {
        "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
        "training_run": run_dict,
        "expected_model_name": EXPECTED_MODEL_NAME,
        "hosted_inference_investigation": {
            "hosted_platform_models": hosted_model_ids,
            "custom_adapter_in_hosted_models_list": EXPECTED_MODEL_NAME in hosted_model_ids,
            "existing_stacks_count": len(existing_stacks),
            "existing_stacks": existing_stacks,
            "adaption_ai_inference_connected": False,
        },
        "artifact": {
            "archive_path": str(ARCHIVE_PATH.relative_to(PROJECT_ROOT)).replace("\\", "/"),
            "archive_format": archive_format,
            "downloaded_fresh": downloaded_fresh,
            "archive_size_bytes": archive_bytes,
            "archive_size_mb": round(archive_bytes / (1024 * 1024), 3),
            "archive_sha256": archive_sha256,
            "extract_dir": str(EXTRACT_DIR.relative_to(PROJECT_ROOT)).replace("\\", "/"),
            "extracted_file_count": len(extracted_files),
            "extracted_files": extracted_files,
            "adapter_config": adapter_cfg,
            "git_ignored": git_ignored,
        },
    }

    METADATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    METADATA_PATH.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
