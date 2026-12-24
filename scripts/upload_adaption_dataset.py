"""Phase 10C — Direct validated dataset upload to Adaption AI via official Python SDK."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

from adaption import Adaption
from dotenv import load_dotenv
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from echoes.adaption.validator import REQUIRED_COMPLETION_KEYS, VALID_ASSESSMENTS

CSV_REL_PATH = Path("datasets/adaption/final/echoes_autoscientist.csv")
PROV_REL_PATH = Path("datasets/adaption/final/final_provenance.csv")
STATE_REL_PATH = Path("datasets/adaption/final/adaption_upload_state.json")
REPORT_REL_PATH = Path("reports/adaption_upload_status.json")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_env_git_exclusion(project_root: Path) -> dict[str, Any]:
    """Ensure .env files remain excluded from Git tracking."""
    gitignore_path = project_root / ".gitignore"
    has_rule = False
    if gitignore_path.is_file():
        lines = {l.strip() for l in gitignore_path.read_text(encoding="utf-8").splitlines()}
        has_rule = ".env" in lines

    git_ignored = False
    try:
        res = subprocess.run(
            ["git", "check-ignore", "-q", ".env"],
            cwd=str(project_root),
            capture_output=True,
            text=True,
            timeout=5,
        )
        git_ignored = res.returncode == 0
    except (OSError, subprocess.SubprocessError):
        git_ignored = has_rule

    if not has_rule:
        raise RuntimeError(".gitignore must explicitly exclude .env before loading API credentials.")
    return {"gitignore_has_env_rule": has_rule, "git_check_ignore_env": git_ignored}


def load_adaption_credentials(project_root: Path) -> str:
    """Securely load ADAPTION_API_KEY via python-dotenv without ever printing credentials."""
    root_env = project_root / ".env"
    if root_env.is_file():
        load_dotenv(root_env, override=False)
    if not os.getenv("ADAPTION_API_KEY"):
        fe_env = project_root / "frontend" / ".env"
        if fe_env.is_file():
            load_dotenv(fe_env, override=False)

    api_key = (os.getenv("ADAPTION_API_KEY") or "").strip()
    if not api_key:
        raise RuntimeError(
            "ADAPTION_API_KEY is missing or empty. Set it inside .env before running Phase 10C upload."
        )
    return api_key


def preflight_validate_autoscientist_csv(project_root: Path) -> dict[str, Any]:
    """Verify exact 1709 records, two columns, valid completion JSON, and 207 enhancements."""
    csv_path = project_root / CSV_REL_PATH
    prov_path = project_root / PROV_REL_PATH

    if not csv_path.is_file():
        raise FileNotFoundError(f"Upload target not found: {csv_path}")

    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        columns = list(reader.fieldnames or [])
        rows = [dict(r) for r in reader]

    if columns != ["prompt", "completion"]:
        raise ValueError(f"Expected columns ['prompt', 'completion'], got {columns}")
    if len(rows) != 1709:
        raise ValueError(f"Expected exactly 1709 records, got {len(rows)}")

    seen_prompts: set[str] = set()
    for idx, row in enumerate(rows):
        p = row.get("prompt") or ""
        c = row.get("completion") or ""
        if not p.strip() or not c.strip():
            raise ValueError(f"Empty prompt/completion at row {idx}")
        if p in seen_prompts:
            raise ValueError(f"Duplicate prompt detected at row {idx}")
        seen_prompts.add(p)
        comp_obj = json.loads(c)
        if not isinstance(comp_obj, dict) or not REQUIRED_COMPLETION_KEYS.issubset(comp_obj.keys()):
            raise ValueError(f"Invalid completion JSON keys at row {idx}")
        if comp_obj.get("assessment") not in VALID_ASSESSMENTS:
            raise ValueError(f"Invalid completion assessment at row {idx}: {comp_obj.get('assessment')}")

    if not prov_path.is_file():
        raise FileNotFoundError(f"Missing provenance manifest: {prov_path}")
    prov_df = pd.read_csv(prov_path, low_memory=False)
    enhanced_count = int((prov_df["origin_source"] == "adaption_enhanced").sum())
    if len(prov_df) != 1709 or enhanced_count != 207:
        raise ValueError(
            f"Expected 1709 provenance rows with 207 enhancements, got {len(prov_df)} / {enhanced_count}"
        )

    sha256 = _sha256_file(csv_path)
    return {
        "csv_path": str(CSV_REL_PATH).replace("\\", "/"),
        "sha256": sha256,
        "file_size_bytes": csv_path.stat().st_size,
        "columns": columns,
        "row_count": len(rows),
        "enhanced_count": enhanced_count,
        "unique_prompts": len(seen_prompts),
    }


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


def _extract_remote_status(client: Adaption, dataset_id: str) -> dict[str, Any]:
    """Inspect current remote status and detailed Dataset metadata via official SDK."""
    st = client.datasets.get_status(dataset_id)
    details = client.datasets.get(dataset_id)
    err_msg = None
    if st.error_data is not None:
        err_msg = getattr(st.error_data, "message", None) or str(st.error_data)
    return {
        "dataset_id": dataset_id,
        "name": getattr(details, "name", None),
        "kind": getattr(details, "kind", None),
        "status": st.status,
        "row_count": st.row_count if st.row_count is not None else getattr(details, "row_count", None),
        "progress": _to_jsonable(st.progress),
        "configured_column_mapping": _to_jsonable(getattr(details, "configured_column_mapping", None)),
        "error_message": err_msg,
        "created_at": str(getattr(details, "created_at", "")) or None,
        "updated_at": str(getattr(details, "updated_at", "")) or None,
    }


def run_upload(project_root: Path, force: bool = False, poll_timeout_sec: float = 180.0) -> dict[str, Any]:
    """Validate dataset, enforce duplicate protection, upload raw CSV via Adaption SDK, and verify readiness."""
    git_guard = verify_env_git_exclusion(project_root)
    load_adaption_credentials(project_root)
    preflight = preflight_validate_autoscientist_csv(project_root)

    state_path = project_root / STATE_REL_PATH
    report_path = project_root / REPORT_REL_PATH
    csv_abs = project_root / CSV_REL_PATH

    client = Adaption()

    # Duplicate upload prevention via local SHA-256 receipt AND remote list lookup
    reused_existing = False
    dataset_id: str | None = None
    if not force and state_path.is_file():
        try:
            prev = json.loads(state_path.read_text(encoding="utf-8"))
            if prev.get("preflight", {}).get("sha256") == preflight["sha256"] and prev.get("dataset_id"):
                cand_id = str(prev["dataset_id"])
                try:
                    existing_status = _extract_remote_status(client, cand_id)
                    if existing_status.get("status") != "failed":
                        dataset_id = cand_id
                        reused_existing = True
                except Exception:
                    dataset_id = None
        except (OSError, json.JSONDecodeError):
            pass

    if dataset_id is None and not force:
        try:
            page = client.datasets.list(limit=25, q="echoes_autoscientist")
            for item in getattr(page, "datasets", getattr(page, "data", [])) or []:
                iname = str(getattr(item, "name", "") or "")
                istatus = str(getattr(item, "status", "") or "").lower()
                irows = getattr(item, "row_count", None)
                if "echoes_autoscientist" in iname and istatus != "failed" and (irows in (None, 1709)):
                    dataset_id = str(item.dataset_id)
                    reused_existing = True
                    break
        except Exception:
            pass

    if dataset_id is None:
        upload_resp = client.datasets.upload_file(
            str(csv_abs),
            processing_mode="raw",
            column_mapping={
                "prompt": "prompt",
                "completion": "completion",
            },
        )
        dataset_id = str(upload_resp.dataset_id)

    # Poll asynchronously until ingestion completes or fails
    start = time.monotonic()
    remote_info = _extract_remote_status(client, dataset_id)
    while time.monotonic() - start < poll_timeout_sec:
        st_lower = str(remote_info.get("status") or "").lower()
        if st_lower == "failed":
            raise RuntimeError(f"Adaption dataset ingestion failed: {remote_info.get('error_message')}")
        if st_lower in {"succeeded", "completed", "ready", "processed"} or (
            remote_info.get("row_count") == 1709 and st_lower not in {"pending", "processing", "queued", "uploading"}
        ):
            break
        time.sleep(2.0)
        remote_info = _extract_remote_status(client, dataset_id)

    st_lower = str(remote_info.get("status") or "").lower()
    training_ready = (
        st_lower in {"succeeded", "completed", "ready", "processed"}
        and remote_info.get("row_count") == 1709
        and remote_info.get("error_message") is None
    )

    result = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_id": dataset_id,
        "reused_existing_upload": reused_existing,
        "processing_mode": "raw",
        "column_mapping": {"prompt": "prompt", "completion": "completion"},
        "synthetic_expansion_performed": False,
        "additional_adaptation_performed": False,
        "autoscientist_training_initiated": False,
        "git_security_check": git_guard,
        "preflight": preflight,
        "remote_status": remote_info,
        "training_ready": training_ready,
        "credits_note": (
            "processing_mode='raw' uploaded 1,709 curated prompt/completion rows without running Adaptive Data optimization "
            "or synthetic expansion. Initiating AutoScientist fine-tuning (client.autoscientist.create) is a paid compute "
            "operation billed to your Adaption Labs workspace credits and has NOT been started."
        ),
    }

    state_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    state_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    report_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Upload validated ECHOES AutoScientist CSV via Adaption SDK.")
    parser.add_argument("--force", action="store_true", help="Force upload even if matching SHA-256 was uploaded.")
    args = parser.parse_args()
    try:
        res = run_upload(PROJECT_ROOT, force=args.force)
        print(json.dumps(res, indent=2, ensure_ascii=False))
    except Exception as exc:
        # Never print secrets or raw headers on failure
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
