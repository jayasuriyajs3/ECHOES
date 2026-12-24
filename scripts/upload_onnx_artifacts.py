"""Upload versioned ECHOES ONNX runtime artifacts to Hugging Face Hub without overwriting PyTorch checkpoints.

Uploads to a dedicated revision/branch (default: `onnx-v1`) using `models/artifact_manifest_onnx.json`,
preserving exact directory structure while leaving existing `best_model.pt` checkpoints on `main` untouched.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import sys
from typing import Any

from dotenv import load_dotenv
from huggingface_hub import CommitOperationAdd, HfApi
from huggingface_hub.errors import HfHubHTTPError, LocalTokenNotFoundError

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env", override=False)
if not (os.getenv("HF_TOKEN") and (os.getenv("HF_MODEL_REPO") or os.getenv("ECHOES_HF_MODEL_REPO"))):
    load_dotenv(PROJECT_ROOT / "frontend" / ".env", override=False)


@dataclass(frozen=True)
class VerifiedArtifact:
    rel_path: str
    abs_path: Path
    role: str
    expected_size: int
    actual_size: int
    expected_sha256: str
    actual_sha256: str


def compute_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1 << 16):
            digest.update(chunk)
    return digest.hexdigest()


def verify_onnx_manifest(project_root: Path, manifest_path: Path) -> tuple[list[VerifiedArtifact], dict[str, Any]]:
    if not manifest_path.is_file():
        raise FileNotFoundError(f"ONNX artifact manifest not found: {manifest_path}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    items = manifest.get("artifacts") or []
    expected_total = int(manifest.get("total_artifacts", len(items)))
    if len(items) != expected_total:
        raise RuntimeError(f"Manifest artifact count mismatch: found={len(items)}, expected={expected_total}")

    verified: list[VerifiedArtifact] = []
    missing: list[str] = []
    size_mismatches: list[dict[str, Any]] = []
    hash_mismatches: list[dict[str, str]] = []

    for item in items:
        rel_path = Path(str(item["path"])).as_posix()
        abs_path = (project_root / rel_path).resolve()
        if not abs_path.is_file():
            missing.append(rel_path)
            continue
        expected_size = int(item["size_bytes"])
        actual_size = int(abs_path.stat().st_size)
        if actual_size != expected_size:
            size_mismatches.append({"path": rel_path, "expected": expected_size, "actual": actual_size})
        expected_sha = str(item["sha256"]).strip().lower()
        actual_sha = compute_sha256(abs_path)
        if actual_sha != expected_sha:
            hash_mismatches.append({"path": rel_path, "expected": expected_sha, "actual": actual_sha})
        verified.append(
            VerifiedArtifact(
                rel_path=rel_path,
                abs_path=abs_path,
                role=str(item.get("role", "")),
                expected_size=expected_size,
                actual_size=actual_size,
                expected_sha256=expected_sha,
                actual_sha256=actual_sha,
            )
        )

    if missing or size_mismatches or hash_mismatches:
        raise RuntimeError(
            f"ONNX artifact verification failed: missing={missing}, sizes={size_mismatches}, hashes={hash_mismatches}"
        )

    total_bytes = sum(a.actual_size for a in verified)
    return verified, {
        "schema_version": manifest.get("schema_version"),
        "verified_count": len(verified),
        "total_size_bytes": total_bytes,
        "total_size_mb": round(total_bytes / 1_000_000.0, 2),
        "artifacts": [
            {"path_in_repo": a.rel_path, "role": a.role, "size_bytes": a.actual_size, "sha256": a.actual_sha256}
            for a in verified
        ],
    }


def _has_hf_auth(api: HfApi, token: str | None) -> tuple[bool, str | None]:
    try:
        info = api.whoami(token=token)
        return True, str(info.get("name") or info.get("email") or "authenticated-user")
    except (LocalTokenNotFoundError, HfHubHTTPError, OSError):
        return False, None


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Verify and upload versioned ECHOES ONNX runtime artifacts to a separate HF Hub branch."
    )
    parser.add_argument(
        "--repo-id",
        default=None,
        help="Target HF model repo (<owner>/<repo>). Defaults to HF_MODEL_REPO or ECHOES_HF_MODEL_REPO.",
    )
    parser.add_argument(
        "--revision",
        default="onnx-v1",
        help="Versioned branch name on HF Hub (default: onnx-v1; never overwrites main PyTorch checkpoints).",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=PROJECT_ROOT / "models" / "artifact_manifest_onnx.json",
        help="Path to artifact_manifest_onnx.json.",
    )
    parser.add_argument(
        "--private",
        action="store_true",
        help="Create repository as private if it does not already exist.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Verify all ONNX artifacts, sizes, and SHA-256 checksums without uploading.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.revision.strip() == "main":
        print(
            "ERROR: Refusing to upload ONNX package to 'main' directly; use a versioned branch like 'onnx-v1' "
            "to avoid modifying the baseline PyTorch revision.",
            file=sys.stderr,
        )
        return 2

    verified, summary = verify_onnx_manifest(PROJECT_ROOT, args.manifest.resolve())
    repo_id = (args.repo_id or os.getenv("HF_MODEL_REPO") or os.getenv("ECHOES_HF_MODEL_REPO") or "").strip()
    env_token = os.getenv("HF_TOKEN") or None
    api = HfApi(token=env_token)
    authed, account_name = _has_hf_auth(api, env_token)

    output: dict[str, Any] = {
        "mode": "dry_run" if args.dry_run else "upload",
        "repo_id": repo_id or "<not-configured>",
        "target_revision": args.revision,
        "preserves_main_pytorch_checkpoints": True,
        "authenticated": authed,
        "account": account_name if authed else None,
        "verification": summary,
    }

    if args.dry_run:
        output["upload_executed"] = False
        print(json.dumps(output, indent=2))
        return 0

    if not repo_id or "/" not in repo_id:
        print("ERROR: Configure HF_MODEL_REPO or pass --repo-id '<owner>/<repo>'.", file=sys.stderr)
        return 2
    if not authed:
        print("ERROR: Hugging Face authentication required (HF_TOKEN or cached login).", file=sys.stderr)
        return 2

    api.create_repo(repo_id=repo_id, repo_type="model", private=bool(args.private), exist_ok=True)
    # Create versioned branch if absent without touching main
    try:
        api.create_branch(repo_id=repo_id, repo_type="model", branch=args.revision, exist_ok=True)
    except HfHubHTTPError:
        pass

    operations = [
        CommitOperationAdd(path_in_repo=a.rel_path, path_or_fileobj=str(a.abs_path))
        for a in verified
    ]
    commit_info = api.create_commit(
        repo_id=repo_id,
        repo_type="model",
        revision=args.revision,
        operations=operations,
        commit_message=f"Upload versioned ECHOES ONNX runtime artifacts ({args.revision})",
    )
    output["upload_executed"] = True
    output["commit_oid"] = getattr(commit_info, "oid", None)
    output["commit_url"] = getattr(commit_info, "commit_url", None)
    print(json.dumps(output, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
