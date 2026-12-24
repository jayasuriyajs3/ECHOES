"""Upload only the 14 verified ECHOES runtime artifacts to Hugging Face Hub.

Preserves exact repository-relative directory structure so `backend/app/artifacts.py`
can bootstrap and SHA-256 verify missing files at Space startup.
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
from huggingface_hub.utils import HfHubHTTPError, LocalTokenNotFoundError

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
    """Compute lowercase SHA-256 hex digest using bounded 64 KiB streaming."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1 << 16):
            digest.update(chunk)
    return digest.hexdigest()


def verify_manifest_artifacts(project_root: Path, manifest_path: Path) -> tuple[list[VerifiedArtifact], dict[str, Any]]:
    """Verify every required runtime artifact exists and matches expected size & SHA-256."""
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Artifact manifest not found: {manifest_path}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    items = manifest.get("artifacts") or []
    expected_total = int(manifest.get("total_artifacts", len(items)))
    if len(items) != expected_total or len(items) != 14:
        raise RuntimeError(
            f"Unexpected manifest artifact count: found {len(items)}, manifest={expected_total}, expected=14."
        )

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
            size_mismatches.append(
                {"path": rel_path, "expected_bytes": expected_size, "actual_bytes": actual_size}
            )

        expected_sha = str(item["sha256"]).strip().lower()
        actual_sha = compute_sha256(abs_path)
        if actual_sha != expected_sha:
            hash_mismatches.append(
                {"path": rel_path, "expected_sha256": expected_sha, "actual_sha256": actual_sha}
            )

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
        details = {
            "missing": missing,
            "size_mismatches": size_mismatches,
            "hash_mismatches": hash_mismatches,
        }
        raise RuntimeError(f"Artifact verification failed: {json.dumps(details, indent=2)}")

    total_bytes = sum(a.actual_size for a in verified)
    expected_total_bytes = int(manifest.get("total_size_bytes", total_bytes))
    if total_bytes != expected_total_bytes:
        raise RuntimeError(
            f"Total artifact bytes mismatch: actual={total_bytes}, expected={expected_total_bytes}"
        )

    summary = {
        "schema_version": manifest.get("schema_version"),
        "verified_count": len(verified),
        "total_size_bytes": total_bytes,
        "total_size_mb": round(total_bytes / 1_000_000.0, 2),
        "artifacts": [
            {
                "path_in_repo": a.rel_path,
                "role": a.role,
                "size_bytes": a.actual_size,
                "sha256": a.actual_sha256,
            }
            for a in verified
        ],
    }
    return verified, summary


def _resolve_repo_id(cli_repo_id: str | None) -> str:
    repo_id = (
        cli_repo_id
        or os.getenv("HF_MODEL_REPO")
        or os.getenv("ECHOES_HF_MODEL_REPO")
        or ""
    ).strip()
    return repo_id


def _has_hf_auth(api: HfApi, token: str | None) -> tuple[bool, str | None]:
    """Check authentication status without ever returning or printing token strings."""
    try:
        info = api.whoami(token=token)
        username = info.get("name") or info.get("email") or "authenticated-user"
        return True, str(username)
    except (LocalTokenNotFoundError, HfHubHTTPError, OSError):
        return False, None


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Verify and upload the 14 required ECHOES runtime artifacts to Hugging Face Hub."
    )
    parser.add_argument(
        "--repo-id",
        default=None,
        help="Target Hugging Face model repo (<org-or-user>/<repo>). Defaults to HF_MODEL_REPO or ECHOES_HF_MODEL_REPO.",
    )
    parser.add_argument(
        "--revision",
        default=os.getenv("ECHOES_HF_MODEL_REVISION", "main"),
        help="Target branch/revision on Hugging Face Hub (default: main).",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=PROJECT_ROOT / "models" / "artifact_manifest.json",
        help="Path to artifact_manifest.json.",
    )
    parser.add_argument(
        "--private",
        action="store_true",
        help="Create repository as private if it does not already exist.",
    )
    parser.add_argument(
        "--commit-message",
        default="Upload verified ECHOES 14 runtime inference artifacts",
        help="Commit message for the atomic Hugging Face Hub commit.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Verify all 14 artifacts, sizes, and SHA-256 checksums without uploading anything.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    manifest_path = args.manifest.resolve()
    verified, summary = verify_manifest_artifacts(PROJECT_ROOT, manifest_path)

    repo_id = _resolve_repo_id(args.repo_id)
    env_token = os.getenv("HF_TOKEN") or None
    token_source = "HF_TOKEN_env" if env_token else "huggingface_cached_session_or_none"

    api = HfApi(token=env_token)
    authed, account_name = _has_hf_auth(api, env_token)

    output: dict[str, Any] = {
        "mode": "dry_run" if args.dry_run else "upload",
        "repo_id": repo_id or "<not-configured>",
        "revision": args.revision,
        "auth_source": token_source,
        "authenticated": authed,
        "account": account_name if authed else None,
        "verification": summary,
    }

    if args.dry_run:
        output["upload_executed"] = False
        print(json.dumps(output, indent=2))
        return 0

    if not repo_id or "/" not in repo_id:
        print(
            "ERROR: Target Hugging Face model repository must be set as '<owner>/<repo>' via "
            "HF_MODEL_REPO, ECHOES_HF_MODEL_REPO, or --repo-id.",
            file=sys.stderr,
        )
        return 2

    if not authed:
        print(
            "ERROR: No valid Hugging Face authentication found. Set HF_TOKEN in environment or run "
            "'hf auth login' (never pass credentials on command line).",
            file=sys.stderr,
        )
        return 2

    api.create_repo(
        repo_id=repo_id,
        repo_type="model",
        private=bool(args.private),
        exist_ok=True,
    )

    operations = [
        CommitOperationAdd(path_in_repo=a.rel_path, path_or_fileobj=str(a.abs_path))
        for a in verified
    ]
    commit_info = api.create_commit(
        repo_id=repo_id,
        repo_type="model",
        revision=args.revision,
        operations=operations,
        commit_message=args.commit_message,
    )

    output["upload_executed"] = True
    output["commit_oid"] = getattr(commit_info, "oid", None)
    output["commit_url"] = getattr(commit_info, "commit_url", None)
    print(json.dumps(output, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
