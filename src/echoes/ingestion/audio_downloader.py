"""Selective, rate-limit-aware, species-balanced BirdCLEF 2024 audio downloader & archive importer."""

from __future__ import annotations

from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from email.utils import parsedate_to_datetime
import hashlib
from pathlib import Path, PurePosixPath
import random
import shutil
import threading
import time
from typing import Any, Callable
import zipfile

import pandas as pd
import soundfile as sf
from tqdm import tqdm

COMPETITION_SLUG = "birdclef-2024"
MILESTONE_THRESHOLDS: tuple[int, ...] = (20, 40, 75)


def compute_sha256(path: Path, chunk_size: int = 1 << 20) -> str:
    """Compute SHA-256 hex digest for a file via streaming reads."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def validate_audio_file(path: Path) -> dict[str, Any]:
    """Validate that an OGG/audio file exists, is non-empty, and decodes cleanly."""
    if not path.is_file():
        return {"valid": False, "error": "file_missing"}
    size = path.stat().st_size
    if size <= 0:
        return {"valid": False, "error": "zero_byte_file", "file_size_bytes": 0}
    try:
        info = sf.info(str(path))
        if info.samplerate <= 0 or info.channels <= 0 or info.duration <= 0:
            return {
                "valid": False,
                "error": f"invalid_audio_params(sr={info.samplerate},ch={info.channels},dur={info.duration})",
                "file_size_bytes": size,
            }
        with sf.SoundFile(str(path)) as handle:
            frames_head = handle.read(frames=min(4096, len(handle)), dtype="float32")
            if len(frames_head) == 0:
                return {"valid": False, "error": "empty_decoded_frames", "file_size_bytes": size}
            if len(handle) > 4096:
                handle.seek(max(0, len(handle) - 1024))
                frames_tail = handle.read(frames=1024, dtype="float32")
                if len(frames_tail) == 0:
                    return {"valid": False, "error": "truncated_audio_stream", "file_size_bytes": size}

        return {
            "valid": True,
            "error": "",
            "file_size_bytes": size,
            "duration_sec": round(float(info.duration), 4),
            "sample_rate": int(info.samplerate),
            "channels": int(info.channels),
            "audio_format": str(info.format),
            "sha256": compute_sha256(path),
        }
    except Exception as exc:
        return {
            "valid": False,
            "error": f"decode_error:{type(exc).__name__}:{exc}",
            "file_size_bytes": size,
        }


def is_safe_zip_member(member_name: str) -> bool:
    """Reject unsafe ZIP paths (Zip Slip, absolute paths, drive letters, traversal)."""
    if not member_name or "\x00" in member_name:
        return False
    normalized = member_name.replace("\\", "/")
    if normalized.startswith("/") or (len(normalized) >= 2 and normalized[1] == ":"):
        return False
    parts = PurePosixPath(normalized).parts
    if any(part in ("", "..") for part in parts):
        return False
    return True


def parse_retry_after(header_value: str | None) -> float | None:
    """Parse HTTP Retry-After header (seconds or HTTP-date) into delay seconds."""
    if not header_value:
        return None
    text = str(header_value).strip()
    if not text:
        return None
    if text.isdigit():
        return max(0.0, float(int(text)))
    try:
        dt = parsedate_to_datetime(text)
        return max(0.0, dt.timestamp() - time.time())
    except (TypeError, ValueError):
        return None


def extract_rate_limit_wait(exc: Exception, attempt: int, max_backoff_sec: float = 60.0) -> tuple[bool, float]:
    """Determine if an exception is HTTP 429 and compute bounded jittered wait seconds."""
    response = getattr(exc, "response", None)
    status_code = getattr(response, "status_code", None)
    msg = f"{type(exc).__name__}:{exc}"
    is_429 = (status_code == 429) or ("429" in msg) or ("Too Many Requests" in msg)
    if not is_429:
        base = min(2.0 * (2 ** attempt), max_backoff_sec)
        return False, base * random.uniform(0.75, 1.25)

    retry_after = None
    if response is not None and getattr(response, "headers", None) is not None:
        retry_after = parse_retry_after(response.headers.get("Retry-After"))
    if retry_after is not None:
        return True, min(max(retry_after, 2.0), max_backoff_sec * 2.0)

    base = min(10.0 * (2 ** attempt), max_backoff_sec)
    jittered = base * random.uniform(0.8, 1.25)
    return True, min(jittered, max_backoff_sec)


def order_pending_balanced(
    pending_rows: list[dict[str, Any]],
    current_valid_counts: dict[str, int],
    milestones: tuple[int, ...] = MILESTONE_THRESHOLDS,
) -> list[dict[str, Any]]:
    """Order pending recordings via lowest-coverage-first round-robin across milestones.

    Ensures lagging species reach milestones (e.g., 20 -> 40 -> 75 -> all) in a
    balanced round-robin rather than exhausting one species sequentially.
    """
    if not pending_rows:
        return []

    buckets: dict[str, deque[dict[str, Any]]] = defaultdict(deque)
    # Deterministic ordering within each species (clean items first, then source_identifier)
    sorted_rows = sorted(
        pending_rows,
        key=lambda r: (
            not bool(r.get("clean_known_eligible", False)),
            str(r.get("source_identifier") or ""),
            str(r.get("original_filename") or ""),
        ),
    )
    for row in sorted_rows:
        buckets[str(row["primary_label"])].append(row)

    counts = {sp: int(current_valid_counts.get(sp, 0)) for sp in buckets}
    ordered: list[dict[str, Any]] = []

    stage_caps: list[int | float] = [*milestones, float("inf")]
    for cap in stage_caps:
        while True:
            eligible_species = [
                sp for sp, q in buckets.items() if q and counts[sp] < cap
            ]
            if not eligible_species:
                break
            # Pick species with smallest current count (tie-break alphabetically)
            eligible_species.sort(key=lambda sp: (counts[sp], sp))
            min_count = counts[eligible_species[0]]
            round_species = [sp for sp in eligible_species if counts[sp] == min_count]
            for sp in round_species:
                if buckets[sp] and counts[sp] < cap:
                    ordered.append(buckets[sp].popleft())
                    counts[sp] += 1

    return ordered


def _extract_if_zip(downloaded_path: Path, staging_dir: Path, expected_name: str) -> Path:
    """Handle Kaggle ZIP-wrapped individual file downloads safely."""
    if not zipfile.is_zipfile(downloaded_path):
        return downloaded_path
    with zipfile.ZipFile(downloaded_path, "r") as zf:
        safe_members = [m for m in zf.namelist() if is_safe_zip_member(m)]
        if not safe_members:
            raise ValueError(f"Unsafe or empty ZIP archive downloaded: {downloaded_path}")
        target_member = next(
            (m for m in safe_members if Path(m).name == expected_name),
            safe_members[0],
        )
        extracted_path = staging_dir / expected_name
        with zf.open(target_member) as src, extracted_path.open("wb") as dst:
            shutil.copyfileobj(src, dst)
    downloaded_path.unlink(missing_ok=True)
    return extracted_path


_THREAD_LOCAL = threading.local()


def _get_kaggle_api(force_reauth: bool = False):
    """Return a thread-local authenticated KaggleApi instance."""
    from kaggle.api.kaggle_api_extended import KaggleApi

    api = getattr(_THREAD_LOCAL, "api", None)
    if api is None or force_reauth:
        api = KaggleApi()
        api.authenticate()
        _THREAD_LOCAL.api = api
    return api


def _default_kaggle_downloader(kaggle_file_path: str, staging_dir: Path) -> Path:
    """Download a single competition file via authenticated KaggleApi into staging_dir."""
    api = _get_kaggle_api()
    try:
        api.competition_download_file(
            COMPETITION_SLUG,
            kaggle_file_path,
            path=str(staging_dir),
            force=True,
            quiet=True,
        )
    except Exception as exc:
        status_code = getattr(getattr(exc, "response", None), "status_code", None)
        if status_code == 401 or "401" in str(exc) or "Unauthorized" in str(exc):
            # OAuth token may have expired mid-run; re-authenticate once and retry
            api = _get_kaggle_api(force_reauth=True)
            api.competition_download_file(
                COMPETITION_SLUG,
                kaggle_file_path,
                path=str(staging_dir),
                force=True,
                quiet=True,
            )
        else:
            raise
    candidates = [p for p in staging_dir.rglob("*") if p.is_file()]
    if not candidates:
        raise FileNotFoundError(f"Kaggle download produced no file for {kaggle_file_path}")
    expected_name = Path(kaggle_file_path).name
    for cand in candidates:
        if cand.name == expected_name or cand.name == f"{expected_name}.zip":
            return _extract_if_zip(cand, staging_dir, expected_name)
    return _extract_if_zip(candidates[0], staging_dir, expected_name)


def download_audio_from_manifest(
    manifest_csv: Path,
    status_csv: Path,
    project_root: Path,
    per_species_limit: int | None = None,
    species_filter: set[str] | None = None,
    max_workers: int = 1,
    min_interval_sec: float = 2.5,
    max_retries: int = 3,
    max_consecutive_rate_limits: int = 5,
    max_backoff_sec: float = 60.0,
    downloader_fn: Callable[[str, Path], Path] | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Selectively download and validate BirdCLEF audio with rate-limit safety and round-robin balancing."""
    manifest_df = pd.read_csv(manifest_csv, low_memory=False)
    if species_filter:
        manifest_df = manifest_df[manifest_df["primary_label"].isin(species_filter)].copy()

    if per_species_limit is not None:
        manifest_df = (
            manifest_df.sort_values(by=["clean_known_eligible", "source_identifier"], ascending=[False, True])
            .groupby("primary_label", group_keys=False)
            .head(per_species_limit)
            .reset_index(drop=True)
        )

    prev_status_map: dict[str, dict[str, Any]] = {}
    if status_csv.is_file():
        prev_df = pd.read_csv(status_csv, low_memory=False)
        for rec in prev_df.to_dict(orient="records"):
            prev_status_map[str(rec["original_filename"])] = rec

    dl_fn = downloader_fn or _default_kaggle_downloader
    staging_root = project_root / "datasets" / "interim" / "_audio_staging"
    staging_root.mkdir(parents=True, exist_ok=True)

    results_map: dict[str, dict[str, Any]] = dict(prev_status_map)
    pending_rows: list[dict[str, Any]] = []
    current_valid_counts: dict[str, int] = defaultdict(int)
    skipped_valid = 0

    for row in manifest_df.to_dict(orient="records"):
        orig_fn = str(row["original_filename"])
        sp_code = str(row["primary_label"])
        target_path = project_root / str(row["target_local_path"])
        target_path.parent.mkdir(parents=True, exist_ok=True)

        prev = prev_status_map.get(orig_fn)
        if (
            prev is not None
            and prev.get("validation_status") == "VALID"
            and target_path.is_file()
            and target_path.stat().st_size > 0
            and int(prev.get("file_size_bytes", 0) or 0) == target_path.stat().st_size
        ):
            skipped_valid += 1
            current_valid_counts[sp_code] += 1
            continue

        if target_path.is_file() and target_path.stat().st_size > 0:
            check = validate_audio_file(target_path)
            if check["valid"]:
                results_map[orig_fn] = {
                    **row,
                    "local_path": str(row["target_local_path"]),
                    "download_status": "SKIPPED_EXISTING_VALID",
                    "validation_status": "VALID",
                    "duration_sec": check["duration_sec"],
                    "sample_rate": check["sample_rate"],
                    "channels": check["channels"],
                    "file_size_bytes": check["file_size_bytes"],
                    "sha256": check["sha256"],
                    "error_message": "",
                }
                skipped_valid += 1
                current_valid_counts[sp_code] += 1
                continue

        pending_rows.append(row)

    ordered_pending = order_pending_balanced(pending_rows, current_valid_counts)

    lock = threading.Lock()
    rate_lock = threading.Lock()
    last_req_ts = [0.0]
    cooldown_until = [0.0]
    consecutive_429 = [0]
    stop_requested = threading.Event()

    downloaded_ok = 0
    failed_count = 0

    def _flush_status() -> None:
        status_csv.parent.mkdir(parents=True, exist_ok=True)
        out_df = pd.DataFrame(list(results_map.values()))
        if not out_df.empty:
            out_df = out_df.sort_values(
                by=["observation_role", "primary_label", "original_filename"]
            ).reset_index(drop=True)
        tmp_csv = status_csv.with_suffix(".csv.tmp")
        out_df.to_csv(tmp_csv, index=False, encoding="utf-8")
        tmp_csv.replace(status_csv)

    def _wait_global_gate() -> None:
        with rate_lock:
            now = time.monotonic()
            gate = max(last_req_ts[0] + max(0.0, min_interval_sec), cooldown_until[0])
            wait = gate - now
            if wait > 0:
                sleep_fn(wait)
            last_req_ts[0] = time.monotonic()

    def _record_rate_limit_cooldown(wait_sec: float) -> bool:
        """Pause the global queue and trip circuit-breaker if consecutive 429s exceed threshold."""
        with rate_lock:
            consecutive_429[0] += 1
            cooldown_until[0] = max(cooldown_until[0], time.monotonic() + wait_sec)
            if consecutive_429[0] >= max_consecutive_rate_limits:
                stop_requested.set()
                return True
        return False

    def _reset_rate_limit_counter() -> None:
        with rate_lock:
            consecutive_429[0] = 0

    def _process_one(row: dict[str, Any]) -> dict[str, Any] | None:
        if stop_requested.is_set():
            return None

        orig_fn = str(row["original_filename"])
        kaggle_path = str(row["kaggle_file_path"])
        target_rel = str(row["target_local_path"])
        target_path = project_root / target_rel
        item_stage = staging_root / orig_fn.replace("/", "_")

        last_err = ""
        for attempt in range(max_retries):
            if stop_requested.is_set():
                return None
            if item_stage.exists():
                shutil.rmtree(item_stage, ignore_errors=True)
            item_stage.mkdir(parents=True, exist_ok=True)
            try:
                _wait_global_gate()
                if stop_requested.is_set():
                    shutil.rmtree(item_stage, ignore_errors=True)
                    return None
                staged_file = dl_fn(kaggle_path, item_stage)
                check = validate_audio_file(staged_file)
                if not check["valid"]:
                    last_err = str(check["error"])
                    sleep_fn(min(1.5 * (attempt + 1), max_backoff_sec))
                    continue

                _reset_rate_limit_counter()
                target_path.parent.mkdir(parents=True, exist_ok=True)
                tmp_final = target_path.with_suffix(target_path.suffix + ".part")
                shutil.move(str(staged_file), str(tmp_final))
                if target_path.exists():
                    existing_check = validate_audio_file(target_path)
                    if existing_check["valid"]:
                        tmp_final.unlink(missing_ok=True)
                        check = existing_check
                    else:
                        tmp_final.replace(target_path)
                else:
                    tmp_final.replace(target_path)

                shutil.rmtree(item_stage, ignore_errors=True)
                return {
                    **row,
                    "local_path": target_rel,
                    "download_status": "DOWNLOADED",
                    "validation_status": "VALID",
                    "duration_sec": check["duration_sec"],
                    "sample_rate": check["sample_rate"],
                    "channels": check["channels"],
                    "file_size_bytes": check["file_size_bytes"],
                    "sha256": check["sha256"],
                    "error_message": "",
                }
            except Exception as exc:
                last_err = f"{type(exc).__name__}:{exc}"
                resp_code = getattr(getattr(exc, "response", None), "status_code", None)
                if resp_code in (401, 403) or "401" in last_err or "403" in last_err:
                    # Persistent auth/permission error after re-auth: stop gracefully
                    stop_requested.set()
                    shutil.rmtree(item_stage, ignore_errors=True)
                    return {
                        **row,
                        "local_path": "",
                        "download_status": "FAILED",
                        "validation_status": "FAILED",
                        "duration_sec": None,
                        "sample_rate": None,
                        "channels": None,
                        "file_size_bytes": 0,
                        "sha256": "",
                        "error_message": last_err[:400],
                    }
                is_429, wait_sec = extract_rate_limit_wait(exc, attempt, max_backoff_sec=max_backoff_sec)
                if is_429:
                    tripped = _record_rate_limit_cooldown(wait_sec)
                    if tripped:
                        shutil.rmtree(item_stage, ignore_errors=True)
                        return {
                            **row,
                            "local_path": "",
                            "download_status": "FAILED",
                            "validation_status": "FAILED",
                            "duration_sec": None,
                            "sample_rate": None,
                            "channels": None,
                            "file_size_bytes": 0,
                            "sha256": "",
                            "error_message": last_err[:400],
                        }
                    sleep_fn(wait_sec)
                else:
                    sleep_fn(wait_sec)

        shutil.rmtree(item_stage, ignore_errors=True)
        return {
            **row,
            "local_path": "",
            "download_status": "FAILED",
            "validation_status": "CORRUPT" if "decode_error" in last_err or "truncated" in last_err else "FAILED",
            "duration_sec": None,
            "sample_rate": None,
            "channels": None,
            "file_size_bytes": 0,
            "sha256": "",
            "error_message": last_err[:400],
        }

    if ordered_pending:
        if max_workers <= 1:
            pbar = tqdm(ordered_pending, desc="Audio download (balanced)")
            for idx, row in enumerate(pbar, start=1):
                if stop_requested.is_set():
                    break
                res = _process_one(row)
                if res is None:
                    break
                results_map[str(res["original_filename"])] = res
                if res["validation_status"] == "VALID":
                    downloaded_ok += 1
                else:
                    failed_count += 1
                _flush_status()
                if idx % 20 == 0 or stop_requested.is_set():
                    pbar.set_postfix(ok=downloaded_ok, fail=failed_count, halted=stop_requested.is_set())
        else:
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                futures = [pool.submit(_process_one, row) for row in ordered_pending]
                for fut in tqdm(as_completed(futures), total=len(futures), desc="Audio download (balanced)"):
                    res = fut.result()
                    if res is None:
                        continue
                    with lock:
                        results_map[str(res["original_filename"])] = res
                        if res["validation_status"] == "VALID":
                            downloaded_ok += 1
                        else:
                            failed_count += 1
                        _flush_status()

    _flush_status()
    shutil.rmtree(staging_root, ignore_errors=True)

    final_df = pd.read_csv(status_csv, low_memory=False) if status_csv.is_file() else pd.DataFrame()
    summary = {
        "requested_records": int(len(manifest_df)),
        "skipped_existing_valid": skipped_valid,
        "newly_downloaded_valid": downloaded_ok,
        "failed_or_corrupt": failed_count,
        "halted_due_to_rate_limit": bool(stop_requested.is_set()),
        "total_valid_in_status_manifest": int((final_df["validation_status"] == "VALID").sum()) if not final_df.empty else 0,
    }
    return final_df, summary


def export_remaining_audio_manifest(
    manifest_csv: Path,
    status_csv: Path,
    output_csv: Path,
) -> pd.DataFrame:
    """Export all audio recordings from manifest that are not yet VALID."""
    manifest_df = pd.read_csv(manifest_csv, low_memory=False)
    valid_fns: set[str] = set()
    if status_csv.is_file():
        status_df = pd.read_csv(status_csv, low_memory=False)
        valid_fns = set(
            status_df.loc[status_df["validation_status"] == "VALID", "original_filename"]
            .dropna()
            .astype(str)
        )
    remaining_df = manifest_df[~manifest_df["original_filename"].astype(str).isin(valid_fns)].copy()
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    remaining_df.to_csv(output_csv, index=False, encoding="utf-8")
    return remaining_df


def extract_audio_from_archive(
    archive_zip: Path,
    manifest_csv: Path,
    status_csv: Path,
    project_root: Path,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Selectively extract only manifest OGG files from a competition/Kaggle selective ZIP.

    Safely skips previously verified recordings, rejects unsafe ZIP paths,
    preserves known/unfamiliar/quarantine paths, and validates decoded audio.
    """
    if not archive_zip.is_file():
        raise FileNotFoundError(f"Archive not found: {archive_zip}")

    manifest_df = pd.read_csv(manifest_csv, low_memory=False)
    prev_status_map: dict[str, dict[str, Any]] = {}
    if status_csv.is_file():
        prev_df = pd.read_csv(status_csv, low_memory=False)
        for rec in prev_df.to_dict(orient="records"):
            prev_status_map[str(rec["original_filename"])] = rec

    results_map: dict[str, dict[str, Any]] = dict(prev_status_map)
    extracted_valid = 0
    skipped_valid = 0
    missing_in_zip = 0
    corrupt_count = 0
    unsafe_paths_rejected = 0

    with zipfile.ZipFile(archive_zip, "r") as zf:
        raw_members = zf.namelist()
        safe_members: set[str] = set()
        for member in raw_members:
            if is_safe_zip_member(member):
                safe_members.add(member.replace("\\", "/"))
            else:
                unsafe_paths_rejected += 1

        for row in tqdm(manifest_df.to_dict(orient="records"), desc="Selective archive extract"):
            orig_fn = str(row["original_filename"]).replace("\\", "/")
            target_rel = str(row["target_local_path"])
            target_path = project_root / target_rel
            kaggle_path = str(row["kaggle_file_path"]).replace("\\", "/")

            prev = prev_status_map.get(orig_fn)
            if (
                prev is not None
                and prev.get("validation_status") == "VALID"
                and target_path.is_file()
                and target_path.stat().st_size > 0
            ):
                skipped_valid += 1
                continue

            member_name = (
                kaggle_path
                if kaggle_path in safe_members
                else (orig_fn if orig_fn in safe_members else None)
            )
            if member_name is None:
                missing_in_zip += 1
                continue

            target_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = target_path.with_suffix(target_path.suffix + ".part")
            with zf.open(member_name) as src, tmp_path.open("wb") as dst:
                shutil.copyfileobj(src, dst)

            check = validate_audio_file(tmp_path)
            if check["valid"]:
                tmp_path.replace(target_path)
                extracted_valid += 1
                results_map[orig_fn] = {
                    **row,
                    "local_path": target_rel,
                    "download_status": "EXTRACTED_FROM_ARCHIVE",
                    "validation_status": "VALID",
                    "duration_sec": check["duration_sec"],
                    "sample_rate": check["sample_rate"],
                    "channels": check["channels"],
                    "file_size_bytes": check["file_size_bytes"],
                    "sha256": check["sha256"],
                    "error_message": "",
                }
            else:
                tmp_path.unlink(missing_ok=True)
                corrupt_count += 1
                results_map[orig_fn] = {
                    **row,
                    "local_path": "",
                    "download_status": "FAILED",
                    "validation_status": "CORRUPT",
                    "duration_sec": None,
                    "sample_rate": None,
                    "channels": None,
                    "file_size_bytes": 0,
                    "sha256": "",
                    "error_message": str(check["error"]),
                }

    out_df = pd.DataFrame(list(results_map.values()))
    if not out_df.empty:
        out_df = out_df.sort_values(
            by=["observation_role", "primary_label", "original_filename"]
        ).reset_index(drop=True)
    status_csv.parent.mkdir(parents=True, exist_ok=True)
    tmp_csv = status_csv.with_suffix(".csv.tmp")
    out_df.to_csv(tmp_csv, index=False, encoding="utf-8")
    tmp_csv.replace(status_csv)

    return out_df, {
        "skipped_existing_valid": skipped_valid,
        "newly_extracted_valid": extracted_valid,
        "missing_in_zip": missing_in_zip,
        "corrupt_count": corrupt_count,
        "unsafe_paths_rejected": unsafe_paths_rejected,
        "total_valid_in_status_manifest": int((out_df["validation_status"] == "VALID").sum()) if not out_df.empty else 0,
    }
