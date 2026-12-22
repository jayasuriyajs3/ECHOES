"""Western Ghats annotated soundscapes (Zenodo 16881041) analysis & selective Range extractor."""

from __future__ import annotations

from collections import defaultdict
import io
import json
from pathlib import Path
import re
import time
from typing import Any
import zipfile

import pandas as pd
import requests
from tqdm import tqdm
import yaml

from echoes.ingestion.audio_downloader import validate_audio_file
from echoes.ingestion.taxonomy import normalize_scientific_binomial

ZENODO_RECORD_ID = "16881041"
ZENODO_RECORD_URL = f"https://zenodo.org/records/{ZENODO_RECORD_ID}"
ZENODO_API_URL = f"https://zenodo.org/api/records/{ZENODO_RECORD_ID}"
SITE_DATE_RE = re.compile(r"^([A-Za-z]+_\d+)_(\d+)_(\d{8})_(\d{6})")


class HttpRangeFile(io.RawIOBase):
    """Seekable read-only file-like stream backed by HTTP 206 Range requests."""

    def __init__(
        self,
        url: str,
        total_size: int | None = None,
        block_size: int = 262_144,
        timeout_sec: float = 30.0,
        max_retries: int = 4,
    ) -> None:
        self.url = url
        self.block_size = block_size
        self.timeout_sec = timeout_sec
        self.max_retries = max_retries
        self.session = requests.Session()
        self.session.headers.setdefault("User-Agent", "ECHOES-Phase3B/0.3b")
        if total_size is None:
            head = self.session.head(url, allow_redirects=True, timeout=timeout_sec)
            head.raise_for_status()
            total_size = int(head.headers["Content-Length"])
        self._size = int(total_size)
        self._pos = 0
        self._block_cache: dict[int, bytes] = {}
        self._max_cached_blocks = 8

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            target = offset
        elif whence == io.SEEK_CUR:
            target = self._pos + offset
        elif whence == io.SEEK_END:
            target = self._size + offset
        else:
            raise ValueError(f"Unsupported whence: {whence}")
        self._pos = max(0, min(target, self._size))
        return self._pos

    def _fetch_range(self, start: int, end_inclusive: int) -> bytes:
        headers = {"Range": f"bytes={start}-{end_inclusive}"}
        last_err: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                resp = self.session.get(self.url, headers=headers, timeout=self.timeout_sec)
                if resp.status_code not in (200, 206):
                    resp.raise_for_status()
                return resp.content
            except requests.RequestException as exc:
                last_err = exc
                time.sleep(min(1.5 * (attempt + 1), 8.0))
        raise RuntimeError(f"HTTP Range request failed for bytes={start}-{end_inclusive}: {last_err}")

    def read(self, size: int = -1) -> bytes:
        if self._pos >= self._size:
            return b""
        if size is None or size < 0:
            size = self._size - self._pos
        size = min(size, self._size - self._pos)
        if size == 0:
            return b""

        # For large reads (>= 2 blocks), fetch contiguous span directly instead of block cache
        if size >= self.block_size * 2:
            data = self._fetch_range(self._pos, self._pos + size - 1)
            self._pos += len(data)
            return data

        out = bytearray()
        while len(out) < size and self._pos < self._size:
            block_idx = self._pos // self.block_size
            block_start = block_idx * self.block_size
            if block_idx not in self._block_cache:
                block_end = min(block_start + self.block_size - 1, self._size - 1)
                if len(self._block_cache) >= self._max_cached_blocks:
                    self._block_cache.pop(next(iter(self._block_cache)))
                self._block_cache[block_idx] = self._fetch_range(block_start, block_end)
            block = self._block_cache[block_idx]
            offset_in_block = self._pos - block_start
            take = min(size - len(out), len(block) - offset_in_block)
            if take <= 0:
                break
            out.extend(block[offset_in_block : offset_in_block + take])
            self._pos += take
        return bytes(out)


def fetch_zenodo_metadata(meta_dir: Path) -> dict[str, Any]:
    """Ensure Zenodo 16881041 metadata/annotation files exist locally and return API record."""
    meta_dir.mkdir(parents=True, exist_ok=True)
    record_cache = meta_dir / "zenodo_record.json"
    record: dict[str, Any] | None = None
    if record_cache.is_file():
        try:
            record = json.loads(record_cache.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            record = None

    if record is None:
        last_err: Exception | None = None
        for attempt in range(4):
            try:
                resp = requests.get(ZENODO_API_URL, timeout=45)
                resp.raise_for_status()
                record = resp.json()
                record_cache.write_text(json.dumps(record, indent=2), encoding="utf-8")
                break
            except (requests.RequestException, ValueError) as exc:
                last_err = exc
                time.sleep(min(2.0 * (attempt + 1), 10.0))
        if record is None:
            raise RuntimeError(f"Failed to fetch Zenodo record metadata: {last_err}")

    for fname in ("species.csv", "annotation.csv", "recording_location.txt", "description.pdf"):
        finfo = next((f for f in record.get("files", []) if f.get("key") == fname), None)
        if finfo is None:
            continue
        dest = meta_dir / fname
        if not dest.is_file() or dest.stat().st_size != int(finfo["size"]):
            resp = requests.get(finfo["links"]["self"], timeout=60)
            resp.raise_for_status()
            dest.write_bytes(resp.content)
    return record


def compute_recording_temporal_overlap(intervals: list[tuple[float, float, str]]) -> dict[str, Any]:
    """Verify actual temporal overlap among annotations of DIFFERENT species in a recording."""
    if not intervals:
        return {
            "overlapping_pair_count": 0,
            "overlapping_species_pair_count": 0,
            "overlap_duration_sec": 0.0,
            "max_concurrent_species": 0,
            "has_temporal_overlap": False,
        }

    # Check pairwise distinct-species overlaps (accurate, no co-occurrence assumptions)
    distinct_pairs: set[tuple[str, str]] = set()
    overlap_events = 0
    overlap_intervals: list[tuple[float, float]] = []

    n = len(intervals)
    sorted_iv = sorted(intervals, key=lambda x: (x[0], x[1]))
    for i in range(n):
        s1, e1, sp1 = sorted_iv[i]
        for j in range(i + 1, n):
            s2, e2, sp2 = sorted_iv[j]
            if s2 >= e1:
                break
            if sp1 != sp2 and min(e1, e2) > max(s1, s2):
                overlap_events += 1
                pair = (sp1, sp2) if sp1 < sp2 else (sp2, sp1)
                distinct_pairs.add(pair)
                overlap_intervals.append((max(s1, s2), min(e1, e2)))

    # Merge overlapping intervals for exact union duration where >=2 distinct species overlap
    union_dur = 0.0
    if overlap_intervals:
        overlap_intervals.sort()
        cur_s, cur_e = overlap_intervals[0]
        for s, e in overlap_intervals[1:]:
            if s <= cur_e:
                cur_e = max(cur_e, e)
            else:
                union_dur += cur_e - cur_s
                cur_s, cur_e = s, e
        union_dur += cur_e - cur_s

    # Sweep-line for max concurrent distinct species at any instant
    events: list[tuple[float, int, str]] = []
    for s, e, sp in sorted_iv:
        if e > s:
            events.append((s, 1, sp))
            events.append((e, -1, sp))
    # Process end (-1) before start (+1) at identical timestamps so touching calls aren't overlaps
    events.sort(key=lambda x: (x[0], x[1]))
    active_counts: dict[str, int] = defaultdict(int)
    max_concurrent = 0
    for _, delta, sp in events:
        active_counts[sp] += delta
        if active_counts[sp] <= 0:
            active_counts.pop(sp, None)
        if len(active_counts) > max_concurrent:
            max_concurrent = len(active_counts)

    return {
        "overlapping_pair_count": overlap_events,
        "overlapping_species_pair_count": len(distinct_pairs),
        "overlap_duration_sec": round(union_dur, 3),
        "max_concurrent_species": max_concurrent,
        "has_temporal_overlap": overlap_events > 0,
    }


def analyse_soundscape_metadata(
    meta_dir: Path,
    species_yaml_path: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Map Zenodo soundscape species to ECHOES 14 species and compute per-recording overlap stats."""
    sp_df = pd.read_csv(meta_dir / "species.csv")
    ann_df = pd.read_csv(meta_dir / "annotation.csv")
    cfg = yaml.safe_load(species_yaml_path.read_text(encoding="utf-8"))

    known_entries = {e["primary_label"]: e for e in cfg.get("species", []) if e["primary_label"] in set(cfg.get("known_species_ids", []))}
    unfam_entries = {e["primary_label"]: e for e in cfg.get("species", []) if e["primary_label"] in set(cfg.get("holdout_unfamiliar_species_ids", []))}
    sci_to_echoes: dict[str, tuple[str, str]] = {}
    for code, entry in known_entries.items():
        sci_to_echoes[normalize_scientific_binomial(entry["scientific_name"])] = (code, "KNOWN")
    for code, entry in unfam_entries.items():
        sci_to_echoes[normalize_scientific_binomial(entry["scientific_name"])] = (code, "UNFAMILIAR")

    # Map soundscape species.csv via scientific name first, verifying against eBird code
    sp_role_map: dict[str, str] = {}
    sp_echoes_code_map: dict[str, str] = {}
    overlap_rows: list[dict[str, Any]] = []
    ann_counts_by_sp = ann_df["Species eBird Code"].value_counts().to_dict()
    rec_counts_by_sp = ann_df.groupby("Species eBird Code")["Filename"].nunique().to_dict()

    for _, r in sp_df.iterrows():
        ss_code = str(r["Species eBird Code"]).strip()
        sci = str(r["Scientific Name"]).strip()
        com = str(r["Common Name"]).strip()
        norm_sci = normalize_scientific_binomial(sci)

        if norm_sci in sci_to_echoes:
            echoes_code, role = sci_to_echoes[norm_sci]
        elif ss_code in known_entries:
            echoes_code, role = ss_code, "KNOWN"
        elif ss_code in unfam_entries:
            echoes_code, role = ss_code, "UNFAMILIAR"
        else:
            echoes_code, role = "", "OTHER_WG_SPECIES"

        sp_role_map[ss_code] = role
        sp_echoes_code_map[ss_code] = echoes_code

        overlap_rows.append(
            {
                "soundscape_species_code": ss_code,
                "scientific_name": sci,
                "common_name": com,
                "in_echoes_selected_14": role in {"KNOWN", "UNFAMILIAR"},
                "echoes_species_code": echoes_code,
                "echoes_role": role,
                "annotation_boxes": int(ann_counts_by_sp.get(ss_code, 0)),
                "recording_count": int(rec_counts_by_sp.get(ss_code, 0)),
            }
        )

    overlap_df = pd.DataFrame(overlap_rows).sort_values(
        by=["in_echoes_selected_14", "annotation_boxes"], ascending=[False, False]
    ).reset_index(drop=True)

    # Per-recording analysis
    rec_rows: list[dict[str, Any]] = []
    for filename, grp in ann_df.groupby("Filename", sort=True):
        fn_str = str(filename).strip()
        m = SITE_DATE_RE.match(fn_str)
        site_id = m.group(1) if m else fn_str.split("_")[0]
        rec_date = f"{m.group(3)[:4]}-{m.group(3)[4:6]}-{m.group(3)[6:8]}" if m else ""

        sp_codes = sorted(grp["Species eBird Code"].astype(str).str.strip().unique().tolist())
        known_sp = sorted(
            {sp_echoes_code_map[c] for c in sp_codes if sp_role_map.get(c) == "KNOWN"}
        )
        unfam_sp = sorted(
            {sp_echoes_code_map[c] for c in sp_codes if sp_role_map.get(c) == "UNFAMILIAR"}
        )
        intervals = [
            (float(s), float(e), str(c).strip())
            for s, e, c in zip(grp["Start Time (s)"], grp["End Time (s)"], grp["Species eBird Code"])
        ]
        ov = compute_recording_temporal_overlap(intervals)

        # Priority score for representative ~100-recording subset
        priority_score = (
            len(known_sp) * 3.0
            + len(unfam_sp) * 4.5
            + (4.0 if ov["has_temporal_overlap"] else 0.0)
            + min(ov["overlapping_species_pair_count"], 5) * 1.5
            + min(len(sp_codes), 8) * 0.8
        )

        rec_rows.append(
            {
                "filename": fn_str,
                "site_id": site_id,
                "recording_date": rec_date,
                "num_annotations": int(len(grp)),
                "num_species": len(sp_codes),
                "species_codes": ",".join(sp_codes),
                "known_species_present": ",".join(known_sp),
                "num_known_species": len(known_sp),
                "unfamiliar_species_present": ",".join(unfam_sp),
                "num_unfamiliar_species": len(unfam_sp),
                "has_known_species": len(known_sp) > 0,
                "has_unfamiliar_species": len(unfam_sp) > 0,
                "has_multi_species": len(sp_codes) >= 2,
                "has_temporal_overlap": ov["has_temporal_overlap"],
                "overlapping_pair_count": ov["overlapping_pair_count"],
                "overlapping_species_pair_count": ov["overlapping_species_pair_count"],
                "overlap_duration_sec": ov["overlap_duration_sec"],
                "max_concurrent_species": ov["max_concurrent_species"],
                "min_start_sec": round(float(grp["Start Time (s)"].min()), 3),
                "max_end_sec": round(float(grp["End Time (s)"].max()), 3),
                "priority_score": round(priority_score, 3),
            }
        )

    rec_df = pd.DataFrame(rec_rows).sort_values(
        by=["priority_score", "num_annotations", "filename"],
        ascending=[False, False, True],
    ).reset_index(drop=True)

    summary = {
        "source_url": ZENODO_RECORD_URL,
        "total_annotated_recordings": int(len(rec_df)),
        "total_annotation_boxes": int(len(ann_df)),
        "total_species_in_soundscapes": int(len(sp_df)),
        "overlapping_selected_species_count": int(overlap_df["in_echoes_selected_14"].sum()),
        "overlapping_known_species_count": int((overlap_df["echoes_role"] == "KNOWN").sum()),
        "overlapping_unfamiliar_species_count": int((overlap_df["echoes_role"] == "UNFAMILIAR").sum()),
        "recordings_with_known_species": int(rec_df["has_known_species"].sum()),
        "recordings_with_unfamiliar_species": int(rec_df["has_unfamiliar_species"].sum()),
        "recordings_with_multi_species": int(rec_df["has_multi_species"].sum()),
        "recordings_with_temporal_overlap": int(rec_df["has_temporal_overlap"].sum()),
        "unique_site_ids": sorted(rec_df["site_id"].unique().tolist()),
    }
    return rec_df, overlap_df, summary


def select_representative_soundscapes(
    rec_df: pd.DataFrame,
    target_count: int = 100,
    existing_selected: set[str] | None = None,
    include_all_known: bool = False,
) -> pd.DataFrame:
    """Select representative recordings balanced across sites, overlaps, and unfamiliar signals.

    Can preserve previously selected filenames and additionally include every
    recording containing at least one of the 10 known ECHOES species.
    """
    existing_selected = existing_selected or set()
    if len(rec_df) <= target_count and not existing_selected:
        out = rec_df.copy()
        out["selected_for_download"] = True
        return out

    df = rec_df.copy()
    selected_indices: list[int] = []
    used: set[int] = set()

    if existing_selected:
        for idx, row in df.iterrows():
            if str(row["filename"]) in existing_selected:
                selected_indices.append(idx)
                used.add(idx)

    # Round-robin across recording sites using top priority rows per site
    site_groups: dict[str, list[int]] = {}
    for idx, row in df.iterrows():
        site_groups.setdefault(str(row["site_id"]), []).append(idx)

    # First pass: guarantee site diversity + unfamiliar + overlapping calls
    site_names = sorted(site_groups.keys())
    max_per_site = max(6, target_count // max(1, len(site_names)) + 2)
    site_taken: dict[str, int] = defaultdict(int)

    while len(selected_indices) < target_count:
        progressed = False
        for site in site_names:
            if len(selected_indices) >= target_count:
                break
            if site_taken[site] >= max_per_site:
                continue
            for idx in site_groups[site]:
                if idx not in used:
                    selected_indices.append(idx)
                    used.add(idx)
                    site_taken[site] += 1
                    progressed = True
                    break
        if not progressed:
            break

    # Fill any remaining slots up to target_count strictly by overall priority_score
    if len(selected_indices) < target_count:
        for idx in df.index:
            if len(selected_indices) >= target_count:
                break
            if idx not in used:
                selected_indices.append(idx)
                used.add(idx)

    # Corrective pass: ensure every recording containing a known species is included
    if include_all_known:
        for idx, row in df.iterrows():
            if bool(row.get("has_known_species", False)) and idx not in used:
                selected_indices.append(idx)
                used.add(idx)

    selected_set = set(selected_indices)
    df["selected_for_download"] = [i in selected_set for i in df.index]
    return df


def selectively_extract_soundscapes(
    soundscape_df: pd.DataFrame,
    zenodo_record: dict[str, Any],
    audio_dir: Path,
    project_root: Path,
) -> pd.DataFrame:
    """Selectively download target soundscapes from Zenodo soundscape_data.zip via HTTP Range."""
    audio_dir.mkdir(parents=True, exist_ok=True)
    zip_info = next(
        (f for f in zenodo_record.get("files", []) if f.get("key") == "soundscape_data.zip"),
        None,
    )
    if zip_info is None:
        raise RuntimeError("soundscape_data.zip not found in Zenodo record metadata")

    target_df = soundscape_df[soundscape_df["selected_for_download"]].copy()
    target_names = set(target_df["filename"].astype(str).tolist())

    # Check which target files already exist & validate locally before touching remote ZIP
    status_by_fn: dict[str, dict[str, Any]] = {}
    need_remote: set[str] = set()
    for fn in target_names:
        dest = audio_dir / Path(fn).name
        if dest.is_file() and dest.stat().st_size > 0:
            check = validate_audio_file(dest)
            if check["valid"]:
                status_by_fn[fn] = {
                    "local_path": dest.relative_to(project_root).as_posix(),
                    "validation_status": "VALID",
                    "duration_sec": check["duration_sec"],
                    "sample_rate": check["sample_rate"],
                    "channels": check["channels"],
                    "file_size_bytes": check["file_size_bytes"],
                    "sha256": check["sha256"],
                    "download_status": "SKIPPED_EXISTING_VALID",
                }
                continue
        need_remote.add(fn)

    if need_remote:
        range_stream = HttpRangeFile(
            url=zip_info["links"]["self"],
            total_size=int(zip_info["size"]),
            block_size=4_194_304,
            timeout_sec=45.0,
        )
        with zipfile.ZipFile(range_stream, "r") as zf:
            member_lookup = {
                Path(name).name: name
                for name in zf.namelist()
                if not name.endswith("/")
            }
            for fn in tqdm(sorted(need_remote), desc="Selective Zenodo soundscapes"):
                basename = Path(fn).name
                member = member_lookup.get(basename)
                if member is None:
                    status_by_fn[fn] = {
                        "local_path": "",
                        "validation_status": "MISSING_IN_ZIP",
                        "duration_sec": None,
                        "sample_rate": None,
                        "channels": None,
                        "file_size_bytes": 0,
                        "sha256": "",
                        "download_status": "FAILED",
                    }
                    continue
                dest = audio_dir / basename
                tmp_dest = dest.with_suffix(dest.suffix + ".part")
                with zf.open(member) as src, tmp_dest.open("wb") as dst:
                    while chunk := src.read(1 << 16):
                        dst.write(chunk)
                check = validate_audio_file(tmp_dest)
                if check["valid"]:
                    tmp_dest.replace(dest)
                    status_by_fn[fn] = {
                        "local_path": dest.relative_to(project_root).as_posix(),
                        "validation_status": "VALID",
                        "duration_sec": check["duration_sec"],
                        "sample_rate": check["sample_rate"],
                        "channels": check["channels"],
                        "file_size_bytes": check["file_size_bytes"],
                        "sha256": check["sha256"],
                        "download_status": "DOWNLOADED_RANGE",
                    }
                else:
                    tmp_dest.unlink(missing_ok=True)
                    status_by_fn[fn] = {
                        "local_path": "",
                        "validation_status": "CORRUPT",
                        "duration_sec": None,
                        "sample_rate": None,
                        "channels": None,
                        "file_size_bytes": 0,
                        "sha256": "",
                        "download_status": "FAILED",
                    }

    out = soundscape_df.copy()
    out["local_path"] = out["filename"].map(lambda f: status_by_fn.get(f, {}).get("local_path", ""))
    out["validation_status"] = out["filename"].map(
        lambda f: status_by_fn.get(f, {}).get("validation_status", "METADATA_ONLY")
    )
    out["download_status"] = out["filename"].map(
        lambda f: status_by_fn.get(f, {}).get("download_status", "NOT_SELECTED")
    )
    out["duration_sec"] = out["filename"].map(lambda f: status_by_fn.get(f, {}).get("duration_sec"))
    out["sample_rate"] = out["filename"].map(lambda f: status_by_fn.get(f, {}).get("sample_rate"))
    out["channels"] = out["filename"].map(lambda f: status_by_fn.get(f, {}).get("channels"))
    out["file_size_bytes"] = out["filename"].map(lambda f: status_by_fn.get(f, {}).get("file_size_bytes", 0))
    out["sha256"] = out["filename"].map(lambda f: status_by_fn.get(f, {}).get("sha256", ""))
    return out
