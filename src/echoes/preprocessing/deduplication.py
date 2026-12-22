"""Duplicate, near-duplicate, and label-conflict detection across all modalities."""

from __future__ import annotations

from pathlib import Path
import json
import re
from typing import Any

import numpy as np
import pandas as pd
import soundfile as sf

XC_URL_RE = re.compile(r"xeno-canto\.org/(\d+)")
INAT_URL_RE = re.compile(r"inaturalist\.org/observations/(\d+)")


class _UnionFind:
    """Disjoint-set helper to build connected duplicate/leakage groups."""

    def __init__(self, items: list[str]) -> None:
        self.parent = {x: x for x in items}

    def find(self, x: str) -> str:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb


def canonicalize_source_url(url: Any) -> str:
    """Normalize Xeno-canto and iNaturalist URLs (strips www., trailing slashes, scheme variance)."""
    if url is None or (isinstance(url, float) and np.isnan(url)):
        return ""
    text = str(url).strip().lower().rstrip("/")
    if not text:
        return ""
    m_xc = XC_URL_RE.search(text)
    if m_xc:
        return f"https://www.xeno-canto.org/{m_xc.group(1)}"
    m_inat = INAT_URL_RE.search(text)
    if m_inat:
        return f"https://www.inaturalist.org/observations/{m_inat.group(1)}"
    return text


def _waveform_pearson_corr(path_a: Path, path_b: Path, max_samples: int = 320000) -> float | None:
    """Compute time-domain waveform correlation for candidate near-duplicate audio pairs."""
    if not path_a.is_file() or not path_b.is_file():
        return None
    try:
        xa, sra = sf.read(str(path_a), dtype="float32", always_2d=True)
        xb, srb = sf.read(str(path_b), dtype="float32", always_2d=True)
        if sra != srb:
            return None
        ma = xa.mean(axis=1)[:max_samples]
        mb = xb.mean(axis=1)[:max_samples]
        n = min(ma.size, mb.size)
        if n < 100 or ma[:n].std() < 1e-8 or mb[:n].std() < 1e-8:
            return None
        return float(np.corrcoef(ma[:n], mb[:n])[0, 1])
    except Exception:
        return None


def detect_duplicates_and_conflicts(
    audio_qa_df: pd.DataFrame,
    image_qa_df: pd.DataFrame,
    phash_max_hamming: int = 4,
    audio_cos_threshold: float = 0.996,
    audio_dur_tol_sec: float = 0.10,
    project_root: Path | None = None,
    min_waveform_corr: float = 0.85,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, dict[str, Any]]]:
    """Detect exact duplicates, near-duplicates, canonical URL/ID overlaps, and label conflicts.

    Returns:
        duplicate_analysis_df: Pairwise / group duplicate findings across audio and images.
        label_conflicts_df: Explicit multi-label / conflicting-primary-label findings (e.g., XC503389).
        per_obs_annotations: Mapping observation_id -> duplicate_group_id, duplicate_flags, has_label_conflict.
    """
    all_obs_ids = (
        list(audio_qa_df["observation_id"].astype(str))
        + list(image_qa_df["observation_id"].astype(str))
    )
    uf = _UnionFind(all_obs_ids)
    obs_meta: dict[str, dict[str, Any]] = {}
    dup_records: list[dict[str, Any]] = []
    conflict_records: list[dict[str, Any]] = []
    obs_flags: dict[str, set[str]] = {oid: set() for oid in all_obs_ids}
    obs_conflicts: dict[str, list[str]] = {oid: [] for oid in all_obs_ids}

    for _, r in audio_qa_df.iterrows():
        oid = str(r["observation_id"])
        obs_meta[oid] = {
            "modality": "audio",
            "dataset_source": r.get("dataset_source"),
            "species_code": r.get("species_code"),
            "observation_role": r.get("observation_role"),
            "source_identifier": str(r.get("source_identifier") or ""),
            "canonical_url": canonicalize_source_url(r.get("recording_url")),
            "contributor": str(r.get("contributor") or ""),
            "sha256": str(r.get("sha256") or ""),
            "duration_sec": float(r.get("duration_sec") or 0.0),
        }

    for _, r in image_qa_df.iterrows():
        oid = str(r["observation_id"])
        obs_meta[oid] = {
            "modality": "image",
            "dataset_source": r.get("dataset_source"),
            "species_code": r.get("species_code"),
            "observation_role": r.get("observation_role"),
            "source_identifier": str(r.get("source_identifier") or ""),
            "canonical_url": canonicalize_source_url(r.get("observation_url")),
            "contributor": str(r.get("contributor_id") or r.get("contributor") or ""),
            "sha256": str(r.get("sha256") or ""),
            "phash": str(r.get("phash") or ""),
        }

    def _record_pair(
        oid_a: str,
        oid_b: str,
        match_type: str,
        similarity_detail: str,
    ) -> None:
        uf.union(oid_a, oid_b)
        obs_flags[oid_a].add(match_type)
        obs_flags[oid_b].add(match_type)
        ma, mb = obs_meta[oid_a], obs_meta[oid_b]
        same_sp = (ma.get("species_code") == mb.get("species_code"))
        dup_records.append(
            {
                "obs_id_a": oid_a,
                "obs_id_b": oid_b,
                "modality": ma["modality"],
                "match_type": match_type,
                "similarity_detail": similarity_detail,
                "species_a": ma.get("species_code"),
                "species_b": mb.get("species_code"),
                "same_species_label": same_sp,
                "source_id_a": ma.get("source_identifier"),
                "source_id_b": mb.get("source_identifier"),
            }
        )
        # If two primary-labelled species observations represent the same underlying source/media with DIFFERENT labels
        if (
            not same_sp
            and pd.notna(ma.get("species_code"))
            and pd.notna(mb.get("species_code"))
            and ma.get("species_code") != mb.get("species_code")
        ):
            reason = f"PRIMARY_LABEL_CONFLICT:{match_type}:{ma['species_code']}_vs_{mb['species_code']}"
            obs_conflicts[oid_a].append(reason)
            obs_conflicts[oid_b].append(reason)
            conflict_records.append(
                {
                    "obs_id_a": oid_a,
                    "obs_id_b": oid_b,
                    "source_identifier": ma.get("source_identifier") or mb.get("source_identifier"),
                    "species_a": ma.get("species_code"),
                    "species_b": mb.get("species_code"),
                    "conflict_type": reason,
                    "similarity_detail": similarity_detail,
                    "resolution": "QUARANTINE_OUTSIDE_CLEAN_SINGLE_LABEL_SPLITS",
                }
            )

    # 1. Exact SHA-256 hash matches across all media
    sha_buckets: dict[str, list[str]] = {}
    for oid, meta in obs_meta.items():
        s = meta["sha256"]
        if s:
            sha_buckets.setdefault(s, []).append(oid)
    for sha, oids in sha_buckets.items():
        if len(oids) > 1:
            base = oids[0]
            for other in oids[1:]:
                _record_pair(base, other, "EXACT_SHA256_DUPLICATE", f"sha256={sha[:16]}")

    # 2. BirdCLEF / Xeno-canto source_identifier & canonical URL duplicates (catches XC503389!)
    src_buckets: dict[str, list[str]] = {}
    url_buckets: dict[str, list[str]] = {}
    for _, r in audio_qa_df.iterrows():
        oid = str(r["observation_id"])
        src_id = str(r.get("source_identifier") or "").strip()
        if r.get("dataset_source") == "BirdCLEF-2024" and src_id:
            src_buckets.setdefault(src_id, []).append(oid)
        cu = canonicalize_source_url(r.get("recording_url"))
        if cu:
            url_buckets.setdefault(cu, []).append(oid)

    seen_pairs: set[tuple[str, str]] = set()
    for buckets, label in ((src_buckets, "SOURCE_ID_DUPLICATE"), (url_buckets, "CANONICAL_URL_DUPLICATE")):
        for key, oids in buckets.items():
            if len(oids) > 1:
                base = oids[0]
                for other in oids[1:]:
                    pair = (min(base, other), max(base, other))
                    if pair not in seen_pairs:
                        seen_pairs.add(pair)
                        _record_pair(base, other, label, f"key={key}")

    # 3. Audio acoustic fingerprint similarity (only compare recordings within duration tolerance & BirdCLEF)
    bc_aud = audio_qa_df[
        (audio_qa_df["dataset_source"] == "BirdCLEF-2024")
        & (audio_qa_df["decoding_status"] == "OK")
    ].reset_index(drop=True)
    if len(bc_aud) > 1:
        durs = bc_aud["duration_sec"].to_numpy(dtype=np.float64)
        fps = np.vstack([np.array(json.loads(s), dtype=np.float64) for s in bc_aud["acoustic_fingerprint_json"]])
        rms_vals = bc_aud["rms_energy"].to_numpy(dtype=np.float64)
        oids_bc = bc_aud["observation_id"].astype(str).tolist()
        order = np.argsort(durs)
        for pos_i in range(len(order)):
            i = int(order[pos_i])
            dur_i = durs[i]
            if dur_i <= 0:
                continue
            for pos_j in range(pos_i + 1, len(order)):
                j = int(order[pos_j])
                if durs[j] - dur_i > audio_dur_tol_sec:
                    break
                # RMS within 5% and cosine similarity >= audio_cos_threshold
                if max(rms_vals[i], rms_vals[j]) > 0:
                    rms_ratio = min(rms_vals[i], rms_vals[j]) / max(rms_vals[i], rms_vals[j])
                    if rms_ratio < 0.92:
                        continue
                cos_sim = float(np.dot(fps[i], fps[j]))
                if cos_sim >= audio_cos_threshold:
                    pair = (min(oids_bc[i], oids_bc[j]), max(oids_bc[i], oids_bc[j]))
                    if pair not in seen_pairs:
                        detail = f"dur={dur_i:.3f}s,cos={cos_sim:.5f}"
                        if project_root is not None:
                            pa = project_root / str(bc_aud.at[i, "local_path"])
                            pb = project_root / str(bc_aud.at[j, "local_path"])
                            corr = _waveform_pearson_corr(pa, pb)
                            if corr is not None and corr < min_waveform_corr:
                                continue
                            if corr is not None:
                                detail += f",wave_corr={corr:.5f}"
                        seen_pairs.add(pair)
                        _record_pair(
                            pair[0],
                            pair[1],
                            "AUDIO_FINGERPRINT_NEAR_DUPLICATE",
                            detail,
                        )

    # 4. Image perceptual hash (pHash) near-duplicate check via fast uint64 XOR
    valid_imgs = image_qa_df[image_qa_df["phash"].astype(str).str.len() == 16].reset_index(drop=True)
    if len(valid_imgs) > 1:
        ph_ints = np.array([int(h, 16) for h in valid_imgs["phash"]], dtype=np.uint64)
        img_oids = valid_imgs["observation_id"].astype(str).tolist()
        img_srcs = valid_imgs["dataset_source"].astype(str).tolist()
        for i in range(len(ph_ints)):
            xor_vals = ph_ints[i + 1 :] ^ ph_ints[i]
            if xor_vals.size == 0:
                continue
            # Vectorized popcount via bit shifts
            # Using numpy unpackbits over uint8 view -> sum across 8 bytes
            xor_bytes = xor_vals.view(np.uint8).reshape(-1, 8)
            bits = np.unpackbits(xor_bytes, axis=1).sum(axis=1)
            hit_idxs = np.where(bits <= phash_max_hamming)[0]
            for rel_j in hit_idxs:
                j = i + 1 + int(rel_j)
                # Only link within same dataset_source unless distance == 0
                dist = int(bits[rel_j])
                if dist == 0 or img_srcs[i] == img_srcs[j]:
                    pair = (min(img_oids[i], img_oids[j]), max(img_oids[i], img_oids[j]))
                    if pair not in seen_pairs:
                        seen_pairs.add(pair)
                        _record_pair(
                            pair[0],
                            pair[1],
                            "IMAGE_PHASH_NEAR_DUPLICATE",
                            f"phash_hamming={dist}",
                        )

    # 5. Also capture quarantined unfamiliar secondary-label overlap items in label_conflicts_df
    for _, r in audio_qa_df.iterrows():
        if r.get("observation_role") == "QUARANTINED":
            oid = str(r["observation_id"])
            conflict_records.append(
                {
                    "obs_id_a": oid,
                    "obs_id_b": "",
                    "source_identifier": str(r.get("source_identifier") or ""),
                    "species_a": r.get("species_code"),
                    "species_b": str(r.get("secondary_labels") or ""),
                    "conflict_type": "SECONDARY_LABEL_UNFAMILIAR_OVERLAP",
                    "similarity_detail": f"secondary={r.get('secondary_labels')}",
                    "resolution": "QUARANTINED_EXCLUDED_FROM_KNOWN_SPLITS",
                }
            )

    # Assign stable duplicate_group_id for connected components of size > 1
    comp_members: dict[str, list[str]] = {}
    for oid in all_obs_ids:
        root = uf.find(oid)
        comp_members.setdefault(root, []).append(oid)

    per_obs_annotations: dict[str, dict[str, Any]] = {}
    for root, members in comp_members.items():
        is_dup_group = len(members) > 1
        dup_gid = f"dup_{root}" if is_dup_group else ""
        for oid in members:
            per_obs_annotations[oid] = {
                "duplicate_group_id": dup_gid,
                "is_in_duplicate_group": is_dup_group,
                "duplicate_flags": sorted(obs_flags[oid]),
                "has_label_conflict": bool(obs_conflicts[oid]),
                "label_conflict_reasons": ";".join(sorted(set(obs_conflicts[oid]))),
            }

    dup_df = pd.DataFrame(dup_records)
    if dup_df.empty:
        dup_df = pd.DataFrame(
            columns=[
                "obs_id_a",
                "obs_id_b",
                "modality",
                "match_type",
                "similarity_detail",
                "species_a",
                "species_b",
                "same_species_label",
                "source_id_a",
                "source_id_b",
            ]
        )

    conf_df = pd.DataFrame(conflict_records)
    if conf_df.empty:
        conf_df = pd.DataFrame(
            columns=[
                "obs_id_a",
                "obs_id_b",
                "source_identifier",
                "species_a",
                "species_b",
                "conflict_type",
                "similarity_detail",
                "resolution",
            ]
        )

    return dup_df, conf_df, per_obs_annotations
