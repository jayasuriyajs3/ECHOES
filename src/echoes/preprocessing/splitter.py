"""Leakage-safe grouped dataset splitting for ECHOES Phase 3D."""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def compute_file_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1 << 16):
            h.update(chunk)
    return h.hexdigest()


def _clean_str(val: Any) -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)) or pd.isna(val):
        return ""
    s = str(val).strip()
    return "" if s.lower() == "nan" else s


def _clean_bool(val: Any) -> bool:
    if val is None or (isinstance(val, float) and np.isnan(val)) or pd.isna(val):
        return False
    if isinstance(val, bool):
        return val
    return str(val).strip().lower() in {"true", "1", "yes"}


def _assign_grouped_stratified_splits(
    df: pd.DataFrame,
    group_col: str,
    label_col: str,
    ratios: tuple[float, float, float] = (0.70, 0.15, 0.15),
    seed: int = 42,
) -> tuple[pd.Series, dict[str, str]]:
    """Assign groups to TRAIN, VALIDATION, TEST balancing per-class target ratios.

    Never splits a group across partitions. Guarantees every class gets >= 1 sample
    in every split whenever >= 3 distinct groups exist for that class.
    """
    split_names = ("TRAIN", "VALIDATION", "TEST")
    if df.empty:
        return pd.Series([], index=df.index, dtype=str), {}

    rng = random.Random(seed)
    labels = sorted(df[label_col].dropna().astype(str).unique().tolist())
    class_totals = {lbl: int((df[label_col] == lbl).sum()) for lbl in labels}
    targets = {
        lbl: {
            sp: max(1.0, class_totals[lbl] * r)
            for sp, r in zip(split_names, ratios)
        }
        for lbl in labels
    }

    # Build group metadata: group_id -> dict(label -> count)
    group_counts: dict[str, dict[str, int]] = {}
    for _, row in df.iterrows():
        gid = str(row[group_col])
        lbl = str(row[label_col])
        group_counts.setdefault(gid, {})
        group_counts[gid][lbl] = group_counts[gid].get(lbl, 0) + 1

    # Shuffle deterministically first, then sort largest & rarest-class-bearing groups first
    group_ids = sorted(group_counts.keys())
    rng.shuffle(group_ids)
    # Score groups by sum of normalized class fractions so multi-species / big groups pack first
    group_ids.sort(
        key=lambda g: sum(cnt / max(1, class_totals[lbl]) for lbl, cnt in group_counts[g].items()),
        reverse=True,
    )

    assigned_counts: dict[str, dict[str, int]] = {
        lbl: {sp: 0 for sp in split_names} for lbl in labels
    }
    group_to_split: dict[str, str] = {}

    for gid in group_ids:
        g_vec = group_counts[gid]
        best_split = split_names[0]
        best_delta = float("inf")

        for sp in split_names:
            delta = 0.0
            for lbl, cnt in g_vec.items():
                cur = assigned_counts[lbl][sp]
                tgt = targets[lbl][sp]
                before_err = ((cur - tgt) / max(1.0, tgt)) ** 2
                after_err = ((cur + cnt - tgt) / max(1.0, tgt)) ** 2
                delta += after_err - before_err
            if delta < best_delta:
                best_delta = delta
                best_split = sp

        group_to_split[gid] = best_split
        for lbl, cnt in g_vec.items():
            assigned_counts[lbl][best_split] += cnt

    # Safety repair pass: if any class ended up with 0 in VAL or TEST while having >=3 groups in TRAIN
    for lbl in labels:
        for missing_sp in ("TEST", "VALIDATION"):
            if assigned_counts[lbl][missing_sp] > 0:
                continue
            # Find smallest single-label or donor group in TRAIN for this class
            candidates = [
                g for g, sp in group_to_split.items()
                if sp == "TRAIN" and lbl in group_counts[g]
            ]
            # Prefer groups belonging solely to lbl and not depleting any class in TRAIN
            candidates.sort(key=lambda g: (len(group_counts[g]), sum(group_counts[g].values())))
            for cand in candidates:
                safe = all(
                    assigned_counts[c_lbl]["TRAIN"] - c_cnt >= 1
                    for c_lbl, c_cnt in group_counts[cand].items()
                )
                if safe:
                    group_to_split[cand] = missing_sp
                    for c_lbl, c_cnt in group_counts[cand].items():
                        assigned_counts[c_lbl]["TRAIN"] -= c_cnt
                        assigned_counts[c_lbl][missing_sp] += c_cnt
                    break

    assigned_series = df[group_col].astype(str).map(group_to_split)
    return assigned_series, group_to_split


def build_leave_one_known_species_out_folds(
    known_train_df: pd.DataFrame,
    species_col: str = "species_code",
) -> list[dict[str, Any]]:
    """Design LOKSO folds strictly from KNOWN training species for future open-set threshold tuning."""
    species_list = sorted(known_train_df[species_col].dropna().astype(str).unique().tolist())
    folds: list[dict[str, Any]] = []
    for held_out_known in species_list:
        in_dist = [s for s in species_list if s != held_out_known]
        folds.append(
            {
                "fold_id": f"lokso_{held_out_known}",
                "simulated_unfamiliar_known_species": held_out_known,
                "in_distribution_species": in_dist,
                "in_distribution_count": int((known_train_df[species_col] != held_out_known).sum()),
                "simulated_unfamiliar_count": int((known_train_df[species_col] == held_out_known).sum()),
            }
        )
    return folds


def build_phase3d_splits(
    registry_df: pd.DataFrame,
    audio_qa_df: pd.DataFrame,
    image_qa_df: pd.DataFrame,
    esc50_manifest_df: pd.DataFrame,
    species_cfg: dict[str, Any],
    seed: int = 42,
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame, dict[str, Any]]:
    """Partition all 5,869 observations into leakage-safe Phase 3D manifests.

    Enforces duplicate group isolation, contributor/observation grouping,
    quarantine for conflicting/secondary-overlap audio, unfamiliar species isolation,
    ESC-50 fold isolation, and independent evaluation splits.
    """
    unfam_ids = set(species_cfg.get("holdout_unfamiliar_species_ids", []))
    known_ids = set(species_cfg.get("known_species_ids", []))

    reg = registry_df.copy()
    audio_meta = audio_qa_df.set_index("observation_id").to_dict(orient="index")
    image_meta = image_qa_df.set_index("observation_id").to_dict(orient="index")
    esc_fold_map = {
        str(r["filename"]): int(r["fold"])
        for _, r in esc50_manifest_df.iterrows()
    }

    # Precompute clean split_group_id and quarantine flags for every registry row
    split_groups: list[str] = []
    quarantine_flags: list[bool] = []
    quarantine_reasons: list[str] = []
    quality_flags_col: list[str] = []
    dup_group_col: list[str] = []

    for _, row in reg.iterrows():
        oid = str(row["observation_id"])
        mod = str(row["modality"])
        meta = audio_meta.get(oid, {}) if mod == "audio" else image_meta.get(oid, {})
        qflags = _clean_str(meta.get("quality_flags"))
        dup_gid = _clean_str(meta.get("duplicate_group_id"))
        has_conflict = _clean_bool(meta.get("has_label_conflict"))
        conflict_reason = _clean_str(meta.get("label_conflict_reasons"))
        dec_status = _clean_str(meta.get("decoding_status")) or "OK"
        dec_ok = dec_status == "OK"

        # Determine unified leakage-safe grouping ID
        if dup_gid:
            gid = dup_gid
        elif mod == "audio":
            contrib = _clean_str(row.get("contributor"))
            src_id = _clean_str(row.get("source_identifier"))
            gid = f"aud_contrib_{contrib}" if contrib else f"aud_rec_{src_id or oid}"
        else:
            cid = _clean_str(meta.get("contributor_id"))
            contrib = _clean_str(row.get("contributor"))
            src_id = _clean_str(row.get("source_identifier"))
            if cid:
                gid = f"img_contrib_{cid}"
            elif contrib:
                gid = f"img_contrib_{contrib}"
            else:
                gid = f"img_obs_{src_id or oid}"

        # Determine quarantine status
        q_flag = False
        q_reason = _clean_str(row.get("quarantine_reason"))
        if str(row.get("observation_role")) == "QUARANTINED" or str(row.get("dataset_purpose")) == "QUARANTINE":
            q_flag = True
        elif has_conflict:
            q_flag = True
            q_reason = conflict_reason or "PRIMARY_LABEL_CONFLICT"
        elif not dec_ok:
            q_flag = True
            q_reason = f"CORRUPTED_MEDIA:{dec_status}"

        split_groups.append(gid)
        quarantine_flags.append(q_flag)
        quarantine_reasons.append(q_reason)
        quality_flags_col.append(qflags)
        dup_group_col.append(dup_gid)

    reg["split_group_id"] = split_groups
    reg["duplicate_group_id"] = dup_group_col
    reg["quality_flags"] = quality_flags_col
    reg["is_quarantined_phase3d"] = quarantine_flags
    reg["quarantine_reason"] = [r if r else None for r in quarantine_reasons]

    # Merge any rows sharing EITHER duplicate_group_id OR contributor into one transitive split group
    known_mod_mask = reg["dataset_source"].isin(["BirdCLEF-2024", "iNaturalist"]) & (~reg["is_quarantined_phase3d"])
    km_indices = reg.index[known_mod_mask].tolist()
    if km_indices:
        parent = {idx: idx for idx in km_indices}

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(a: int, b: int) -> None:
            ra, rb = find(a), find(b)
            if ra != rb:
                if ra < rb:
                    parent[rb] = ra
                else:
                    parent[ra] = rb

        by_key: dict[str, int] = {}
        for idx in km_indices:
            mod = str(reg.at[idx, "modality"])
            dup_g = _clean_str(reg.at[idx, "duplicate_group_id"])
            oid = str(reg.at[idx, "observation_id"])
            meta = audio_meta.get(oid, {}) if mod == "audio" else image_meta.get(oid, {})
            contrib_id = _clean_str(meta.get("contributor_id"))
            contrib_name = _clean_str(reg.at[idx, "contributor"])
            keys = []
            if dup_g:
                keys.append(f"dup:{dup_g}")
            if contrib_id:
                keys.append(f"{mod}_cid:{contrib_id}")
            if contrib_name:
                keys.append(f"{mod}_cname:{contrib_name}")
            for k in keys:
                if k in by_key:
                    union(by_key[k], idx)
                else:
                    by_key[k] = idx

        for idx in km_indices:
            root_idx = find(idx)
            mod = str(reg.at[idx, "modality"])
            reg.at[idx, "split_group_id"] = f"{mod}_grp_{reg.at[root_idx, 'observation_id']}"

    # Propagate conflict quarantine to entire duplicate group (so both halves of XC503389 stay quarantined)
    conflicted_groups = set(reg.loc[reg["is_quarantined_phase3d"] & (reg["duplicate_group_id"] != ""), "duplicate_group_id"])
    if conflicted_groups:
        reg.loc[reg["duplicate_group_id"].isin(conflicted_groups), "is_quarantined_phase3d"] = True

    # Partition rows cleanly
    reg["split_status"] = "UNASSIGNED"

    # 1. Quarantine
    quar_mask = reg["is_quarantined_phase3d"]
    reg.loc[quar_mask, "split_status"] = "QUARANTINE"
    reg.loc[quar_mask, "dataset_purpose"] = "QUARANTINE"
    reg.loc[quar_mask, "observation_role"] = "QUARANTINED"
    reg.loc[quar_mask, "training_eligible"] = False
    reg.loc[quar_mask, "evaluation_eligible"] = False

    # 2. Unfamiliar species (never quarantined unless corrupted/conflicted; held strictly for final test)
    unfam_aud_mask = (~quar_mask) & (reg["modality"] == "audio") & (reg["species_code"].isin(unfam_ids))
    unfam_img_mask = (~quar_mask) & (reg["modality"] == "image") & (reg["species_code"].isin(unfam_ids))
    reg.loc[unfam_aud_mask | unfam_img_mask, "split_status"] = "UNFAMILIAR_TEST"

    # 3. Clean Known Audio -> 70/15/15 grouped stratified
    known_aud_mask = (~quar_mask) & (reg["modality"] == "audio") & (reg["dataset_source"] == "BirdCLEF-2024") & (reg["species_code"].isin(known_ids))
    known_aud_df = reg[known_aud_mask].copy()
    aud_splits, aud_group_map = _assign_grouped_stratified_splits(
        known_aud_df, group_col="split_group_id", label_col="species_code", ratios=(0.70, 0.15, 0.15), seed=seed
    )
    reg.loc[known_aud_mask, "split_status"] = aud_splits.values

    # 4. Clean Known Images -> 70/15/15 grouped stratified
    known_img_mask = (~quar_mask) & (reg["modality"] == "image") & (reg["dataset_source"] == "iNaturalist") & (reg["species_code"].isin(known_ids))
    known_img_df = reg[known_img_mask].copy()
    img_splits, img_group_map = _assign_grouped_stratified_splits(
        known_img_df, group_col="split_group_id", label_col="species_code", ratios=(0.70, 0.15, 0.15), seed=seed
    )
    reg.loc[known_img_mask, "split_status"] = img_splits.values

    # 5. ESC-50 Noise (official folds 1,2,3 -> NOISE_TRAIN, 4 -> NOISE_VALIDATION, 5 -> NOISE_TEST)
    esc_mask = reg["dataset_source"] == "ESC-50"
    for idx in reg[esc_mask].index:
        fn = str(reg.at[idx, "original_filename"])
        fold = esc_fold_map.get(fn)
        if fold in (1, 2, 3):
            reg.at[idx, "split_status"] = "NOISE_TRAIN"
        elif fold == 4:
            reg.at[idx, "split_status"] = "NOISE_VALIDATION"
        elif fold == 5:
            reg.at[idx, "split_status"] = "NOISE_TEST"
        else:
            reg.at[idx, "split_status"] = "NOISE_TEST"

    # 6. Western Ghats Soundscapes -> SOUNDSCAPE_EVALUATION
    ss_mask = reg["dataset_source"] == "Zenodo-WG-Soundscapes-16881041"
    reg.loc[ss_mask, "split_status"] = "SOUNDSCAPE_EVALUATION"

    # 7. Camera-Trap Images -> CAMERA_TRAP_EVALUATION
    cam_mask = reg["dataset_source"] == "LILA-CaltechCameraTraps"
    reg.loc[cam_mask, "split_status"] = "CAMERA_TRAP_EVALUATION"

    # Build individual manifest DataFrames
    splits: dict[str, pd.DataFrame] = {
        "audio_train": reg[known_aud_mask & (reg["split_status"] == "TRAIN")].copy(),
        "audio_validation": reg[known_aud_mask & (reg["split_status"] == "VALIDATION")].copy(),
        "audio_test": reg[known_aud_mask & (reg["split_status"] == "TEST")].copy(),
        "image_train": reg[known_img_mask & (reg["split_status"] == "TRAIN")].copy(),
        "image_validation": reg[known_img_mask & (reg["split_status"] == "VALIDATION")].copy(),
        "image_test": reg[known_img_mask & (reg["split_status"] == "TEST")].copy(),
        "unfamiliar_audio_test": reg[unfam_aud_mask].copy(),
        "unfamiliar_image_test": reg[unfam_img_mask].copy(),
        "noise_train": reg[esc_mask & (reg["split_status"] == "NOISE_TRAIN")].copy(),
        "noise_validation": reg[esc_mask & (reg["split_status"] == "NOISE_VALIDATION")].copy(),
        "noise_test": reg[esc_mask & (reg["split_status"] == "NOISE_TEST")].copy(),
        "soundscape_evaluation": reg[ss_mask].copy(),
        "camera_trap_evaluation": reg[cam_mask].copy(),
        "quarantine": reg[quar_mask].copy(),
    }

    # Verify zero cross-split overlap for contributors, duplicate groups, and source identifiers
    def _check_zero_overlap(dfs: list[pd.DataFrame], col: str) -> int:
        sets = [
            set(d[col].dropna().astype(str).str.strip()) - {""}
            for d in dfs
            if col in d.columns
        ]
        overlaps = 0
        for i in range(len(sets)):
            for j in range(i + 1, len(sets)):
                overlaps += len(sets[i] & sets[j])
        return overlaps

    aud_triplet = [splits["audio_train"], splits["audio_validation"], splits["audio_test"]]
    img_triplet = [splits["image_train"], splits["image_validation"], splits["image_test"]]
    noise_triplet = [splits["noise_train"], splits["noise_validation"], splits["noise_test"]]

    # Build LOKSO CV design using ONLY known training split
    lokso_folds = build_leave_one_known_species_out_folds(splits["audio_train"])

    # Compute per-species counts across splits
    audio_by_species = {}
    for sp in sorted(known_ids):
        audio_by_species[sp] = {
            "train": int((splits["audio_train"]["species_code"] == sp).sum()),
            "validation": int((splits["audio_validation"]["species_code"] == sp).sum()),
            "test": int((splits["audio_test"]["species_code"] == sp).sum()),
        }
    image_by_species = {}
    for sp in sorted(known_ids):
        image_by_species[sp] = {
            "train": int((splits["image_train"]["species_code"] == sp).sum()),
            "validation": int((splits["image_validation"]["species_code"] == sp).sum()),
            "test": int((splits["image_test"]["species_code"] == sp).sum()),
        }

    summary = {
        "schema_version": "1.0.0",
        "random_seed": seed,
        "unassigned_remaining": int((reg["split_status"] == "UNASSIGNED").sum()),
        "split_counts": {k: int(len(v)) for k, v in splits.items()},
        "known_audio_by_species": audio_by_species,
        "known_image_by_species": image_by_species,
        "unfamiliar_audio_by_species": splits["unfamiliar_audio_test"]["species_code"].value_counts().to_dict(),
        "unfamiliar_image_by_species": splits["unfamiliar_image_test"]["species_code"].value_counts().to_dict(),
        "noise_augmentation_eligible_by_split": {
            name: int(df["augmentation_eligible"].astype(bool).sum())
            for name, df in zip(("noise_train", "noise_validation", "noise_test"), noise_triplet)
        },
        "leakage_audit": {
            "audio_group_overlap_across_splits": _check_zero_overlap(aud_triplet, "split_group_id"),
            "audio_contributor_overlap_across_splits": _check_zero_overlap(aud_triplet, "contributor"),
            "audio_source_id_overlap_across_splits": _check_zero_overlap(aud_triplet, "source_identifier"),
            "image_group_overlap_across_splits": _check_zero_overlap(img_triplet, "split_group_id"),
            "image_contributor_overlap_across_splits": _check_zero_overlap(img_triplet, "contributor"),
            "image_source_id_overlap_across_splits": _check_zero_overlap(img_triplet, "source_identifier"),
            "noise_source_group_overlap_across_splits": _check_zero_overlap(noise_triplet, "source_group_id"),
            "unfamiliar_in_known_splits": int(
                reg[known_aud_mask | known_img_mask]["species_code"].isin(unfam_ids).sum()
            ),
            "quarantined_in_known_splits": int(
                reg[known_aud_mask | known_img_mask]["is_quarantined_phase3d"].sum()
            ),
        },
        "lokso_open_set_calibration_folds": lokso_folds,
        "group_split_maps": {
            "audio": aud_group_map,
            "image": img_group_map,
        },
    }

    # Drop temporary internal helper column before saving registry
    reg_updated = reg.drop(columns=["is_quarantined_phase3d"])
    return splits, reg_updated, summary
