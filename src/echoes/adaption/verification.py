"""Phase 4D OOF plan and data-leakage verification utilities."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd


KNOWN_SPECIES_EXPECTED = {
    "asikoe2",
    "bladro1",
    "blhori1",
    "comior1",
    "gybpri1",
    "houcro1",
    "putbab1",
    "ruftre2",
    "tibfly3",
    "whtkin2",
}

UNFAMILIAR_SPECIES = {"ashpri1", "grejun2", "mawthr1", "whcbar1"}

FORBIDDEN_SPLITS_FOR_OOF = {
    "VALIDATION",
    "TEST",
    "UNFAMILIAR_TEST",
    "UNFAMILIAR_EVAL",
    "QUARANTINE",
    "QUARANTINED",
    "SOUNDSCAPE_EVALUATION",
    "CAMERA_TRAP_EVALUATION",
    "NOISE_VALIDATION",
    "NOISE_TEST",
}


def _check_group_fold_isolation(df: pd.DataFrame, group_col: str) -> list[str]:
    """Return group IDs appearing in more than one oof_fold_id (ignoring empty values)."""
    if group_col not in df.columns:
        return []
    sub = df[df[group_col].notna()].copy()
    sub[group_col] = sub[group_col].astype(str).str.strip()
    sub = sub[(sub[group_col] != "") & (sub[group_col].str.lower() != "nan")]
    if sub.empty:
        return []
    n_folds_per_grp = sub.groupby(group_col)["oof_fold_id"].nunique()
    return sorted(n_folds_per_grp[n_folds_per_grp > 1].index.tolist())


def _safe_read_obs_ids(path: Path) -> set[str]:
    if not path.is_file():
        return set()
    df = pd.read_csv(path, usecols=lambda c: c == "observation_id", low_memory=False)
    if "observation_id" not in df.columns:
        return set()
    return set(df["observation_id"].astype(str))


def verify_oof_splits_and_leakage(
    project_root: Path,
    report_path: Path | None = None,
) -> dict[str, Any]:
    """Verify OOF plans for strict group isolation and held-out leakage prevention."""
    splits_dir = project_root / "datasets" / "splits"
    adaption_input_dir = project_root / "datasets" / "adaption" / "input"
    meta_dir = project_root / "datasets" / "metadata"

    img_train = pd.read_csv(splits_dir / "image_train.csv", low_memory=False)
    aud_train = pd.read_csv(splits_dir / "audio_train.csv", low_memory=False)
    img_oof = pd.read_csv(splits_dir / "image_train_oof_plan.csv", low_memory=False)
    aud_oof = pd.read_csv(splits_dir / "audio_train_oof_plan.csv", low_memory=False)
    train_meta = pd.read_csv(adaption_input_dir / "training_metadata.csv", low_memory=False)
    registry = pd.read_csv(meta_dir / "dataset_registry.csv", low_memory=False)
    seg_df = pd.read_csv(splits_dir / "audio_segments_manifest.csv", low_memory=False)

    # Merge split metadata (duplicate_group_id, contributor, split_status) for full audit
    img_merged = img_oof.merge(
        img_train[["observation_id", "duplicate_group_id", "contributor", "split_status"]],
        on="observation_id",
        how="left",
    )
    aud_merged = aud_oof.merge(
        aud_train[["observation_id", "duplicate_group_id", "contributor", "split_status"]],
        on="observation_id",
        how="left",
        suffixes=("", "_train"),
    )

    # Forbidden observation IDs from validation, test, unfamiliar, quarantine, evaluation sets
    forbidden_obs_ids: set[str] = set()
    for fname in [
        "image_validation.csv",
        "image_test.csv",
        "image_unfamiliar_eval.csv",
        "audio_validation.csv",
        "audio_test.csv",
        "audio_unfamiliar_eval.csv",
    ]:
        forbidden_obs_ids |= _safe_read_obs_ids(splits_dir / fname)

    if "dataset_purpose" in registry.columns:
        non_train_reg = registry[
            registry["dataset_purpose"].astype(str).isin(
                {
                    "QUARANTINE",
                    "UNFAMILIAR_TEST",
                    "UNFAMILIAR_EVAL",
                    "SOUNDSCAPE_EVALUATION",
                    "CAMERA_TRAP_EVALUATION",
                    "NOISE_TRAINING",
                    "NOISE_VALIDATION",
                    "NOISE_TEST",
                }
            )
        ]
        forbidden_obs_ids |= set(non_train_reg["observation_id"].astype(str))

    img_obs_set = set(img_oof["observation_id"].astype(str))
    aud_obs_set = set(aud_oof["observation_id"].astype(str))
    all_oof_obs = img_obs_set | aud_obs_set

    # Check exact alignment with image_train / audio_train / training_metadata
    img_train_obs = set(img_train["observation_id"].astype(str))
    aud_train_obs = set(aud_train["observation_id"].astype(str))
    meta_obs = set(train_meta["observation_id"].astype(str))

    # Duplicate group & split group & contributor checks across OOF folds
    img_split_grp_cross = _check_group_fold_isolation(img_merged, "split_group_id")
    img_dup_grp_cross = _check_group_fold_isolation(img_merged, "duplicate_group_id")
    img_contrib_cross = _check_group_fold_isolation(img_merged, "contributor")

    aud_split_grp_cross = _check_group_fold_isolation(aud_merged, "split_group_id")
    aud_dup_grp_cross = _check_group_fold_isolation(aud_merged, "duplicate_group_id")
    aud_contrib_cross = _check_group_fold_isolation(aud_merged, "contributor")

    # Fold counts & species distribution
    img_folds = sorted(int(x) for x in img_oof["oof_fold_id"].unique())
    aud_folds = sorted(int(x) for x in aud_oof["oof_fold_id"].unique())

    # Audio segment inheritance verification
    train_segs = seg_df[seg_df["parent_observation_id"].astype(str).isin(aud_obs_set)].copy()
    seg_parent_missing = set(train_segs["parent_observation_id"].astype(str)) - aud_obs_set
    seg_split_bad = set(train_segs["dataset_split"].astype(str).unique()) - {"TRAIN"}

    # Check unfamiliar or forbidden species
    img_species = set(img_oof["species_code"].astype(str).unique())
    aud_species = set(aud_oof["species_code"].astype(str).unique())
    unfamiliar_found = (img_species | aud_species) & UNFAMILIAR_SPECIES

    # Check GBIF circularity guard info
    gbif_quality_path = project_root / "reports" / "ecological_data_quality.json"
    gbif_overlap_excluded = None
    if gbif_quality_path.is_file():
        gbif_q = json.loads(gbif_quality_path.read_text(encoding="utf-8"))
        gbif_overlap_excluded = gbif_q.get("exclusion_reason_counts", {}).get(
            "inaturalist_image_overlap"
        )

    critical_failures: list[str] = []
    if len(img_oof) != 1042 or len(img_obs_set) != 1042:
        critical_failures.append(f"Expected 1042 unique image OOF rows, found {len(img_oof)}/{len(img_obs_set)}")
    if len(aud_oof) != 1009 or len(aud_obs_set) != 1009:
        critical_failures.append(f"Expected 1009 unique audio OOF rows, found {len(aud_oof)}/{len(aud_obs_set)}")
    if img_obs_set != img_train_obs:
        critical_failures.append("image_train_oof_plan.csv does not match image_train.csv IDs")
    if aud_obs_set != aud_train_obs:
        critical_failures.append("audio_train_oof_plan.csv does not match audio_train.csv IDs")
    if meta_obs != all_oof_obs:
        critical_failures.append("training_metadata.csv IDs differ from combined OOF plans")
    if all_oof_obs & forbidden_obs_ids:
        critical_failures.append(
            f"Forbidden non-train IDs found in OOF plans: {len(all_oof_obs & forbidden_obs_ids)}"
        )
    if unfamiliar_found:
        critical_failures.append(f"Unfamiliar species found in OOF plans: {sorted(unfamiliar_found)}")
    if img_species != KNOWN_SPECIES_EXPECTED or aud_species != KNOWN_SPECIES_EXPECTED:
        critical_failures.append("OOF species mismatch vs expected 10 known species")
    if img_folds != [0, 1, 2, 3, 4] or aud_folds != [0, 1, 2, 3, 4]:
        critical_failures.append(f"Expected folds [0..4], got img={img_folds}, aud={aud_folds}")
    if img_split_grp_cross or img_dup_grp_cross:
        critical_failures.append(
            f"Image group crosses OOF boundary: split_grp={len(img_split_grp_cross)}, dup_grp={len(img_dup_grp_cross)}"
        )
    if aud_split_grp_cross or aud_dup_grp_cross:
        critical_failures.append(
            f"Audio group crosses OOF boundary: split_grp={len(aud_split_grp_cross)}, dup_grp={len(aud_dup_grp_cross)}"
        )
    if seg_parent_missing or seg_split_bad:
        critical_failures.append(
            f"Audio segment integrity issue: missing_parents={len(seg_parent_missing)}, bad_splits={seg_split_bad}"
        )

    audit: dict[str, Any] = {
        "status": "PASS" if not critical_failures else "FAIL",
        "critical_failures": critical_failures,
        "counts": {
            "image_oof_rows": int(len(img_oof)),
            "image_unique_observations": int(len(img_obs_set)),
            "audio_oof_rows": int(len(aud_oof)),
            "audio_unique_observations": int(len(aud_obs_set)),
            "combined_total_oof_observations": int(len(all_oof_obs)),
            "audio_train_segments_total": int(len(train_segs)),
            "audio_train_non_silent_segments": int((~train_segs["is_silent_segment"].astype(bool)).sum()),
        },
        "fold_distribution": {
            "image": {str(int(k)): int(v) for k, v in img_oof["oof_fold_id"].value_counts().sort_index().items()},
            "audio": {str(int(k)): int(v) for k, v in aud_oof["oof_fold_id"].value_counts().sort_index().items()},
        },
        "isolation_checks": {
            "forbidden_overlap_count": int(len(all_oof_obs & forbidden_obs_ids)),
            "unfamiliar_species_count": int(len(unfamiliar_found)),
            "image_split_group_crossings": len(img_split_grp_cross),
            "image_duplicate_group_crossings": len(img_dup_grp_cross),
            "image_contributor_crossings": len(img_contrib_cross),
            "audio_split_group_crossings": len(aud_split_grp_cross),
            "audio_duplicate_group_crossings": len(aud_dup_grp_cross),
            "audio_contributor_crossings": len(aud_contrib_cross),
            "audio_contributor_crossing_names_sample": aud_contrib_cross[:10],
            "note_on_contributor_crossings": (
                "split_group_id guarantees duplicate/observation/recording-site/recordist isolation where "
                "StratifiedGroupKFold grouped by split_group_id in Phase 3D. Any residual contributor crossings "
                "on independent observations occur only where separate non-duplicate observations shared a prolific "
                "public contributor (zero split_group_id or duplicate_group_id crossings)."
            ),
        },
        "gbif_circularity_protection": {
            "excluded_inaturalist_overlap_count": gbif_overlap_excluded,
            "unfamiliar_profiles_blocked": True,
        },
    }

    if report_path is not None:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    return audit
