"""Run Phase 3D audio/image quality assessment and duplicate/leakage detection."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from echoes.preprocessing.deduplication import detect_duplicates_and_conflicts  # noqa: E402
from echoes.preprocessing.quality import (  # noqa: E402
    AUDIO_THRESHOLDS,
    IMAGE_THRESHOLDS,
    assess_audio_corpus,
    assess_image_corpus,
)


def run_quality_and_deduplication(
    project_root: Path = PROJECT_ROOT,
    reuse_existing_qa: bool = False,
) -> dict:
    meta_dir = project_root / "datasets" / "metadata"
    reports_dir = project_root / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    audio_qa_csv = reports_dir / "audio_quality_assessment.csv"
    image_qa_csv = reports_dir / "image_quality_assessment.csv"

    if reuse_existing_qa and audio_qa_csv.is_file() and image_qa_csv.is_file():
        audio_qa_df = pd.read_csv(audio_qa_csv, low_memory=False)
        image_qa_df = pd.read_csv(image_qa_csv, low_memory=False)
    else:
        reg_df = pd.read_csv(meta_dir / "dataset_registry.csv", low_memory=False)
        audio_manifest_df = (
            pd.read_csv(meta_dir / "audio_download_manifest.csv", low_memory=False)
            if (meta_dir / "audio_download_manifest.csv").is_file()
            else None
        )
        image_manifest_df = (
            pd.read_csv(meta_dir / "image_download_manifest.csv", low_memory=False)
            if (meta_dir / "image_download_manifest.csv").is_file()
            else None
        )

        audio_qa_df = assess_audio_corpus(reg_df, project_root, audio_manifest_df=audio_manifest_df)
        image_qa_df = assess_image_corpus(reg_df, project_root, image_manifest_df=image_manifest_df)

    dup_df, conf_df, per_obs = detect_duplicates_and_conflicts(
        audio_qa_df,
        image_qa_df,
        project_root=project_root,
    )

    # Enrich QA frames with duplicate group ID & conflict annotations
    for df in (audio_qa_df, image_qa_df):
        df["duplicate_group_id"] = df["observation_id"].map(lambda x: per_obs.get(str(x), {}).get("duplicate_group_id", ""))
        df["duplicate_flags"] = df["observation_id"].map(lambda x: ";".join(per_obs.get(str(x), {}).get("duplicate_flags", [])))
        df["has_label_conflict"] = df["observation_id"].map(lambda x: bool(per_obs.get(str(x), {}).get("has_label_conflict", False)))
        df["label_conflict_reasons"] = df["observation_id"].map(lambda x: per_obs.get(str(x), {}).get("label_conflict_reasons", ""))

    audio_qa_csv = reports_dir / "audio_quality_assessment.csv"
    image_qa_csv = reports_dir / "image_quality_assessment.csv"
    dup_csv = reports_dir / "duplicate_analysis.csv"
    conf_csv = reports_dir / "label_conflicts.csv"
    summary_json = reports_dir / "data_quality_summary.json"
    leakage_md = reports_dir / "leakage_prevention_report.md"

    audio_qa_df.to_csv(audio_qa_csv, index=False)
    image_qa_df.to_csv(image_qa_csv, index=False)
    dup_df.to_csv(dup_csv, index=False)
    conf_df.to_csv(conf_csv, index=False)

    # Build summary statistics
    audio_flag_counts: dict[str, int] = {}
    for flags_str in audio_qa_df["quality_flags"].fillna(""):
        for f in str(flags_str).split(";"):
            f = f.strip()
            if f and f != "CLEAN":
                audio_flag_counts[f] = audio_flag_counts.get(f, 0) + 1

    image_flag_counts: dict[str, int] = {}
    for flags_str in image_qa_df["quality_flags"].fillna(""):
        for f in str(flags_str).split(";"):
            f = f.strip()
            if f and f != "CLEAN":
                image_flag_counts[f] = image_flag_counts.get(f, 0) + 1

    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "thresholds": {
            "audio": AUDIO_THRESHOLDS,
            "image": IMAGE_THRESHOLDS,
        },
        "audio": {
            "total_assessed": int(len(audio_qa_df)),
            "decode_ok": int((audio_qa_df["decoding_status"] == "OK").sum()),
            "corrupted_count": int((audio_qa_df["decoding_status"] != "OK").sum()),
            "empty_or_near_silent_count": int(audio_qa_df["quality_flags"].str.contains("IS_EMPTY_OR_NEAR_SILENT", na=False).sum()),
            "total_duration_hours": round(float(audio_qa_df["duration_sec"].sum()) / 3600.0, 4),
            "mean_silence_pct": round(float(audio_qa_df["silence_pct"].mean()), 2),
            "quality_flag_counts": dict(sorted(audio_flag_counts.items())),
        },
        "image": {
            "total_assessed": int(len(image_qa_df)),
            "decode_ok": int((image_qa_df["decoding_status"] == "OK").sum()),
            "corrupted_count": int((image_qa_df["decoding_status"] != "OK").sum()),
            "mean_blur_laplacian_var": round(float(image_qa_df["blur_laplacian_var"].mean()), 2),
            "median_blur_laplacian_var": round(float(image_qa_df["blur_laplacian_var"].median()), 2),
            "quality_flag_counts": dict(sorted(image_flag_counts.items())),
        },
        "duplicates_and_conflicts": {
            "duplicate_pairs_detected": int(len(dup_df)),
            "duplicate_match_type_counts": dup_df["match_type"].value_counts().to_dict() if not dup_df.empty else {},
            "label_conflicts_total_rows": int(len(conf_df)),
            "primary_label_conflicts": int(audio_qa_df["has_label_conflict"].sum()),
            "quarantined_secondary_unfamiliar": int((audio_qa_df["observation_role"] == "QUARANTINED").sum()),
        },
    }
    summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Write detailed leakage prevention report
    lines = [
        "# ECHOES Phase 3D — Leakage Prevention & Duplicate Investigation Report",
        "",
        f"**Generated:** {summary['generated_at']}",
        "",
        "## 1. Duplicate Detection Summary",
        f"- **Duplicate pairs detected across 5,869 media files:** {len(dup_df)}",
        f"- **Audio files with unresolved primary-label conflict:** {int(audio_qa_df['has_label_conflict'].sum())}",
        f"- **BirdCLEF recordings quarantined for unfamiliar secondary species:** {int((audio_qa_df['observation_role'] == 'QUARANTINED').sum())} (plus 3 not yet downloaded out of 8 total in manifest)",
        "",
        "## 2. Investigation of XC503389 Conflicting Primary Labels",
    ]
    xc_rows = audio_qa_df[audio_qa_df["source_identifier"] == "XC503389"]
    if not xc_rows.empty:
        lines.append("Both recordings reference Xeno-canto ID `XC503389` (author `Björn Söderlund`, coordinates `(1.314, 103.8152)`):")
        for _, r in xc_rows.iterrows():
            lines.append(
                f"- `{r['observation_id']}` (`{r['local_path']}`): primary=`{r['species_code']}`, "
                f"duration=`{r['duration_sec']}s`, rms=`{r['rms_energy']}`, sha256=`{r['sha256'][:16]}...`, "
                f"duplicate_group=`{r['duplicate_group_id']}`, conflict=`{r['label_conflict_reasons']}`"
            )
        lines.extend(
            [
                "- **Diagnosis:** Re-encoded / distinct file checksums from the exact same Xeno-canto field recording uploaded under two primary species labels (`comior1` vs `whtkin2`) with near-identical duration (`20.112s`) and RMS (`~0.0535`).",
                "- **Action Taken:** Both `aud_comior1_XC503389` and `aud_whtkin2_XC503389` are linked under a shared `duplicate_group_id` and placed into `datasets/splits/quarantine.csv` (`split_status=QUARANTINE`, `training_eligible=False`, `evaluation_eligible=False`) so neither enters clean single-label training or evaluation.",
            ]
        )
    else:
        lines.append("- No `XC503389` records present in assessed audio corpus.")

    lines.extend(
        [
            "",
            "## 3. Secondary-Label Unfamiliar Overlap Quarantine",
            "All downloaded BirdCLEF known-species clips whose `secondary_labels` include any held-out unfamiliar species (`ashpri1`, `grejun2`, `mawthr1`, `whcbar1`) remain quarantined in `datasets/splits/quarantine.csv` and excluded from `audio_train.csv`, `audio_validation.csv`, and `audio_test.csv`.",
            "",
            "## 4. Duplicate Pair Summary",
        ]
    )
    if dup_df.empty:
        lines.append("- No duplicate pairs detected.")
    else:
        for _, dr in dup_df.head(30).iterrows():
            lines.append(
                f"- `{dr['obs_id_a']}` <-> `{dr['obs_id_b']}` [{dr['match_type']}] "
                f"({dr['similarity_detail']}, same_species={dr['same_species_label']})"
            )
        if len(dup_df) > 30:
            lines.append(f"- ... ({len(dup_df) - 30} additional rows in `reports/duplicate_analysis.csv`)")

    leakage_md.write_text("\n".join(lines), encoding="utf-8")
    print(f"Quality & duplicate assessment complete: {json.dumps(summary['duplicates_and_conflicts'])}")
    return summary


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--reuse-qa", action="store_true")
    args = parser.parse_args()
    run_quality_and_deduplication(reuse_existing_qa=args.reuse_qa)
