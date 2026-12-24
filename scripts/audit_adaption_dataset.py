"""Phase 4D final instruction dataset quality & ecological anomaly audit script."""

from __future__ import annotations

from collections import Counter
import json
import math
from pathlib import Path
import sys
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from echoes.ecology.plausibility import HOLDOUT_UNFAMILIAR_SPECIES
from echoes.ingestion.birdclef import NILGIRIS_BOUNDS, WESTERN_GHATS_BOUNDS


def _in_bbox(lat: float, lon: float, bounds: dict[str, float]) -> bool:
    return (
        bounds["lat_min"] <= lat <= bounds["lat_max"]
        and bounds["lon_min"] <= lon <= bounds["lon_max"]
    )


def _in_india(lat: float, lon: float) -> bool:
    return 6.0 <= lat <= 37.5 and 68.0 <= lon <= 97.5


def run_task1_ecological_anomaly_audit(project_root: Path) -> dict[str, Any]:
    adaption_dir = project_root / "datasets" / "adaption" / "input"
    splits_dir = project_root / "datasets" / "splits"
    meta_dir = project_root / "datasets" / "metadata"

    comb = [
        json.loads(line)
        for line in (adaption_dir / "combined_oof_evidence.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    img_tr = pd.read_csv(splits_dir / "image_train.csv", low_memory=False).set_index("observation_id").to_dict("index")
    aud_tr = pd.read_csv(splits_dir / "audio_train.csv", low_memory=False).set_index("observation_id").to_dict("index")
    profiles = json.loads((meta_dir / "known_ecological_profiles.json").read_text(encoding="utf-8"))["species_profiles"]

    def _stats_for_subset(rows: list[dict[str, Any]]) -> dict[str, Any]:
        in_india = 0
        out_india = 0
        in_wg = 0
        in_nilgiris = 0
        missing_coords = 0
        outside_ref_bbox = 0
        zero_nearby_gbif = 0
        low_nearby_gbif_1_2 = 0
        adequate_nearby_gbif = 0
        zero_nearby_inside_ref_bbox = 0
        zero_nearby_outside_ref_bbox = 0

        for r in rows:
            oid = r["observation_id"]
            m = img_tr[oid] if r["modality"] == "image" else aud_tr[oid]
            lat, lon = m.get("latitude"), m.get("longitude")
            pred_sp = r["predicted_species"]
            prof = profiles[pred_sp]
            gc = prof["geographical_coverage"]

            if pd.isna(lat) or pd.isna(lon):
                missing_coords += 1
                continue

            lat_f, lon_f = float(lat), float(lon)
            if _in_india(lat_f, lon_f):
                in_india += 1
            else:
                out_india += 1
            if _in_bbox(lat_f, lon_f, WESTERN_GHATS_BOUNDS):
                in_wg += 1
            if _in_bbox(lat_f, lon_f, NILGIRIS_BOUNDS):
                in_nilgiris += 1

            in_sp_ref_box = (
                gc["lat_min"] - 0.75 <= lat_f <= gc["lat_max"] + 0.75
                and gc["lon_min"] - 0.75 <= lon_f <= gc["lon_max"] + 0.75
            )
            if not in_sp_ref_box:
                outside_ref_bbox += 1

            nearby = sum(
                int(cell["count"])
                for cell in gc["spatial_grid_025deg"]
                if math.hypot(lat_f - float(cell["lat_bin"]), lon_f - float(cell["lon_bin"])) <= 0.75
            )
            if nearby == 0:
                zero_nearby_gbif += 1
                if in_sp_ref_box:
                    zero_nearby_inside_ref_bbox += 1
                else:
                    zero_nearby_outside_ref_bbox += 1
            elif nearby < 3:
                low_nearby_gbif_1_2 += 1
            else:
                adequate_nearby_gbif += 1

        return {
            "total": len(rows),
            "inside_india": in_india,
            "outside_india": out_india,
            "inside_western_ghats": in_wg,
            "inside_nilgiris": in_nilgiris,
            "missing_coordinates": missing_coords,
            "outside_species_gbif_bbox": outside_ref_bbox,
            "zero_nearby_gbif_records": zero_nearby_gbif,
            "zero_nearby_inside_ref_bbox": zero_nearby_inside_ref_bbox,
            "zero_nearby_outside_ref_bbox": zero_nearby_outside_ref_bbox,
            "low_nearby_1_or_2_gbif_records": low_nearby_gbif_1_2,
            "adequate_nearby_ge3_gbif_records": adequate_nearby_gbif,
        }

    unusual = [r for r in comb if r["ecological_evidence"]["interpretation"] == "UNUSUAL"]
    geo_unusual_only = [
        r for r in unusual
        if r["ecological_evidence"]["geographic_support"] == "UNUSUAL"
        and r["ecological_evidence"]["seasonal_support"] != "UNUSUAL"
    ]
    seas_unusual_only = [
        r for r in unusual
        if r["ecological_evidence"]["seasonal_support"] == "UNUSUAL"
        and r["ecological_evidence"]["geographic_support"] != "UNUSUAL"
    ]
    both_unusual = [
        r for r in unusual
        if r["ecological_evidence"]["geographic_support"] == "UNUSUAL"
        and r["ecological_evidence"]["seasonal_support"] == "UNUSUAL"
    ]

    # Inspect monthly distributions to understand seasonal anomalies
    monthly_inspection = {}
    for sp, p in sorted(profiles.items()):
        md = {int(k): int(v) for k, v in p["monthly_distribution"].items()}
        tot = sum(md.values())
        shares = {m: round(md.get(m, 0) / max(1, tot), 4) for m in range(1, 13)}
        low_months = {m: md.get(m, 0) for m in range(1, 13) if md.get(m, 0) / max(1, tot) < 0.015}
        monthly_inspection[sp] = {
            "total_dated": tot,
            "zero_months": [m for m in range(1, 13) if md.get(m, 0) == 0],
            "low_months_under_1_5pct": low_months,
            "month_counts": {m: md.get(m, 0) for m in range(1, 13)},
            "lat_range": [p["geographical_coverage"]["lat_min"], p["geographical_coverage"]["lat_max"]],
            "lon_range": [p["geographical_coverage"]["lon_min"], p["geographical_coverage"]["lon_max"]],
        }

    return {
        "all_oof_geo_stats": _stats_for_subset(comb),
        "unusual_oof_geo_stats": _stats_for_subset(unusual),
        "unusual_cause_breakdown": {
            "total_unusual": len(unusual),
            "geographic_only": len(geo_unusual_only),
            "seasonal_only": len(seas_unusual_only),
            "both_geographic_and_seasonal": len(both_unusual),
        },
        "unusual_by_modality": dict(Counter(r["modality"] for r in unusual)),
        "unusual_by_predicted_species": dict(Counter(r["predicted_species"] for r in unusual)),
        "unusual_by_geo_and_seasonal_status": {
            f"{k[0]} | {k[1]}": v
            for k, v in Counter(
                (
                    r["ecological_evidence"]["geographic_support"],
                    r["ecological_evidence"]["seasonal_support"],
                )
                for r in unusual
            ).items()
        },
        "gbif_profile_monthly_and_bbox_inspection": monthly_inspection,
    }


def run_task2_instruction_quality_audit(project_root: Path) -> dict[str, Any]:
    adaption_dir = project_root / "datasets" / "adaption" / "input"
    audit_dir = project_root / "datasets" / "adaption" / "audit"

    real_rows = [
        json.loads(line)
        for line in (adaption_dir / "echoes_real_instructions.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    dev_tr = [
        json.loads(line)
        for line in (adaption_dir / "echoes_instructions_dev_train.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    dev_ev = [
        json.loads(line)
        for line in (adaption_dir / "echoes_instructions_dev_holdout.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    prov_df = pd.read_csv(audit_dir / "instruction_provenance.csv", low_memory=False)

    unique_prompts = len({r["prompt"] for r in real_rows})
    unique_contexts = len({r["context"] for r in real_rows})
    unique_completions = len({r["completion"] for r in real_rows})

    # Inspect semantic quality & potential issues
    paired_claim_errors = 0
    leaked_ids_or_gt = 0
    missing_handled_badly = 0
    low_conf_marked_known = 0
    contradicting_eco_marked_known = 0
    unnecessary_high_priority_on_missing_coverage = 0

    for i, r in enumerate(real_rows):
        ctx = json.loads(r["context"])
        comp = json.loads(r["completion"])
        oid = str(prov_df.iloc[i]["observation_id"])

        # Never present unrelated image + audio as paired
        if len(ctx.get("missing_modalities", [])) != 1:
            paired_claim_errors += 1

        if oid in r["context"] or oid in r["completion"] or "ground_truth" in ctx or "correct" in ctx:
            leaked_ids_or_gt += 1
        if any(u in r["context"] or u in r["completion"] for u in HOLDOUT_UNFAMILIAR_SPECIES):
            leaked_ids_or_gt += 1

        cal_conf = ctx["model_evidence"]["calibrated_confidence"]
        eco = ctx["ecological_plausibility"]

        if comp["assessment"] == "KNOWN" and cal_conf < 0.72:
            low_conf_marked_known += 1
        if comp["assessment"] == "KNOWN" and eco["interpretation"] == "UNUSUAL":
            contradicting_eco_marked_known += 1
        if (
            eco["interpretation"] == "UNUSUAL"
            and eco["geographic_support"] == "UNUSUAL"
            and ctx["spatial_temporal_summary"]["coarse_region"]
            in {"India outside Western Ghats (coarse)", "Outside India / global comparative range (coarse)"}
        ):
            unnecessary_high_priority_on_missing_coverage += 1

    return {
        "counts": {
            "total_real_instructions": len(real_rows),
            "dev_train": len(dev_tr),
            "dev_holdout": len(dev_ev),
            "sum_dev_splits": len(dev_tr) + len(dev_ev),
        },
        "diversity": {
            "unique_prompts": unique_prompts,
            "unique_contexts": unique_contexts,
            "unique_completions": unique_completions,
        },
        "integrity_checks": {
            "false_multimodal_pairing_errors": paired_claim_errors,
            "leakage_errors": leaked_ids_or_gt,
            "low_confidence_marked_known": low_conf_marked_known,
            "unusual_ecology_marked_known": contradicting_eco_marked_known,
            "missing_coverage_flagged_unusual_outside_wg": unnecessary_high_priority_on_missing_coverage,
            "missing_handled_badly": missing_handled_badly,
        },
    }


def main() -> int:
    t1 = run_task1_ecological_anomaly_audit(PROJECT_ROOT)
    t2 = run_task2_instruction_quality_audit(PROJECT_ROOT)
    print("=== TASK 1: ECOLOGICAL ANOMALY AUDIT ===")
    print(json.dumps(t1, indent=2))
    print("\n=== TASK 2: INSTRUCTION QUALITY AUDIT ===")
    print(json.dumps(t2, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
