"""Phase 4D ecological/QA enrichment and Adaption AI instruction dataset builder."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from echoes.ecology.plausibility import (
    HOLDOUT_UNFAMILIAR_SPECIES,
    EcologicalPlausibilityLookup,
)
from echoes.ingestion.birdclef import NILGIRIS_BOUNDS, WESTERN_GHATS_BOUNDS


SPECIES_COMMON_NAMES = {
    "asikoe2": "Asian Koel",
    "bladro1": "Black Drongo",
    "blhori1": "Black-hooded Oriole",
    "comior1": "Common Iora",
    "gybpri1": "Gray-breasted Prinia",
    "houcro1": "House Crow",
    "putbab1": "Puff-throated Babbler",
    "ruftre2": "Rufous Treepie",
    "tibfly3": "Tickell's Blue Flycatcher",
    "whtkin2": "White-throated Kingfisher",
}


def _safe_float(val: Any) -> float | None:
    if val is None:
        return None
    if isinstance(val, float) and np.isnan(val):
        return None
    try:
        s = str(val).strip()
        if not s or s.lower() == "nan":
            return None
        return float(s)
    except (TypeError, ValueError):
        return None


def _parse_month(obs_date: Any) -> int | None:
    if obs_date is None:
        return None
    s = str(obs_date).strip()
    if not s or s.lower() == "nan":
        return None
    m = re.match(r"^\d{4}-(\d{2})", s)
    if m:
        month = int(m.group(1))
        if 1 <= month <= 12:
            return month
    return None


def _coarse_region_label(lat: float | None, lon: float | None) -> str:
    if lat is None or lon is None:
        return "Coordinates unavailable"
    if (
        NILGIRIS_BOUNDS["lat_min"] <= lat <= NILGIRIS_BOUNDS["lat_max"]
        and NILGIRIS_BOUNDS["lon_min"] <= lon <= NILGIRIS_BOUNDS["lon_max"]
    ):
        return "Nilgiris Biosphere region (coarse)"
    if (
        WESTERN_GHATS_BOUNDS["lat_min"] <= lat <= WESTERN_GHATS_BOUNDS["lat_max"]
        and WESTERN_GHATS_BOUNDS["lon_min"] <= lon <= WESTERN_GHATS_BOUNDS["lon_max"]
    ):
        return "Western Ghats region (coarse)"
    if 6.0 <= lat <= 37.5 and 68.0 <= lon <= 97.5:
        return "India outside Western Ghats (coarse)"
    return "Outside India / global comparative range (coarse)"


def _sanitize_quality_flags(raw_flags: Any) -> list[str]:
    if raw_flags is None:
        return []
    s = str(raw_flags).strip()
    if not s or s.lower() == "nan" or s == "CLEAN":
        return []
    # Strip coordinate flags only insofar as keeping clean indicator list
    return [f.strip() for f in s.split(";") if f.strip() and f.strip() != "CLEAN"]


def build_combined_oof_evidence(
    project_root: Path,
    image_oof_csv: Path | None = None,
    audio_oof_csv: Path | None = None,
) -> pd.DataFrame:
    """Merge OOF predictions with QA metrics and predicted-species ecological lookup."""
    adaption_dir = project_root / "datasets" / "adaption" / "input"
    splits_dir = project_root / "datasets" / "splits"
    reports_dir = project_root / "reports"
    meta_dir = project_root / "datasets" / "metadata"

    img_oof = pd.read_csv(image_oof_csv or (adaption_dir / "image_oof_evidence.csv"), low_memory=False)
    aud_oof = pd.read_csv(audio_oof_csv or (adaption_dir / "audio_oof_evidence.csv"), low_memory=False)

    img_train = pd.read_csv(splits_dir / "image_train.csv", low_memory=False)
    aud_train = pd.read_csv(splits_dir / "audio_train.csv", low_memory=False)
    img_qa = pd.read_csv(reports_dir / "image_quality_assessment.csv", low_memory=False)
    aud_qa = pd.read_csv(reports_dir / "audio_quality_assessment.csv", low_memory=False)

    eco_engine = EcologicalPlausibilityLookup.from_metadata_dir(
        meta_dir, allow_unfamiliar_posthoc=False
    )

    img_meta_map = img_train.set_index("observation_id").to_dict(orient="index")
    aud_meta_map = aud_train.set_index("observation_id").to_dict(orient="index")
    img_qa_map = img_qa.set_index("observation_id").to_dict(orient="index")
    aud_qa_map = aud_qa.set_index("observation_id").to_dict(orient="index")

    combined_records: list[dict[str, Any]] = []

    for df in (img_oof, aud_oof):
        for _, row in df.iterrows():
            oid = str(row["observation_id"])
            mod = str(row["modality"])
            pred_sp = str(row["predicted_species"])
            gt_sp = str(row["ground_truth_species"])

            if pred_sp in HOLDOUT_UNFAMILIAR_SPECIES or gt_sp in HOLDOUT_UNFAMILIAR_SPECIES:
                raise RuntimeError(f"Holdout unfamiliar species leaked into OOF evidence: {oid}")

            if mod == "image":
                meta = img_meta_map.get(oid, {})
                qa = img_qa_map.get(oid, {})
                quality_metrics = {
                    "width": int(qa.get("width", 0)) if pd.notna(qa.get("width")) else None,
                    "height": int(qa.get("height", 0)) if pd.notna(qa.get("height")) else None,
                    "brightness_mean": _safe_float(qa.get("brightness_mean")),
                    "contrast_std": _safe_float(qa.get("contrast_std")),
                    "blur_laplacian_var": _safe_float(qa.get("blur_laplacian_var")),
                    "quality_flags": _sanitize_quality_flags(qa.get("quality_flags") or meta.get("quality_flags")),
                }
                segment_metrics = None
            else:
                meta = aud_meta_map.get(oid, {})
                qa = aud_qa_map.get(oid, {})
                quality_metrics = {
                    "duration_sec": _safe_float(qa.get("duration_sec") or meta.get("duration_sec")),
                    "rms_energy": _safe_float(qa.get("rms_energy")),
                    "silence_pct": _safe_float(qa.get("silence_pct")),
                    "clipping_pct": _safe_float(qa.get("clipping_pct")),
                    "quality_rating": _safe_float(qa.get("quality_rating")),
                    "quality_flags": _sanitize_quality_flags(qa.get("quality_flags") or meta.get("quality_flags")),
                }
                segment_metrics = {
                    "num_usable_segments": int(row["num_usable_segments"]),
                    "segment_agreement_ratio": float(row["segment_agreement_ratio"]),
                    "segment_disagreement_score": float(row["segment_disagreement_score"]),
                    "segment_mean_entropy": float(row["segment_mean_entropy"]),
                    "segment_unique_top1_classes": int(row["segment_unique_top1_classes"]),
                    "has_segment_disagreement": bool(row["has_segment_disagreement"]),
                }

            lat = _safe_float(meta.get("latitude"))
            lon = _safe_float(meta.get("longitude"))
            month = _parse_month(meta.get("observation_date"))
            region_coarse = _coarse_region_label(lat, lon)

            # Strict: ecological plausibility evaluated on PREDICTED candidate species only
            eco_res = eco_engine.assess(
                species_code=pred_sp,
                latitude=lat,
                longitude=lon,
                month=month,
                elevation=None,
                habitat=None,
            ).to_dict()

            missing_indicators = {
                "missing_counterpart_modality": "audio" if mod == "image" else "image",
                "missing_coordinates": bool(lat is None or lon is None),
                "missing_observation_month": bool(month is None),
                "missing_elevation": True,
                "missing_habitat": True,
            }

            combined_records.append(
                {
                    "observation_id": oid,
                    "modality": mod,
                    "oof_fold_id": int(row["oof_fold_id"]),
                    "split_group_id": str(meta.get("split_group_id", "")),
                    "ground_truth_species": gt_sp,
                    "predicted_species": pred_sp,
                    "predicted_common_name": SPECIES_COMMON_NAMES.get(pred_sp, pred_sp),
                    "correct": bool(row["correct"]),
                    "top3_predictions": json.loads(str(row["top3_predictions_json"])),
                    "raw_logits": json.loads(str(row["raw_logits_json"])),
                    "raw_confidence": float(row["raw_confidence"]),
                    "raw_margin": float(row["raw_margin"]),
                    "raw_entropy": float(row["raw_entropy"]),
                    "calibrated_confidence": float(row["calibrated_confidence"]),
                    "calibrated_margin": float(row["calibrated_margin"]),
                    "calibrated_entropy": float(row["calibrated_entropy"]),
                    "inner_fitted_temperature": float(row["inner_fitted_temperature"]),
                    "coarse_region": region_coarse,
                    "observation_month": month,
                    "quality_metrics": quality_metrics,
                    "segment_metrics": segment_metrics,
                    "ecological_evidence": eco_res,
                    "missing_evidence_indicators": missing_indicators,
                }
            )

    jsonl_path = adaption_dir / "combined_oof_evidence.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as fh:
        for rec in combined_records:
            fh.write(json.dumps(rec) + "\n")

    return pd.DataFrame(combined_records)


def _format_context_block(rec: dict[str, Any]) -> str:
    """Render strictly inference-time context without ground-truth, IDs, paths, or exact GPS."""
    top3_formatted = [
        {
            "species": f"{SPECIES_COMMON_NAMES.get(item['species_code'], item['species_code'])} ({item['species_code']})",
            "calibrated_prob": round(float(item["calibrated_prob"]), 4),
            "raw_prob": round(float(item["raw_prob"]), 4),
        }
        for item in rec["top3_predictions"]
    ]
    eco = rec["ecological_evidence"]
    obs_month_raw = rec.get("observation_month")
    obs_month: int | None
    if obs_month_raw is None or (isinstance(obs_month_raw, float) and np.isnan(obs_month_raw)):
        obs_month = None
    else:
        obs_month = int(obs_month_raw)
    payload: dict[str, Any] = {
        "observed_modality": rec["modality"],
        "missing_modalities": [rec["missing_evidence_indicators"]["missing_counterpart_modality"]],
        "model_evidence": {
            "top_3_candidates": top3_formatted,
            "calibrated_confidence": round(float(rec["calibrated_confidence"]), 4),
            "raw_confidence": round(float(rec["raw_confidence"]), 4),
            "calibrated_margin_top1_vs_top2": round(float(rec["calibrated_margin"]), 4),
            "calibrated_entropy": round(float(rec["calibrated_entropy"]), 4),
        },
        "observation_quality": rec["quality_metrics"],
        "spatial_temporal_summary": {
            "coarse_region": rec["coarse_region"],
            "observation_month": obs_month,
            "elevation_provided": False,
            "habitat_provided": False,
        },
        "ecological_plausibility": {
            "evaluated_candidate": rec["predicted_species"],
            "interpretation": eco["interpretation"],
            "geographic_support": eco["geographic_support"],
            "seasonal_support": eco["seasonal_support"],
            "elevation_compatibility": eco["elevation_compatibility"],
            "habitat_support": eco["habitat_support"],
            "reference_sample_size": eco["reference_sample_size"],
            "data_completeness": eco["data_completeness"],
        },
        "missing_evidence_indicators": rec["missing_evidence_indicators"],
    }
    if rec["segment_metrics"] is not None:
        payload["audio_segment_analysis"] = rec["segment_metrics"]
    return json.dumps(payload, separators=(",", ":"), allow_nan=False)


def _build_conservative_completion(rec: dict[str, Any]) -> tuple[dict[str, Any], str]:
    """Generate deterministic evidence-grounded assessment using ONLY observable context."""
    pred_sp = str(rec["predicted_species"])
    pred_name = f"{SPECIES_COMMON_NAMES.get(pred_sp, pred_sp)} ({pred_sp})"
    cal_conf = float(rec["calibrated_confidence"])
    cal_margin = float(rec["calibrated_margin"])
    cal_ent = float(rec["calibrated_entropy"])
    mod = str(rec["modality"])

    q = rec["quality_metrics"]
    q_flags = set(q.get("quality_flags") or [])
    seg = rec["segment_metrics"]
    eco = rec["ecological_evidence"]
    eco_interp = str(eco.get("interpretation", "INSUFFICIENT_EVIDENCE"))
    geo_sup = str(eco.get("geographic_support", ""))
    seas_sup = str(eco.get("seasonal_support", ""))

    # Detect genuine observable quality degradations
    quality_issues: list[str] = []
    if mod == "image":
        blur = q.get("blur_laplacian_var")
        bright = q.get("brightness_mean")
        if "EXTREME_BLUR_LT_30" in q_flags or (blur is not None and blur < 30.0):
            quality_issues.append("extreme image blur")
        elif "BLURRY_LAPLACIAN_LT_100" in q_flags or (blur is not None and blur < 100.0):
            quality_issues.append("moderate motion blur")
        if "LOW_BRIGHTNESS" in q_flags or (bright is not None and bright < 55.0):
            quality_issues.append("low illumination")
        if "HIGH_BRIGHTNESS" in q_flags or (bright is not None and bright > 210.0):
            quality_issues.append("overexposed brightness")
    else:
        sil = q.get("silence_pct")
        clip = q.get("clipping_pct")
        dur = q.get("duration_sec")
        if "HIGH_SILENCE_GT_50PCT" in q_flags or (sil is not None and sil >= 50.0):
            quality_issues.append("high acoustic silence fraction")
        if "CLIPPING_DETECTED" in q_flags or (clip is not None and clip > 0.5):
            quality_issues.append("audio amplitude clipping")
        if "SHORT_DURATION_LT_5S" in q_flags or (dur is not None and dur < 5.0):
            quality_issues.append("short padded clip duration")

    seg_disagree = bool(seg is not None and seg.get("segment_disagreement_score", 0.0) >= 0.50)
    eco_unusual = eco_interp == "UNUSUAL"
    eco_insufficient = eco_interp == "INSUFFICIENT_EVIDENCE"

    top2 = rec["top3_predictions"][1]
    top2_name = f"{SPECIES_COMMON_NAMES.get(top2['species_code'], top2['species_code'])} ({top2['species_code']})"

    # Decision policy grounded strictly in observable context
    if eco_unusual:
        scenario = "ecologically_unusual_observation"
        assessment = "AMBIGUOUS"
        uncertainty_reason = (
            f"Candidate {pred_name} has ecological mismatch "
            f"(geographic_support={geo_sup}, seasonal_support={seas_sup}) despite closed-set score {cal_conf:.2f}; "
            "sparse GBIF coverage does not rule out true presence but prevents routine confirmation."
        )
        recommended_action = "ECOLOGICAL_AND_EXPERT_VERIFICATION"
        priority = "HIGH"
    elif seg_disagree and (cal_conf < 0.80 or cal_margin < 0.35):
        scenario = "ambiguous_conflicting_evidence"
        assessment = "AMBIGUOUS"
        uncertainty_reason = (
            f"Audio segments show internal disagreement (disagreement_score={seg['segment_disagreement_score']:.2f}, "
            f"unique_top1={seg['segment_unique_top1_classes']}), competing closely with {top2_name}."
        )
        recommended_action = "SEGMENT_LEVEL_ACOUSTIC_REVIEW"
        priority = "MEDIUM_HIGH"
    elif cal_conf < 0.55 or cal_margin < 0.15 or cal_ent > 1.35:
        scenario = "ambiguous_low_confidence"
        assessment = "AMBIGUOUS"
        reasons = [f"low calibrated confidence ({cal_conf:.2f}) and narrow top-1/top-2 margin ({cal_margin:.2f}) vs {top2_name}"]
        if quality_issues:
            reasons.append("degraded signal quality (" + ", ".join(quality_issues) + ")")
        uncertainty_reason = "; ".join(reasons) + "."
        recommended_action = "EXPERT_VERIFICATION_AND_SECOND_MODALITY"
        priority = "MEDIUM_HIGH" if not quality_issues else "MEDIUM"
    elif quality_issues and cal_conf < 0.80:
        scenario = "insufficient_observation_quality"
        assessment = "AMBIGUOUS"
        uncertainty_reason = (
            f"Observation quality limitations ({', '.join(quality_issues)}) reduce reliability of "
            f"moderate confidence ({cal_conf:.2f}) for single-modality {mod} prediction."
        )
        recommended_action = "QUALITY_FILTER_AND_MULTIMODAL_CORROBORATION"
        priority = "MEDIUM"
    elif cal_conf < 0.72:
        scenario = "additional_verification_required"
        assessment = "AMBIGUOUS"
        uncertainty_reason = (
            f"Moderate calibrated confidence ({cal_conf:.2f}) from single {mod} modality with runner-up "
            f"{top2_name} ({top2['calibrated_prob']:.2f}); ecological support={eco_interp}."
        )
        recommended_action = "REQUEST_COMPLEMENTARY_MODALITY_VERIFICATION"
        priority = "MEDIUM"
    else:
        scenario = "supported_known_species"
        assessment = "KNOWN"
        caveat_bits: list[str] = [f"single-modality ({mod} only; counterpart absent)"]
        if quality_issues:
            caveat_bits.append("minor quality caveats: " + ", ".join(quality_issues))
        if eco_insufficient:
            caveat_bits.append("incomplete spatiotemporal metadata/reference fields (elevation/habitat unrecorded)")
        uncertainty_reason = (
            "None critical; residual caveats: " + "; ".join(caveat_bits) + "."
        )
        recommended_action = (
            "LOG_KNOWN_SPECIES_OBSERVATION"
            if not quality_issues and not eco_insufficient
            else "LOG_KNOWN_SPECIES_WITH_METADATA_CAVEAT"
        )
        priority = "LOW"

    evidence_parts = [
        f"Closed-set {mod} classifier predicts {pred_name} with calibrated confidence {cal_conf:.3f} "
        f"(raw {rec['raw_confidence']:.3f}, margin {cal_margin:.3f}, entropy {cal_ent:.3f}); runner-up is {top2_name} ({top2['calibrated_prob']:.3f})."
    ]
    if seg is not None:
        evidence_parts.append(
            f"Audio MIL evaluated {seg['num_usable_segments']} non-silent segment(s) with disagreement score {seg['segment_disagreement_score']:.2f}."
        )
    if quality_issues:
        evidence_parts.append(f"Detected quality factors: {', '.join(quality_issues)}.")
    else:
        evidence_parts.append(f"No critical {mod} quality degradation flags detected.")
    evidence_parts.append(
        f"GBIF lookup ({eco['reference_sample_size']} valid reference records, elevation/habitat unavailable) returns "
        f"ecological interpretation={eco_interp} (geographic={geo_sup}, seasonal={seas_sup})."
    )
    evidence_parts.append(
        "Closed-set candidate alone never implies new-species status if novel acoustic/visual traits exist."
    )

    completion_obj = {
        "assessment": assessment,
        "candidate_species": pred_sp,
        "evidence_summary": " ".join(evidence_parts),
        "uncertainty_reason": uncertainty_reason,
        "recommended_action": recommended_action,
        "investigation_priority": priority,
    }
    return completion_obj, scenario


STANDARD_PROMPT = (
    "You are the ECHOES ecological evidence-reasoning assistant for Western Ghats and Nilgiris wildlife monitoring. "
    "Evaluate the single-modality classifier evidence, observation quality metrics, audio segment agreement (if present), "
    "missing modality/metadata indicators, and GBIF ecological plausibility lookup. "
    "Respond strictly with valid JSON containing: assessment (KNOWN, POTENTIALLY_UNFAMILIAR, NOISE, or AMBIGUOUS), "
    "candidate_species, evidence_summary, uncertainty_reason, recommended_action, and investigation_priority. "
    "Be scientifically conservative and never automatically claim a new species discovery."
)


def build_adaption_instruction_dataset(
    project_root: Path,
    combined_df: pd.DataFrame | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Convert combined OOF evidence into hygiene-verified Adaption instruction datasets."""
    adaption_dir = project_root / "datasets" / "adaption" / "input"
    audit_dir = project_root / "datasets" / "adaption" / "audit"
    adaption_dir.mkdir(parents=True, exist_ok=True)
    audit_dir.mkdir(parents=True, exist_ok=True)

    if combined_df is None:
        jsonl_in = adaption_dir / "combined_oof_evidence.jsonl"
        records = [json.loads(line) for line in jsonl_in.read_text(encoding="utf-8").splitlines() if line.strip()]
    else:
        records = combined_df.to_dict(orient="records")

    external_rows: list[dict[str, str]] = []
    provenance_rows: list[dict[str, Any]] = []
    seen_contexts: set[str] = set()

    for rec in records:
        oid = str(rec["observation_id"])
        gt_sp = str(rec["ground_truth_species"])
        pred_sp = str(rec["predicted_species"])

        context_str = _format_context_block(rec)
        completion_obj, scenario = _build_conservative_completion(rec)
        completion_str = json.dumps(completion_obj, separators=(",", ":"), allow_nan=False)

        # Strict hygiene checks: no IDs, filenames, ground-truth leakage keys, or unfamiliar species
        if oid in context_str or oid in completion_str:
            raise RuntimeError(f"Observation ID leaked into instruction text for {oid}")
        ctx_keys = set(json.loads(context_str).keys())
        if {"ground_truth", "ground_truth_species", "correct", "oof_correct"} & ctx_keys:
            raise RuntimeError(f"Ground-truth label marker leaked into context for {oid}")
        if any(unfam in context_str or unfam in completion_str for unfam in HOLDOUT_UNFAMILIAR_SPECIES):
            raise RuntimeError(f"Unfamiliar species leaked into instruction for {oid}")

        external_rows.append(
            {
                "prompt": STANDARD_PROMPT,
                "context": context_str,
                "completion": completion_str,
            }
        )
        provenance_rows.append(
            {
                "row_index": len(external_rows) - 1,
                "observation_id": oid,
                "modality": rec["modality"],
                "oof_fold_id": rec["oof_fold_id"],
                "split_group_id": rec["split_group_id"],
                "ground_truth_species": gt_sp,
                "predicted_species": pred_sp,
                "oof_correct": bool(rec["correct"]),
                "scenario_tag": scenario,
                "assessment": completion_obj["assessment"],
                "investigation_priority": completion_obj["investigation_priority"],
                "supervision_origin": "rule_generated_from_real_oof_evidence",
            }
        )
        seen_contexts.add(context_str)

    # Create group-aware 85% / 15% development train/eval holdout split on split_group_id
    prov_df = pd.DataFrame(provenance_rows)
    sgkf = StratifiedGroupKFold(n_splits=6, shuffle=True, random_state=seed)
    strat_key = prov_df["modality"].astype(str) + "_" + prov_df["ground_truth_species"].astype(str)
    splits = list(sgkf.split(prov_df, strat_key, prov_df["split_group_id"].astype(str)))
    _, holdout_idx = splits[0]
    holdout_set = set(holdout_idx.tolist())
    prov_df["adaption_dev_split"] = [
        "adaption_eval_holdout" if i in holdout_set else "adaption_train"
        for i in range(len(prov_df))
    ]

    # Export external instruction files (strictly {prompt, context, completion})
    jsonl_out = adaption_dir / "echoes_real_instructions.jsonl"
    csv_out = adaption_dir / "echoes_real_instructions.csv"
    dev_train_out = adaption_dir / "echoes_instructions_dev_train.jsonl"
    dev_eval_out = adaption_dir / "echoes_instructions_dev_holdout.jsonl"
    preview_out = adaption_dir / "instructions_preview_20.json"
    prov_out = audit_dir / "instruction_provenance.csv"

    with jsonl_out.open("w", encoding="utf-8") as fh:
        for r in external_rows:
            fh.write(json.dumps(r) + "\n")

    pd.DataFrame(external_rows).to_csv(csv_out, index=False)

    with (
        dev_train_out.open("w", encoding="utf-8") as f_tr,
        dev_eval_out.open("w", encoding="utf-8") as f_ev,
    ):
        for i, r in enumerate(external_rows):
            if i in holdout_set:
                f_ev.write(json.dumps(r) + "\n")
            else:
                f_tr.write(json.dumps(r) + "\n")

    # Diverse 20-item preview spanning modalities & scenarios
    preview_indices: list[int] = []
    for (_, _), grp in prov_df.groupby(["modality", "scenario_tag"]):
        preview_indices.append(int(grp["row_index"].iloc[0]))
    for i in range(len(external_rows)):
        if len(preview_indices) >= 20:
            break
        if i not in preview_indices:
            preview_indices.append(i)
    preview_payload = [
        {
            "preview_index": idx,
            "scenario_tag": str(prov_df.iloc[idx]["scenario_tag"]),
            "modality": str(prov_df.iloc[idx]["modality"]),
            **external_rows[idx],
        }
        for idx in sorted(preview_indices[:20])
    ]
    preview_out.write_text(json.dumps(preview_payload, indent=2), encoding="utf-8")
    prov_df.to_csv(prov_out, index=False)

    summary = {
        "total_instruction_rows": int(len(external_rows)),
        "unique_context_count": int(len(seen_contexts)),
        "duplicate_instruction_count": int(len(external_rows) - len(seen_contexts)),
        "dev_train_count": int((prov_df["adaption_dev_split"] == "adaption_train").sum()),
        "dev_holdout_count": int((prov_df["adaption_dev_split"] == "adaption_eval_holdout").sum()),
        "modality_counts": {str(k): int(v) for k, v in prov_df["modality"].value_counts().items()},
        "assessment_counts": {str(k): int(v) for k, v in prov_df["assessment"].value_counts().items()},
        "scenario_counts": {str(k): int(v) for k, v in prov_df["scenario_tag"].value_counts().items()},
        "priority_counts": {str(k): int(v) for k, v in prov_df["investigation_priority"].value_counts().items()},
        "outputs": {
            "jsonl": str(jsonl_out.relative_to(project_root)),
            "csv": str(csv_out.relative_to(project_root)),
            "dev_train_jsonl": str(dev_train_out.relative_to(project_root)),
            "dev_holdout_jsonl": str(dev_eval_out.relative_to(project_root)),
            "preview_20_json": str(preview_out.relative_to(project_root)),
            "provenance_audit_csv": str(prov_out.relative_to(project_root)),
        },
    }
    return summary
