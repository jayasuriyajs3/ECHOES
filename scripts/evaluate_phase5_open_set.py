"""Single-pass frozen evaluation for Phase 5 Open-Set & Phase 6 Fusion/Clustering."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, adjusted_rand_score, confusion_matrix, normalized_mutual_info_score, roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from echoes.clustering.unfamiliar import cluster_unfamiliar_observations
from echoes.investigation.schemas import UnfamiliarObservationItem
from echoes.investigation.service import get_echoes_service


CATEGORIES_ORDER = [
    "KNOWN",
    "AMBIGUOUS",
    "POTENTIALLY_UNFAMILIAR",
    "NOISE",
    "INSUFFICIENT_EVIDENCE",
]


def _eval_unfamiliar_clustering(
    items: list[UnfamiliarObservationItem],
    gt_species: list[str],
    modality: str,
) -> dict[str, Any]:
    if not items:
        return {"modality": modality, "num_items": 0, "num_clusters": 0}
    clusters = cluster_unfamiliar_observations(items)
    id_to_gt = {it.observation_id: sp for it, sp in zip(items, gt_species)}
    pred_labels = {}
    purities = []
    for c in clusters:
        for oid in c.observation_ids:
            pred_labels[oid] = c.cluster_id
        if c.num_related_observations >= 2:
            sp_counts = pd.Series([id_to_gt[oid] for oid in c.observation_ids]).value_counts()
            purities.append(float(sp_counts.iloc[0] / len(c.observation_ids)))

    y_true = [id_to_gt[it.observation_id] for it in items]
    y_pred = [pred_labels[it.observation_id] for it in items]
    recurring = [c for c in clusters if c.is_recurring_group]
    return {
        "modality": modality,
        "num_items": len(items),
        "num_clusters": len(clusters),
        "num_recurring_groups": len(recurring),
        "mean_recurring_cluster_purity": round(float(np.mean(purities)), 4) if purities else None,
        "nmi": round(float(normalized_mutual_info_score(y_true, y_pred)), 4) if len(set(y_true)) > 1 else None,
        "ari": round(float(adjusted_rand_score(y_true, y_pred)), 4) if len(set(y_true)) > 1 else None,
        "top_clusters": [c.model_dump() for c in clusters[:5]],
    }


def main() -> int:
    svc = get_echoes_service(PROJECT_ROOT, device="auto")
    splits_dir = PROJECT_ROOT / "datasets" / "splits"
    reports_dir = PROJECT_ROOT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    classes = svc.classes

    # ------------------------------------------------------------------
    # 1. IMAGE CLOSED TEST (227) vs HELD-OUT UNFAMILIAR IMAGE TEST (200)
    # ------------------------------------------------------------------
    print("Evaluating frozen Image Open-Set pipeline on image_test (227) & unfamiliar_image_test (200)...")
    img_test_df = pd.read_csv(splits_dir / "image_test.csv", low_memory=False)
    img_unfam_df = pd.read_csv(splits_dir / "unfamiliar_image_test.csv", low_memory=False)

    img_known_records = []
    for _, row in img_test_df.iterrows():
        pred = svc.predict_image(PROJECT_ROOT / str(row["local_path"]), include_embedding=False)
        dec = svc.detect_unfamiliar(pred)
        img_known_records.append(
            {
                "observation_id": str(row["observation_id"]),
                "gt_species": str(row["species_code"]),
                "pred_species": pred.predicted_species,
                "correct_species": bool(pred.predicted_species == str(row["species_code"])),
                "open_set": dec.assessment,
                "novelty_score": dec.novelty_score,
                "cos_dist": float(pred.prototype_cosine_distance or 0.0),
                "conf": float(pred.calibrated_confidence or 0.0),
            }
        )
    ik_df = pd.DataFrame(img_known_records)

    img_unfam_records = []
    img_unfam_items: list[UnfamiliarObservationItem] = []
    img_unfam_gt: list[str] = []
    for _, row in img_unfam_df.iterrows():
        pred = svc.predict_image(PROJECT_ROOT / str(row["local_path"]), include_embedding=True)
        dec = svc.detect_unfamiliar(pred)
        oid = str(row["observation_id"])
        gt = str(row["species_code"])
        img_unfam_records.append(
            {
                "observation_id": oid,
                "gt_species": gt,
                "pred_species": pred.predicted_species,
                "open_set": dec.assessment,
                "novelty_score": dec.novelty_score,
                "cos_dist": float(pred.prototype_cosine_distance or 0.0),
                "conf": float(pred.calibrated_confidence or 0.0),
            }
        )
        if dec.assessment == "POTENTIALLY_UNFAMILIAR" and pred.embedding is not None:
            img_unfam_items.append(
                UnfamiliarObservationItem(
                    observation_id=oid,
                    modality="image",
                    embedding=pred.embedding,
                    timestamp=str(row["observation_date"]) if pd.notna(row.get("observation_date")) else None,
                    predicted_known_nearest=pred.predicted_species,
                    novelty_score=dec.novelty_score,
                )
            )
            img_unfam_gt.append(gt)
    iu_df = pd.DataFrame(img_unfam_records)

    y_ood_img = np.concatenate([np.zeros(len(ik_df)), np.ones(len(iu_df))])
    s_nov_img = np.concatenate([ik_df["novelty_score"].to_numpy(), iu_df["novelty_score"].to_numpy()])
    s_dist_img = np.concatenate([ik_df["cos_dist"].to_numpy(), iu_df["cos_dist"].to_numpy()])
    img_known_cm = confusion_matrix(ik_df["gt_species"], ik_df["pred_species"], labels=classes).tolist()
    img_known_accepted = ik_df[ik_df["open_set"] == "KNOWN"]

    image_eval = {
        "known_test_n": int(len(ik_df)),
        "unfamiliar_test_n": int(len(iu_df)),
        "known_closed_set_accuracy": round(float(ik_df["correct_species"].mean()), 4),
        "known_accepted_accuracy": round(float(img_known_accepted["correct_species"].mean()), 4) if len(img_known_accepted) else None,
        "known_acceptance_rate": round(float((ik_df["open_set"] == "KNOWN").mean()), 4),
        "false_unfamiliar_rate_on_known_test": round(float((ik_df["open_set"] == "POTENTIALLY_UNFAMILIAR").mean()), 4),
        "known_category_breakdown": {k: int((ik_df["open_set"] == k).sum()) for k in CATEGORIES_ORDER},
        "unfamiliar_category_breakdown": {k: int((iu_df["open_set"] == k).sum()) for k in CATEGORIES_ORDER},
        "unfamiliar_strict_recall": round(float((iu_df["open_set"] == "POTENTIALLY_UNFAMILIAR").mean()), 4),
        "unfamiliar_non_known_rejection_rate": round(float((iu_df["open_set"] != "KNOWN").mean()), 4),
        "auroc_novelty_score": round(float(roc_auc_score(y_ood_img, s_nov_img)), 4),
        "auroc_prototype_distance": round(float(roc_auc_score(y_ood_img, s_dist_img)), 4),
        "per_unfamiliar_species_breakdown": iu_df.groupby("gt_species")["open_set"].value_counts().unstack(fill_value=0).to_dict(orient="index"),
        "known_species_confusion_matrix_classes": classes,
        "known_species_confusion_matrix": img_known_cm,
        "unfamiliar_clustering": _eval_unfamiliar_clustering(img_unfam_items, img_unfam_gt, "image"),
    }

    # ------------------------------------------------------------------
    # 2. AUDIO CLOSED TEST (238) vs HELD-OUT UNFAMILIAR AUDIO TEST (249)
    # ------------------------------------------------------------------
    print("Evaluating frozen Audio Open-Set pipeline on audio_test (238) & unfamiliar_audio_test (249)...")
    aud_test_df = pd.read_csv(splits_dir / "audio_test.csv", low_memory=False)
    aud_unfam_df = pd.read_csv(splits_dir / "unfamiliar_audio_test.csv", low_memory=False)

    aud_known_records = []
    for _, row in aud_test_df.iterrows():
        pred = svc.predict_audio(PROJECT_ROOT / str(row["local_path"]), include_embedding=False)
        dec = svc.detect_unfamiliar(pred)
        aud_known_records.append(
            {
                "observation_id": str(row["observation_id"]),
                "gt_species": str(row["species_code"]),
                "pred_species": pred.predicted_species,
                "correct_species": bool(pred.predicted_species == str(row["species_code"])),
                "open_set": dec.assessment,
                "novelty_score": dec.novelty_score,
                "cos_dist": float(pred.prototype_cosine_distance or 0.0),
                "conf": float(pred.calibrated_confidence or 0.0),
            }
        )
    ak_df = pd.DataFrame(aud_known_records)

    aud_unfam_records = []
    aud_unfam_items: list[UnfamiliarObservationItem] = []
    aud_unfam_gt: list[str] = []
    for _, row in aud_unfam_df.iterrows():
        pred = svc.predict_audio(PROJECT_ROOT / str(row["local_path"]), include_embedding=True)
        dec = svc.detect_unfamiliar(pred)
        oid = str(row["observation_id"])
        gt = str(row["species_code"])
        aud_unfam_records.append(
            {
                "observation_id": oid,
                "gt_species": gt,
                "pred_species": pred.predicted_species,
                "open_set": dec.assessment,
                "novelty_score": dec.novelty_score,
                "cos_dist": float(pred.prototype_cosine_distance or 0.0),
                "conf": float(pred.calibrated_confidence or 0.0),
            }
        )
        if dec.assessment == "POTENTIALLY_UNFAMILIAR" and pred.embedding is not None:
            aud_unfam_items.append(
                UnfamiliarObservationItem(
                    observation_id=oid,
                    modality="audio",
                    embedding=pred.embedding,
                    timestamp=str(row["observation_date"]) if pd.notna(row.get("observation_date")) else None,
                    predicted_known_nearest=pred.predicted_species,
                    novelty_score=dec.novelty_score,
                )
            )
            aud_unfam_gt.append(gt)
    au_df = pd.DataFrame(aud_unfam_records)

    y_ood_aud = np.concatenate([np.zeros(len(ak_df)), np.ones(len(au_df))])
    s_nov_aud = np.concatenate([ak_df["novelty_score"].to_numpy(), au_df["novelty_score"].to_numpy()])
    s_dist_aud = np.concatenate([ak_df["cos_dist"].to_numpy(), au_df["cos_dist"].to_numpy()])
    aud_known_cm = confusion_matrix(ak_df["gt_species"], ak_df["pred_species"], labels=classes).tolist()
    aud_known_accepted = ak_df[ak_df["open_set"] == "KNOWN"]

    audio_eval = {
        "known_test_n": int(len(ak_df)),
        "unfamiliar_test_n": int(len(au_df)),
        "known_closed_set_accuracy": round(float(ak_df["correct_species"].mean()), 4),
        "known_accepted_accuracy": round(float(aud_known_accepted["correct_species"].mean()), 4) if len(aud_known_accepted) else None,
        "known_acceptance_rate": round(float((ak_df["open_set"] == "KNOWN").mean()), 4),
        "false_unfamiliar_rate_on_known_test": round(float((ak_df["open_set"] == "POTENTIALLY_UNFAMILIAR").mean()), 4),
        "known_category_breakdown": {k: int((ak_df["open_set"] == k).sum()) for k in CATEGORIES_ORDER},
        "unfamiliar_category_breakdown": {k: int((au_df["open_set"] == k).sum()) for k in CATEGORIES_ORDER},
        "unfamiliar_strict_recall": round(float((au_df["open_set"] == "POTENTIALLY_UNFAMILIAR").mean()), 4),
        "unfamiliar_non_known_rejection_rate": round(float((au_df["open_set"] != "KNOWN").mean()), 4),
        "auroc_novelty_score": round(float(roc_auc_score(y_ood_aud, s_nov_aud)), 4),
        "auroc_prototype_distance": round(float(roc_auc_score(y_ood_aud, s_dist_aud)), 4),
        "per_unfamiliar_species_breakdown": au_df.groupby("gt_species")["open_set"].value_counts().unstack(fill_value=0).to_dict(orient="index"),
        "known_species_confusion_matrix_classes": classes,
        "known_species_confusion_matrix": aud_known_cm,
        "unfamiliar_clustering": _eval_unfamiliar_clustering(aud_unfam_items, aud_unfam_gt, "audio"),
    }

    # ------------------------------------------------------------------
    # 3. ESC-50 FOLD-5 NOISE_TEST (400)
    # ------------------------------------------------------------------
    print("Evaluating ESC-50 Fold-5 noise_test (400 clips)...")
    noise_df = pd.read_csv(splits_dir / "noise_test.csv", low_memory=False)
    noise_records = []
    for _, row in noise_df.iterrows():
        pred = svc.predict_audio(PROJECT_ROOT / str(row["local_path"]), include_embedding=False)
        dec = svc.detect_unfamiliar(pred)
        noise_records.append(
            {
                "observation_id": str(row["observation_id"]),
                "observation_role": str(row["observation_role"]),
                "category": str(row["common_name"]),
                "open_set": dec.assessment,
                "novelty_score": dec.novelty_score,
            }
        )
    nt_df = pd.DataFrame(noise_records)
    nonbird_nt = nt_df[nt_df["observation_role"] != "BIRD_RELATED"]
    bird_nt = nt_df[nt_df["observation_role"] == "BIRD_RELATED"]
    noise_eval = {
        "total_noise_test_n": int(len(nt_df)),
        "non_bird_noise_n": int(len(nonbird_nt)),
        "bird_related_esc50_n": int(len(bird_nt)),
        "non_bird_strict_noise_rate": round(float((nonbird_nt["open_set"] == "NOISE").mean()), 4),
        "non_bird_non_known_rejection_rate": round(float((nonbird_nt["open_set"] != "KNOWN").mean()), 4),
        "non_bird_category_breakdown": {k: int((nonbird_nt["open_set"] == k).sum()) for k in CATEGORIES_ORDER},
        "by_noise_role": nonbird_nt.groupby("observation_role")["open_set"].value_counts().unstack(fill_value=0).to_dict(orient="index"),
        "bird_related_breakdown": {k: int((bird_nt["open_set"] == k).sum()) for k in CATEGORIES_ORDER},
    }

    # ------------------------------------------------------------------
    # 4. WESTERN GHATS SOUNDSCAPE ANNOTATED WINDOWS (Zenodo 16881041)
    # ------------------------------------------------------------------
    print("Evaluating Western Ghats soundscape annotated windows...")
    ss_manifest = pd.read_csv(PROJECT_ROOT / "datasets" / "metadata" / "soundscape_manifest.csv", low_memory=False)
    ss_dl = ss_manifest[ss_manifest["local_path"].notna()].set_index("filename").to_dict(orient="index")
    ann_df = pd.read_csv(PROJECT_ROOT / "datasets" / "raw" / "soundscapes" / "western_ghats" / "metadata" / "annotation.csv")
    ann_dl = ann_df[ann_df["Filename"].isin(ss_dl.keys())].copy()

    known_set = set(classes)
    unfam_set = {"ashpri1", "grejun2", "mawthr1", "whcbar1"}

    # Sample up to 35 unique-species known windows & 35 unfamiliar windows across recordings
    ss_known_rows = ann_dl[ann_dl["Species eBird Code"].isin(known_set)].drop_duplicates(subset=["Filename", "Species eBird Code"]).head(35)
    ss_unfam_rows = ann_dl[ann_dl["Species eBird Code"].isin(unfam_set)].drop_duplicates(subset=["Filename", "Species eBird Code"]).head(35)

    ss_known_eval = []
    for _, ar in ss_known_rows.iterrows():
        fn = str(ar["Filename"])
        lp = PROJECT_ROOT / str(ss_dl[fn]["local_path"])
        st = max(0.0, float(ar["Start Time (s)"]))
        en = max(st + 5.0, float(ar["End Time (s)"]))
        pred = svc.predict_audio(lp, start_sec=st, end_sec=min(st + 10.0, en))
        dec = svc.detect_unfamiliar(pred)
        ss_known_eval.append(
            {
                "filename": fn,
                "gt_species": str(ar["Species eBird Code"]),
                "pred_species": pred.predicted_species,
                "top3": [t.species_code for t in pred.top3_predictions],
                "open_set": dec.assessment,
            }
        )
    ss_unfam_eval = []
    for _, ar in ss_unfam_rows.iterrows():
        fn = str(ar["Filename"])
        lp = PROJECT_ROOT / str(ss_dl[fn]["local_path"])
        st = max(0.0, float(ar["Start Time (s)"]))
        en = max(st + 5.0, float(ar["End Time (s)"]))
        pred = svc.predict_audio(lp, start_sec=st, end_sec=min(st + 10.0, en))
        dec = svc.detect_unfamiliar(pred)
        ss_unfam_eval.append(
            {
                "filename": fn,
                "gt_species": str(ar["Species eBird Code"]),
                "pred_species": pred.predicted_species,
                "open_set": dec.assessment,
            }
        )
    ssk_df = pd.DataFrame(ss_known_eval)
    ssu_df = pd.DataFrame(ss_unfam_eval)
    soundscape_eval = {
        "note": "Real Western Ghats multi-species field soundscapes with overlapping background chorus (out-of-domain vs single-species focal BirdCLEF training).",
        "known_annotated_windows_n": int(len(ssk_df)),
        "known_top1_accuracy": round(float((ssk_df["gt_species"] == ssk_df["pred_species"]).mean()), 4) if len(ssk_df) else None,
        "known_top3_hit_rate": round(float(ssk_df.apply(lambda r: r["gt_species"] in r["top3"], axis=1).mean()), 4) if len(ssk_df) else None,
        "known_category_breakdown": {k: int((ssk_df["open_set"] == k).sum()) for k in CATEGORIES_ORDER},
        "unfamiliar_annotated_windows_n": int(len(ssu_df)),
        "unfamiliar_non_known_rejection_rate": round(float((ssu_df["open_set"] != "KNOWN").mean()), 4) if len(ssu_df) else None,
        "unfamiliar_strict_recall": round(float((ssu_df["open_set"] == "POTENTIALLY_UNFAMILIAR").mean()), 4) if len(ssu_df) else None,
        "unfamiliar_category_breakdown": {k: int((ssu_df["open_set"] == k).sum()) for k in CATEGORIES_ORDER},
    }

    # ------------------------------------------------------------------
    # 5. CAMERA-TRAP ROBUSTNESS SUBSET (Caltech Camera Traps EMPTY_FRAME / OOD)
    # ------------------------------------------------------------------
    print("Evaluating Camera-Trap OOD/empty robustness (60 EMPTY_FRAME + 60 SINGLE_ANIMAL)...")
    cam_df = pd.read_csv(splits_dir / "camera_trap_evaluation.csv", low_memory=False)
    cam_empty = cam_df[cam_df["observation_role"] == "EMPTY_FRAME"].head(30)
    cam_animal = cam_df[cam_df["observation_role"] == "SINGLE_ANIMAL"].head(30)
    cam_res = {}
    for bucket, sub in [("EMPTY_FRAME", cam_empty), ("SINGLE_ANIMAL_NON_BIRD", cam_animal)]:
        cats = []
        for _, row in sub.iterrows():
            p = svc.predict_image(PROJECT_ROOT / str(row["local_path"]))
            d = svc.detect_unfamiliar(p)
            cats.append(d.assessment)
        s = pd.Series(cats)
        cam_res[bucket] = {
            "n": int(len(sub)),
            "non_known_rejection_rate": round(float((s != "KNOWN").mean()), 4),
            "category_breakdown": {k: int((s == k).sum()) for k in CATEGORIES_ORDER},
        }

    # ------------------------------------------------------------------
    # 6. PHASE 6 REAL INVESTIGATION EXAMPLES (6 scenarios)
    # ------------------------------------------------------------------
    print("Running Phase 6 end-to-end investigation examples...")
    known_img_row = img_test_df.iloc[0]
    known_aud_row = aud_test_df[aud_test_df["species_code"] == str(known_img_row["species_code"])].iloc[0]
    diff_aud_row = aud_test_df[aud_test_df["species_code"] != str(known_img_row["species_code"])].iloc[0]
    unfam_img_row = img_unfam_df.iloc[0]
    unfam_aud_row = aud_unfam_df[aud_unfam_df["species_code"] == str(unfam_img_row["species_code"])].iloc[0]
    noise_sample_row = noise_df[noise_df["observation_role"] == "NATURAL_ENVIRONMENTAL"].iloc[0]

    examples = {
        "1_image_only_known_with_ecology": svc.investigate_observation(
            {
                "observation_id": "demo_img_only",
                "image_path": str(PROJECT_ROOT / str(known_img_row["local_path"])),
                "latitude": float(known_img_row["latitude"]) if pd.notna(known_img_row.get("latitude")) else 11.4,
                "longitude": float(known_img_row["longitude"]) if pd.notna(known_img_row.get("longitude")) else 76.7,
                "month": 3,
            }
        ).model_dump(),
        "2_audio_only_known": svc.investigate_observation(
            {
                "observation_id": "demo_aud_only",
                "audio_path": str(PROJECT_ROOT / str(known_aud_row["local_path"])),
                "latitude": 11.41,
                "longitude": 76.70,
                "month": 4,
            }
        ).model_dump(),
        "3_multimodal_agreeing_known": svc.investigate_observation(
            {
                "observation_id": "demo_mm_agree",
                "image_path": str(PROJECT_ROOT / str(known_img_row["local_path"])),
                "audio_path": str(PROJECT_ROOT / str(known_aud_row["local_path"])),
                "latitude": 11.41,
                "longitude": 76.70,
                "month": 4,
            }
        ).model_dump(),
        "4_multimodal_disagreeing_conflict": svc.investigate_observation(
            {
                "observation_id": "demo_mm_conflict",
                "image_path": str(PROJECT_ROOT / str(known_img_row["local_path"])),
                "audio_path": str(PROJECT_ROOT / str(diff_aud_row["local_path"])),
                "latitude": 11.41,
                "longitude": 76.70,
            }
        ).model_dump(),
        "5_unfamiliar_species_multimodal_alert": svc.investigate_observation(
            {
                "observation_id": "demo_unfam_alert",
                "image_path": str(PROJECT_ROOT / str(unfam_img_row["local_path"])),
                "audio_path": str(PROJECT_ROOT / str(unfam_aud_row["local_path"])),
                "latitude": 11.38,
                "longitude": 76.68,
                "month": 2,
            }
        ).model_dump(),
        "6_environmental_noise_rejection": svc.investigate_observation(
            {
                "observation_id": "demo_noise",
                "audio_path": str(PROJECT_ROOT / str(noise_sample_row["local_path"])),
            }
        ).model_dump(),
    }

    report_payload = {
        "thresholds_config": svc.open_set_cfg,
        "image_evaluation": image_eval,
        "audio_evaluation": audio_eval,
        "esc50_noise_test": noise_eval,
        "western_ghats_soundscapes": soundscape_eval,
        "camera_trap_robustness_subset": cam_res,
    }
    (reports_dir / "phase5_open_set_evaluation.json").write_text(
        json.dumps(report_payload, indent=2), encoding="utf-8"
    )
    (reports_dir / "phase6_inference_examples.json").write_text(
        json.dumps(examples, indent=2), encoding="utf-8"
    )

    md = [
        "# ECHOES Phase 5 & Phase 6 Frozen Evaluation Report",
        "",
        "## 1. Image Open-Set Evaluation (`image_test=227` vs `unfamiliar_image_test=200`)",
        f"- Closed-Set Known Top-1 Accuracy: **{image_eval['known_closed_set_accuracy']*100:.2f}%**",
        f"- Accepted-Known Accuracy (`open_set==KNOWN`): **{image_eval['known_accepted_accuracy']*100:.2f}%**",
        f"- Known Acceptance Rate: **{image_eval['known_acceptance_rate']*100:.2f}%**",
        f"- False Unfamiliar Rate on Known Test: **{image_eval['false_unfamiliar_rate_on_known_test']*100:.2f}%**",
        f"- Strict Unfamiliar Recall (`POTENTIALLY_UNFAMILIAR`): **{image_eval['unfamiliar_strict_recall']*100:.2f}%**",
        f"- Unfamiliar Non-Known Rejection Rate (`!= KNOWN`): **{image_eval['unfamiliar_non_known_rejection_rate']*100:.2f}%**",
        f"- AUROC (Novelty Score / Prototype Cosine Distance): **{image_eval['auroc_novelty_score']:.4f}** / **{image_eval['auroc_prototype_distance']:.4f}**",
        "",
        "## 2. Audio Open-Set Evaluation (`audio_test=238` vs `unfamiliar_audio_test=249`)",
        f"- Closed-Set Known Top-1 Accuracy: **{audio_eval['known_closed_set_accuracy']*100:.2f}%**",
        f"- Accepted-Known Accuracy (`open_set==KNOWN`): **{audio_eval['known_accepted_accuracy']*100:.2f}%**",
        f"- Known Acceptance Rate: **{audio_eval['known_acceptance_rate']*100:.2f}%**",
        f"- False Unfamiliar Rate on Known Test: **{audio_eval['false_unfamiliar_rate_on_known_test']*100:.2f}%**",
        f"- Strict Unfamiliar Recall (`POTENTIALLY_UNFAMILIAR`): **{audio_eval['unfamiliar_strict_recall']*100:.2f}%**",
        f"- Unfamiliar Non-Known Rejection Rate (`!= KNOWN`): **{audio_eval['unfamiliar_non_known_rejection_rate']*100:.2f}%**",
        f"- AUROC (Novelty Score / Prototype Cosine Distance): **{audio_eval['auroc_novelty_score']:.4f}** / **{audio_eval['auroc_prototype_distance']:.4f}**",
        "",
        "## 3. ESC-50 Fold-5 Noise Test (`n=400`, non-bird `n=368`)",
        f"- Strict `NOISE` Detection Rate (non-bird): **{noise_eval['non_bird_strict_noise_rate']*100:.2f}%**",
        f"- Non-Known Rejection Rate (`!= KNOWN`, non-bird): **{noise_eval['non_bird_non_known_rejection_rate']*100:.2f}%**",
        f"- Breakdown: `{noise_eval['non_bird_category_breakdown']}`",
        "",
        "## 4. Western Ghats Field Soundscapes (Annotated Excerpts)",
        f"- Known Windows (`n={soundscape_eval['known_annotated_windows_n']}`): Top-1 Acc `{soundscape_eval['known_top1_accuracy']}`, Top-3 Hit `{soundscape_eval['known_top3_hit_rate']}`",
        f"- Unfamiliar Windows (`n={soundscape_eval['unfamiliar_annotated_windows_n']}`): Non-Known Rejection `{soundscape_eval['unfamiliar_non_known_rejection_rate']}`, Strict Unfamiliar `{soundscape_eval['unfamiliar_strict_recall']}`",
        "",
        "## 5. Unfamiliar Observation Clustering",
        f"- Image Clusters: `{image_eval['unfamiliar_clustering']}`",
        f"- Audio Clusters: `{audio_eval['unfamiliar_clustering']}`",
    ]
    (reports_dir / "phase5_phase6_evaluation_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n=== EVALUATION SUMMARY ===")
    print(json.dumps(report_payload, indent=2)[:2500])
    print("\nSaved reports/phase5_open_set_evaluation.json, reports/phase6_inference_examples.json, reports/phase5_phase6_evaluation_report.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
