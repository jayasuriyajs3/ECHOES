"""Phase 5 open-set species recognition using calibrated confidence, entropy, and TRAIN prototypes."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from echoes.investigation.schemas import ModalityPrediction, OpenSetDecision


LOG_10 = math.log(10.0)


def compute_species_prototypes(
    embeddings: np.ndarray,
    species_codes: list[str] | pd.Series,
    classes: list[str],
) -> tuple[np.ndarray, list[str], dict[str, int]]:
    """Construct L2-normalized class prototypes strictly from known training embeddings."""
    z = np.asarray(embeddings, dtype=np.float64)
    norms = np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-12)
    z_unit = z / norms

    sp_arr = np.asarray(list(species_codes), dtype=str)
    protos: list[np.ndarray] = []
    counts: dict[str, int] = {}
    for sp in classes:
        mask = sp_arr == sp
        cnt = int(mask.sum())
        if cnt == 0:
            raise ValueError(f"Zero training embeddings found for known class {sp}")
        centroid = z_unit[mask].mean(axis=0)
        centroid /= max(float(np.linalg.norm(centroid)), 1e-12)
        protos.append(centroid)
        counts[sp] = cnt
    return np.vstack(protos), list(classes), counts


def score_embedding_against_prototypes(
    embedding: np.ndarray,
    prototypes: np.ndarray,
    classes: list[str],
    predicted_species: str | None = None,
) -> dict[str, Any]:
    """Compute nearest cosine similarity & open-set distance against known prototypes."""
    v = np.asarray(embedding, dtype=np.float64).reshape(-1)
    v_unit = v / max(float(np.linalg.norm(v)), 1e-12)
    sims = prototypes @ v_unit
    best_idx = int(np.argmax(sims))
    max_sim = float(np.clip(sims[best_idx], -1.0, 1.0))
    cos_dist = float(max(0.0, 1.0 - max_sim))

    pred_dist = None
    if predicted_species and predicted_species in classes:
        p_idx = classes.index(predicted_species)
        pred_dist = float(max(0.0, 1.0 - float(np.clip(sims[p_idx], -1.0, 1.0))))

    return {
        "nearest_prototype_species": classes[best_idx],
        "max_prototype_cosine_similarity": round(max_sim, 6),
        "prototype_cosine_distance": round(cos_dist, 6),
        "predicted_class_cosine_distance": round(pred_dist, 6) if pred_dist is not None else None,
    }


def compute_open_set_novelty_score(
    calibrated_confidence: float,
    normalized_entropy: float,
    prototype_cosine_distance: float,
    distance_scale: float,
    weights: tuple[float, float, float] = (0.40, 0.25, 0.35),
) -> tuple[float, float, float, float]:
    """Combine confidence uncertainty, normalized entropy, and scaled prototype distance."""
    conf_unc = float(np.clip(1.0 - calibrated_confidence, 0.0, 1.0))
    ent_comp = float(np.clip(normalized_entropy, 0.0, 1.0))
    dist_comp = float(np.clip(prototype_cosine_distance / max(distance_scale, 1e-6), 0.0, 2.0))
    w_c, w_e, w_d = weights
    score = float(w_c * conf_unc + w_e * ent_comp + w_d * dist_comp)
    return round(score, 6), round(conf_unc, 6), round(ent_comp, 6), round(dist_comp, 6)


def _temp_probs_from_raw_prob_vec(raw_probs: np.ndarray, temperature: float) -> np.ndarray:
    logits_proxy = np.log(np.clip(raw_probs, 1e-12, 1.0)) / float(temperature)
    logits_proxy -= logits_proxy.max(axis=1, keepdims=True)
    e = np.exp(logits_proxy)
    return e / e.sum(axis=1, keepdims=True)


def calibrate_and_save_open_set_config(
    project_root: Path,
    output_path: Path | None = None,
) -> dict[str, Any]:
    """Fit prototype centroids on TRAIN and calibrate rejection thresholds STRICTLY on VALIDATION data."""
    import pandas as pd

    root = Path(project_root)
    emb_dir = root / "datasets" / "processed" / "embeddings"
    cal = json.loads((root / "models" / "calibrated" / "calibration_config.json").read_text(encoding="utf-8"))
    mapping = json.loads((root / "models" / "trained" / "image_baseline" / "class_mapping.json").read_text(encoding="utf-8"))
    classes = sorted(mapping["species_to_idx"].keys())

    protos_dir = root / "models" / "open_set"
    protos_dir.mkdir(parents=True, exist_ok=True)

    # Measure acoustic baseline quartiles strictly on audio_validation vs noise_validation (Fold 4)
    audio_qa = pd.read_csv(root / "reports" / "audio_quality_assessment.csv", low_memory=False).set_index("observation_id")
    aud_val_ids = pd.read_csv(root / "datasets" / "splits" / "audio_validation.csv", usecols=["observation_id"])["observation_id"]
    noise_val_df = pd.read_csv(root / "datasets" / "splits" / "noise_validation.csv", usecols=["observation_id", "observation_role"])
    nonbird_noise_val_ids = noise_val_df[noise_val_df["observation_role"] != "BIRD_RELATED"]["observation_id"]

    bird_val_q = audio_qa.loc[aud_val_ids]
    noise_val_q = audio_qa.loc[nonbird_noise_val_ids]
    bird_centroid_p10 = float(np.quantile(bird_val_q["spectral_centroid_hz"].dropna(), 0.10))
    bird_flatness_p90 = float(np.quantile(bird_val_q["spectral_flatness_mean"].dropna(), 0.90))

    config: dict[str, Any] = {
        "calibration_policy": (
            "Prototypes fitted strictly on known TRAIN embeddings. Rejection thresholds calibrated "
            "strictly on known VALIDATION data (+ ESC-50 Fold-4 NOISE_VALIDATION for audio acoustic cues). "
            "Zero held-out unfamiliar species or test files accessed."
        ),
        "weights": {"confidence_uncertainty": 0.40, "entropy": 0.25, "prototype_distance": 0.35},
        "classes": classes,
        "modalities": {},
    }

    for mod, val_pred_rel in [
        ("image", "reports/image_validation_predictions.csv"),
        ("audio", "reports/audio_validation_predictions.csv"),
    ]:
        tr_emb = np.load(emb_dir / f"{mod}_train.npy")
        tr_idx = pd.read_csv(emb_dir / f"{mod}_train_index.csv")
        va_emb = np.load(emb_dir / f"{mod}_validation.npy")
        va_idx = pd.read_csv(emb_dir / f"{mod}_validation_index.csv")
        va_pred = pd.read_csv(root / val_pred_rel)
        temp = float(cal[mod]["final_temperature"])

        protos, proto_classes, counts = compute_species_prototypes(tr_emb, tr_idx["species_code"], classes)
        np.savez(
            protos_dir / f"{mod}_prototypes.npz",
            prototypes=protos.astype(np.float32),
            classes=np.array(proto_classes),
        )

        # Validation distances
        va_unit = va_emb.astype(np.float64)
        va_unit /= np.maximum(np.linalg.norm(va_unit, axis=1, keepdims=True), 1e-12)
        dists = 1.0 - (va_unit @ protos.T).max(axis=1)
        dist_p50 = float(np.quantile(dists, 0.50))
        dist_p85 = float(np.quantile(dists, 0.85))
        dist_p90 = float(np.quantile(dists, 0.90))
        dist_p95 = float(np.quantile(dists, 0.95))

        # Calibrated validation probabilities
        p_raw = np.vstack([[json.loads(s)[sp] for sp in classes] for s in va_pred["probability_distribution_json"]])
        p_cal = _temp_probs_from_raw_prob_vec(p_raw, temp)
        p_sorted = np.sort(p_cal, axis=1)[:, ::-1]
        conf = p_sorted[:, 0]
        margin = p_sorted[:, 0] - p_sorted[:, 1]
        ent_norm = -np.sum(np.clip(p_cal, 1e-12, 1.0) * np.log(np.clip(p_cal, 1e-12, 1.0)), axis=1) / LOG_10

        corr_mask = va_pred["correct"].astype(bool).to_numpy()
        nov_scores = np.array(
            [
                compute_open_set_novelty_score(conf[i], ent_norm[i], dists[i], dist_p90)[0]
                for i in range(len(va_pred))
            ]
        )

        # Set evidence-calibrated thresholds strictly from known-validation quantiles
        if mod == "image":
            # Protect ~90% of correct known validation images while catching distant low-conf OOD
            known_conf_min = 0.65
            known_margin_min = 0.20
            known_novelty_max = round(float(np.quantile(nov_scores[corr_mask], 0.90)), 4)
            known_dist_max = round(dist_p90, 4)
            unfam_novelty_min = round(float(max(np.quantile(nov_scores[corr_mask], 0.95), np.quantile(nov_scores, 0.88))), 4)
            unfam_dist_min = round(float(np.quantile(dists, 0.80)), 4)
            unfam_extreme_dist_min = round(dist_p95, 4)
            extra_noise_cues = {
                "empty_brightness_min": 12.0,
                "empty_brightness_max": 248.0,
                "empty_contrast_min": 10.0,
                "empty_blur_min": 12.0,
            }
        else:
            known_conf_min = 0.60
            known_margin_min = 0.15
            known_novelty_max = round(float(np.quantile(nov_scores[corr_mask], 0.90)), 4)
            known_dist_max = round(dist_p90, 4)
            unfam_novelty_min = round(float(max(np.quantile(nov_scores[corr_mask], 0.95), np.quantile(nov_scores, 0.86))), 4)
            unfam_dist_min = round(float(np.quantile(dists, 0.82)), 4)
            unfam_extreme_dist_min = round(dist_p95, 4)
            extra_noise_cues = {
                "near_silent_silence_pct": 85.0,
                "near_silent_rms_max": 0.0025,
                "broadband_flatness_min": round(max(0.06, bird_flatness_p90 * 0.85), 4),
                "low_centroid_hz_max": round(min(1350.0, bird_centroid_p10 * 0.96), 2),
                "noise_conf_ceiling": 0.72,
                "noise_dist_min": round(dist_p85, 4),
            }

        config["modalities"][mod] = {
            "temperature": temp,
            "prototype_file": f"models/open_set/{mod}_prototypes.npz",
            "train_prototype_counts": counts,
            "validation_samples": int(len(va_pred)),
            "validation_distance_quantiles": {
                "p50": round(dist_p50, 6),
                "p85": round(dist_p85, 6),
                "p90": round(dist_p90, 6),
                "p95": round(dist_p95, 6),
            },
            "distance_scale": round(dist_p90, 6),
            "known_conf_min": known_conf_min,
            "known_margin_min": known_margin_min,
            "known_novelty_max": known_novelty_max,
            "known_dist_max": known_dist_max,
            "unfam_novelty_min": unfam_novelty_min,
            "unfam_dist_min": unfam_dist_min,
            "unfam_extreme_dist_min": unfam_extreme_dist_min,
            "noise_cues": extra_noise_cues,
            "noise_validation_reference": (
                {
                    "n_nonbird_val": int(len(noise_val_q)),
                    "bird_val_centroid_p10_hz": round(bird_centroid_p10, 2),
                    "bird_val_flatness_p90": round(bird_flatness_p90, 5),
                }
                if mod == "audio"
                else {}
            ),
        }

    out_path = output_path or (root / "configs" / "open_set_thresholds.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
    return config


def detect_unfamiliar(
    prediction: ModalityPrediction,
    threshold_cfg: dict[str, Any],
) -> OpenSetDecision:
    """Classify a single modality observation into KNOWN, AMBIGUOUS, POTENTIALLY_UNFAMILIAR, NOISE, or INSUFFICIENT_EVIDENCE."""
    mod = prediction.modality
    mcfg = threshold_cfg["modalities"][mod]

    # 1. Missing, unreadable, corrupted, or empty input -> INSUFFICIENT_EVIDENCE
    if prediction.status != "OK" or prediction.quality.decoding_status != "OK":
        return OpenSetDecision(
            modality=mod,
            assessment="INSUFFICIENT_EVIDENCE",
            novelty_score=1.0,
            confidence_uncertainty=1.0,
            entropy_component=1.0,
            prototype_distance_component=1.0,
            calibrated_confidence=0.0,
            margin_top1_vs_top2=0.0,
            prototype_cosine_distance=1.0,
            thresholds_used=mcfg,
            reasons=[
                f"Modality status={prediction.status} / decode={prediction.quality.decoding_status}: "
                + (prediction.error_message or "unusable input.")
            ],
        )

    qa = prediction.quality
    qm = qa.metrics
    flags = set(qa.flags)
    conf = float(prediction.calibrated_confidence or 0.0)
    margin = float(prediction.margin_top1_vs_top2 or 0.0)
    ent_norm = float(prediction.normalized_entropy or 0.0)
    cos_dist = float(prediction.prototype_cosine_distance or 0.0)

    weights = threshold_cfg.get("weights") or {}
    w_tuple = (
        float(weights.get("confidence_uncertainty", 0.40)),
        float(weights.get("entropy", 0.25)),
        float(weights.get("prototype_distance", 0.35)),
    )
    novelty, u_conf, u_ent, u_dist = compute_open_set_novelty_score(
        conf, ent_norm, cos_dist, float(mcfg["distance_scale"]), weights=w_tuple
    )

    reasons: list[str] = []
    ncues = mcfg.get("noise_cues") or {}

    if mod == "audio":
        rms = float(qm.get("rms_energy", 0.0))
        sil = float(qm.get("silence_pct", 0.0))
        flat = float(qm.get("spectral_flatness_mean", 0.0))
        cent = float(qm.get("spectral_centroid_hz", 0.0))
        dur = float(qm.get("duration_sec", 0.0))

        # Check empty / zero signal first
        if "IS_EMPTY_OR_NEAR_SILENT" in flags and rms < 1e-4:
            reasons.append(f"Near-zero acoustic signal energy (rms={rms:.6f}, silence={sil:.1f}%).")
            return OpenSetDecision(
                modality=mod,
                assessment="INSUFFICIENT_EVIDENCE",
                novelty_score=novelty,
                confidence_uncertainty=u_conf,
                entropy_component=u_ent,
                prototype_distance_component=u_dist,
                calibrated_confidence=conf,
                margin_top1_vs_top2=margin,
                prototype_cosine_distance=cos_dist,
                thresholds_used=mcfg,
                reasons=reasons,
            )

        if str(ncues.get("strategy", "v1")) == "multi_cue_v2":
            seg_stats = prediction.audio_segment_stats
            usable_seg = int(seg_stats.usable_non_silent_segments) if seg_stats is not None else 0
            seg_disagree = float(seg_stats.segment_disagreement_score) if seg_stats is not None else 1.0

            near_silent_bg = sil >= float(ncues.get("near_silent_silence_pct", 85.0)) and (
                conf < float(ncues.get("near_silent_conf_max", 0.72))
                or rms <= float(ncues.get("near_silent_rms_max", 0.0025))
            )
            # Protect coherent, tonal avian vocalizations (e.g. low-frequency cuckoo/koel calls)
            is_tonal_coherent_bird = (
                usable_seg >= int(ncues.get("tonal_bird_guard_min_segments", 2))
                and seg_disagree <= float(ncues.get("tonal_bird_guard_seg_disagree_max", 0.15))
                and conf >= float(ncues.get("tonal_bird_guard_conf_min", 0.65))
                and flat < float(ncues.get("tonal_bird_guard_flatness_max", 0.04))
                and cos_dist < float(ncues.get("tonal_bird_guard_dist_max", 0.22))
            )

            dist_far = cos_dist >= float(ncues.get("noise_dist_min", 0.205))
            dist_very_far = cos_dist >= float(ncues.get("noise_very_far_dist_min", 0.24))
            dist_extreme = cos_dist >= float(ncues.get("noise_extreme_dist_min", 0.34))
            low_conf = conf < float(ncues.get("noise_conf_ceiling", 0.70))
            low_margin = margin < float(ncues.get("noise_margin_ceiling", 0.45))
            broadband = flat >= float(ncues.get("broadband_flatness_min", 0.065))
            low_cent = 0.0 < cent <= float(ncues.get("low_centroid_hz_max", 1300.0))
            high_sil = sil >= float(ncues.get("high_silence_pct_min", 40.0))

            multi_cue_noise = (not is_tonal_coherent_bird) and (
                (broadband and dist_far and (low_conf or dist_very_far))
                or (low_cent and dist_far and (low_conf or low_margin or broadband or dist_extreme))
                or (dist_very_far and low_conf and (low_margin or broadband or low_cent or high_sil))
            )
            if near_silent_bg or multi_cue_noise:
                if near_silent_bg:
                    reasons.append(
                        f"Dominated by near-silent frames (silence={sil:.1f}%, rms={rms:.4f}) "
                        f"without confident avian signal (confidence={conf:.3f})."
                    )
                else:
                    matched_cues: list[str] = []
                    if broadband:
                        matched_cues.append(f"broadband spectrum (flatness={flat:.4f})")
                    if low_cent:
                        matched_cues.append(f"low spectral centroid ({cent:.1f} Hz)")
                    if high_sil:
                        matched_cues.append(f"sparse vocal energy (silence={sil:.1f}%)")
                    if low_conf:
                        matched_cues.append(f"uncertain species match (confidence={conf:.3f})")
                    elif dist_extreme:
                        matched_cues.append(
                            f"extreme acoustic embedding distance ({cos_dist:.4f}) overriding raw softmax confidence"
                        )
                    matched_cues.append(f"out-of-cluster prototype distance ({cos_dist:.4f})")
                    reasons.append("Multi-cue non-bird noise signature: " + ", ".join(matched_cues) + ".")
                return OpenSetDecision(
                    modality=mod,
                    assessment="NOISE",
                    novelty_score=novelty,
                    confidence_uncertainty=u_conf,
                    entropy_component=u_ent,
                    prototype_distance_component=u_dist,
                    calibrated_confidence=conf,
                    margin_top1_vs_top2=margin,
                    prototype_cosine_distance=cos_dist,
                    thresholds_used=mcfg,
                    reasons=reasons,
                )
        else:
            # Legacy v1 noise rules (retained strictly for baseline comparison parity)
            near_silent_bg = sil >= float(ncues.get("near_silent_silence_pct", 85.0)) and conf < float(
                ncues.get("noise_conf_ceiling", 0.72)
            )
            low_freq_or_broadband_noise = (
                (cent > 0.0 and cent <= float(ncues.get("low_centroid_hz_max", 1350.0)))
                or flat >= float(ncues.get("broadband_flatness_min", 0.06))
            ) and (
                cos_dist >= float(ncues.get("noise_dist_min", 0.16))
                or conf < float(ncues.get("noise_conf_ceiling", 0.72))
            )
            if near_silent_bg or low_freq_or_broadband_noise:
                if near_silent_bg:
                    reasons.append(
                        f"Dominated by silent/background frames (silence={sil:.1f}%, rms={rms:.4f}) with low bird confidence ({conf:.3f})."
                    )
                else:
                    reasons.append(
                        f"Acoustic noise signature (spectral_centroid={cent:.1f} Hz, flatness={flat:.4f}) paired with "
                        f"out-of-cluster distance ({cos_dist:.4f}) / low confidence ({conf:.3f})."
                    )
                return OpenSetDecision(
                    modality=mod,
                    assessment="NOISE",
                    novelty_score=novelty,
                    confidence_uncertainty=u_conf,
                    entropy_component=u_ent,
                    prototype_distance_component=u_dist,
                    calibrated_confidence=conf,
                    margin_top1_vs_top2=margin,
                    prototype_cosine_distance=cos_dist,
                    thresholds_used=mcfg,
                    reasons=reasons,
                )

        # Very short unusable audio (< 0.4s) with low confidence -> insufficient evidence
        if dur < 0.4 and conf < float(mcfg["known_conf_min"]):
            reasons.append(f"Clip too short ({dur:.2f}s) for reliable classification.")
            return OpenSetDecision(
                modality=mod,
                assessment="INSUFFICIENT_EVIDENCE",
                novelty_score=novelty,
                confidence_uncertainty=u_conf,
                entropy_component=u_ent,
                prototype_distance_component=u_dist,
                calibrated_confidence=conf,
                margin_top1_vs_top2=margin,
                prototype_cosine_distance=cos_dist,
                thresholds_used=mcfg,
                reasons=reasons,
            )
    else:
        bright = float(qm.get("brightness_mean", 128.0))
        contrast = float(qm.get("contrast_std", 40.0))
        blur = float(qm.get("blur_laplacian_var", 100.0))
        # Blank / lens-covered / featureless image
        is_blank_or_featureless = (
            bright <= float(ncues.get("empty_brightness_min", 12.0))
            or bright >= float(ncues.get("empty_brightness_max", 248.0))
            or contrast <= float(ncues.get("empty_contrast_min", 10.0))
        ) and conf < 0.60
        if is_blank_or_featureless:
            reasons.append(
                f"Featureless/dark/blown-out frame (brightness={bright:.1f}, contrast={contrast:.1f}) with low confidence ({conf:.3f})."
            )
            return OpenSetDecision(
                modality=mod,
                assessment="INSUFFICIENT_EVIDENCE",
                novelty_score=novelty,
                confidence_uncertainty=u_conf,
                entropy_component=u_ent,
                prototype_distance_component=u_dist,
                calibrated_confidence=conf,
                margin_top1_vs_top2=margin,
                prototype_cosine_distance=cos_dist,
                thresholds_used=mcfg,
                reasons=reasons,
            )
        if blur < float(ncues.get("empty_blur_min", 12.0)) and conf < 0.60:
            reasons.append(f"Extreme blur (laplacian_var={blur:.1f}) degrades reliability below threshold.")
            return OpenSetDecision(
                modality=mod,
                assessment="AMBIGUOUS",
                novelty_score=novelty,
                confidence_uncertainty=u_conf,
                entropy_component=u_ent,
                prototype_distance_component=u_dist,
                calibrated_confidence=conf,
                margin_top1_vs_top2=margin,
                prototype_cosine_distance=cos_dist,
                thresholds_used=mcfg,
                reasons=reasons,
            )

    # Check POTENTIALLY_UNFAMILIAR vs AMBIGUOUS vs KNOWN
    unfam_nov = float(mcfg["unfam_novelty_min"])
    unfam_dist = float(mcfg["unfam_dist_min"])
    unfam_ext_dist = float(mcfg["unfam_extreme_dist_min"])

    is_unfamiliar = (
        (novelty >= unfam_nov and cos_dist >= unfam_dist)
        or (cos_dist >= unfam_ext_dist and conf < float(mcfg["known_conf_min"]) + 0.12)
    )
    if is_unfamiliar:
        reasons.append(
            f"Elevated open-set novelty ({novelty:.3f} >= {unfam_nov:.3f}) and embedding distance "
            f"from known species prototypes (cos_dist={cos_dist:.4f}, nearest={prediction.nearest_prototype_species})."
        )
        return OpenSetDecision(
            modality=mod,
            assessment="POTENTIALLY_UNFAMILIAR",
            novelty_score=novelty,
            confidence_uncertainty=u_conf,
            entropy_component=u_ent,
            prototype_distance_component=u_dist,
            calibrated_confidence=conf,
            margin_top1_vs_top2=margin,
            prototype_cosine_distance=cos_dist,
            thresholds_used=mcfg,
            reasons=reasons,
        )

    is_known = (
        conf >= float(mcfg["known_conf_min"])
        and margin >= float(mcfg["known_margin_min"])
        and novelty <= float(mcfg["known_novelty_max"])
        and cos_dist <= float(mcfg["known_dist_max"])
        and qa.severity != "POOR"
    )
    if is_known:
        reasons.append(
            f"Calibrated confidence ({conf:.3f} >= {mcfg['known_conf_min']}), margin ({margin:.3f}), "
            f"novelty ({novelty:.3f}), and prototype distance ({cos_dist:.4f}) lie inside calibrated known bounds."
        )
        return OpenSetDecision(
            modality=mod,
            assessment="KNOWN",
            novelty_score=novelty,
            confidence_uncertainty=u_conf,
            entropy_component=u_ent,
            prototype_distance_component=u_dist,
            calibrated_confidence=conf,
            margin_top1_vs_top2=margin,
            prototype_cosine_distance=cos_dist,
            thresholds_used=mcfg,
            reasons=reasons,
        )

    # Otherwise AMBIGUOUS (competing known species or moderate/degraded confidence without strong novelty)
    if conf < float(mcfg["known_conf_min"]) or margin < float(mcfg["known_margin_min"]):
        reasons.append(
            f"Uncertain known-species separation (conf={conf:.3f}, margin={margin:.3f}, ent_norm={ent_norm:.3f}) "
            f"without exceeding unfamiliar prototype distance threshold ({cos_dist:.4f} < {unfam_dist:.4f})."
        )
    if qa.severity == "POOR":
        reasons.append(f"Poor signal quality flags ({', '.join(qa.flags)}) prevent routine KNOWN acceptance.")
    if not reasons:
        reasons.append(
            f"Borderline novelty ({novelty:.3f}) / prototype distance ({cos_dist:.4f}) warrants AMBIGUOUS triage."
        )
    return OpenSetDecision(
        modality=mod,
        assessment="AMBIGUOUS",
        novelty_score=novelty,
        confidence_uncertainty=u_conf,
        entropy_component=u_ent,
        prototype_distance_component=u_dist,
        calibrated_confidence=conf,
        margin_top1_vs_top2=margin,
        prototype_cosine_distance=cos_dist,
        thresholds_used=mcfg,
        reasons=reasons,
    )
