"""Feature engineering pipeline producing both replicate-level and site x species x wave matrices."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ghost_population.datasets.schema import WAVE_ORDER
from ghost_population.preprocessing.cleaner import CleanedGhostDataset
from ghost_population.preprocessing.transformations import diel_suitability_bonus, safe_logit


def build_replicate_frame(cleaned: CleanedGhostDataset) -> pd.DataFrame:
    """Construct joined replicate-level (57,600 rows) dataframe with habitat, survey, and species context.

    Zero target leakage: never touches `reference_occupancy`; attaches CAL labels only separately in CV/training.
    """
    det = cleaned.detector_outputs.copy()
    surv = cleaned.surveys.copy()
    sites = cleaned.sites.copy()
    sp = cleaned.species.copy()
    hab = cleaned.habitat_by_wave[
        ["site_id", "wave", "canopy_fraction", "fragmentation", "disturbance_index", "water_availability"]
    ].copy()

    df = (
        det.merge(surv, on="survey_id", how="left")
        .merge(sites, on="site_id", how="left")
        .merge(sp, on="species_id", how="left")
        .merge(hab, on=["site_id", "wave"], how="left")
    )

    df["is_f2"] = (df["firmware"] == "F2").astype(float)
    df["is_audio"] = (df["modality"] == "audio").astype(float)
    df["is_operational"] = (df["active_minutes"].fillna(0.0) > 0.0) & (
        df["model_score"].notna() | df["reported_detection"].notna()
    )
    df["effort_clean"] = df["effort_fraction"].fillna(0.0).clip(0.0, 1.0)
    df["modality_suitability"] = np.where(
        df["modality"] == "audio",
        df["audio_suitability"],
        df["camera_suitability"],
    )
    df["diel_alignment"] = [
        diel_suitability_bonus(g, t) for g, t in zip(df["guild"], df["time_of_day"])
    ]
    df["noise_clean"] = df["noise_index"].fillna(df["noise_index"].median())
    df["obstruction_clean"] = df["obstruction_index"].fillna(df["obstruction_index"].median())
    df["rain_clean"] = df["rain_index"].fillna(df["rain_index"].median())
    # Acoustic surveys suffer most from noise+rain; cameras suffer most from obstruction+rain
    df["sensor_degradation"] = np.where(
        df["modality"] == "audio",
        0.55 * df["noise_clean"] + 0.35 * df["rain_clean"] + 0.10 * df["obstruction_clean"],
        0.55 * df["obstruction_clean"] + 0.30 * df["rain_clean"] + 0.15 * df["noise_clean"],
    )
    df["score_logit"] = np.where(
        df["model_score"].notna(),
        safe_logit(df["model_score"].fillna(0.5)),
        np.nan,
    )
    df["log1p_events"] = np.where(
        df["event_count"].notna(),
        np.log1p(df["event_count"].fillna(0.0)),
        np.nan,
    )
    return df


def build_site_wave_panel(cleaned: CleanedGhostDataset, replicate_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate clean replicate evidence into the 4,800 (120 sites x 10 species x 4 waves) unit panel.

    Note: Missing habitat/survey values never fabricate fake sightings; zero-active outages are excluded
    from naive average score/detection denominators while tracked explicitly in effort/outage features.
    """
    sites = cleaned.sites.copy()
    sp = cleaned.species.copy()
    hab = cleaned.habitat_by_wave.sort_values(["site_id", "wave_idx"]).copy()

    # Dynamic habitat trajectories relative to W0 and previous wave (purely site-local covariates)
    w0_hab = (
        hab[hab["wave"] == "W0"][
            ["site_id", "canopy_fraction", "fragmentation", "disturbance_index", "water_availability"]
        ]
        .rename(
            columns={
                "canopy_fraction": "w0_canopy",
                "fragmentation": "w0_frag",
                "disturbance_index": "w0_disturb",
                "water_availability": "w0_water",
            }
        )
    )
    hab = hab.merge(w0_hab, on="site_id", how="left")
    hab["delta_canopy_w0"] = hab["canopy_fraction"] - hab["w0_canopy"]
    hab["delta_frag_w0"] = hab["fragmentation"] - hab["w0_frag"]
    hab["delta_disturb_w0"] = hab["disturbance_index"] - hab["w0_disturb"]
    hab["delta_water_w0"] = hab["water_availability"] - hab["w0_water"]
    hab["step_delta_canopy"] = hab.groupby("site_id")["canopy_fraction"].diff().fillna(0.0)
    hab["step_delta_frag"] = hab.groupby("site_id")["fragmentation"].diff().fillna(0.0)

    # Scaffold every (site_id, species_id, wave) cell (120 * 10 * 4 = 4800)
    scaffold = hab.assign(_k=1).merge(sp.assign(_k=1), on="_k").drop(columns=["_k"])
    scaffold = scaffold.merge(sites, on="site_id", how="left")

    # Survey effort summaries at (site_id, wave)
    surv_op = replicate_df[replicate_df["is_operational"]].copy()
    sw_all = replicate_df.groupby(["site_id", "species_id", "wave"], as_index=False).agg(
        total_replicates=("survey_id", "count"),
        operational_replicates=("is_operational", "sum"),
        outage_replicates=("is_outage", "sum"),
        mean_effort_frac=("effort_clean", "mean"),
        total_active_minutes=("active_minutes", lambda s: float(s.fillna(0.0).sum())),
        f2_fraction=("is_f2", "mean"),
        f1_fraction=("is_f2", lambda s: float(1.0 - s.mean())),
        mean_noise=("noise_clean", "mean"),
        mean_obstruction=("obstruction_clean", "mean"),
        mean_rain=("rain_clean", "mean"),
        mean_degradation=("sensor_degradation", "mean"),
    )

    # Operational detector summaries
    if len(surv_op) > 0:
        surv_op["w_eff_det"] = surv_op["reported_detection"].fillna(0.0) * surv_op["effort_clean"]
        surv_op["w_eff_scr"] = surv_op["model_score"].fillna(0.0) * surv_op["effort_clean"]
        surv_op["w_qual"] = (
            surv_op["effort_clean"] * (1.0 - 0.5 * surv_op["sensor_degradation"]) * (0.4 + 0.6 * surv_op["modality_suitability"])
        ).clip(0.01, 2.0)
        surv_op["w_qual_scr"] = surv_op["model_score"].fillna(0.0) * surv_op["w_qual"]
        surv_op["w_qual_rep"] = surv_op["reported_detection"].fillna(0.0) * surv_op["w_qual"]

        op_agg = surv_op.groupby(["site_id", "species_id", "wave"], as_index=False).agg(
            naive_rep_rate=("reported_detection", "mean"),
            pos_rep_count=("reported_detection", "sum"),
            mean_model_score=("model_score", "mean"),
            max_model_score=("model_score", "max"),
            std_model_score=("model_score", "std"),
            p75_model_score=("model_score", lambda s: float(np.nanquantile(s, 0.75)) if s.notna().any() else np.nan),
            mean_event_count=("event_count", "mean"),
            sum_event_count=("event_count", "sum"),
            effort_sum_op=("effort_clean", "sum"),
            w_eff_det_sum=("w_eff_det", "sum"),
            w_eff_scr_sum=("w_eff_scr", "sum"),
            w_qual_sum=("w_qual", "sum"),
            w_qual_scr_sum=("w_qual_scr", "sum"),
            w_qual_rep_sum=("w_qual_rep", "sum"),
            mean_diel_align_pos_rep=(
                "diel_alignment",
                lambda s: float(s.mean()),
            ),
        )
        op_agg["effort_weighted_rep_rate"] = op_agg["w_eff_det_sum"] / np.maximum(op_agg["effort_sum_op"], 1e-6)
        op_agg["effort_weighted_score"] = op_agg["w_eff_scr_sum"] / np.maximum(op_agg["effort_sum_op"], 1e-6)
        op_agg["quality_weighted_score"] = op_agg["w_qual_scr_sum"] / np.maximum(op_agg["w_qual_sum"], 1e-6)
        op_agg["quality_weighted_rep_rate"] = op_agg["w_qual_rep_sum"] / np.maximum(op_agg["w_qual_sum"], 1e-6)
        op_agg = op_agg.drop(columns=["w_eff_det_sum", "w_eff_scr_sum", "w_qual_sum", "w_qual_scr_sum", "w_qual_rep_sum"])

        # Separate F1 vs F2 and Audio vs Camera breakdowns
        f1_agg = (
            surv_op[surv_op["firmware"] == "F1"]
            .groupby(["site_id", "species_id", "wave"], as_index=False)
            .agg(f1_score_mean=("model_score", "mean"), f1_rep_rate=("reported_detection", "mean"), f1_n=("survey_id", "count"))
        )
        f2_agg = (
            surv_op[surv_op["firmware"] == "F2"]
            .groupby(["site_id", "species_id", "wave"], as_index=False)
            .agg(f2_score_mean=("model_score", "mean"), f2_rep_rate=("reported_detection", "mean"), f2_n=("survey_id", "count"))
        )
        aud_agg = (
            surv_op[surv_op["modality"] == "audio"]
            .groupby(["site_id", "species_id", "wave"], as_index=False)
            .agg(audio_score_mean=("model_score", "mean"), audio_rep_rate=("reported_detection", "mean"))
        )
        cam_agg = (
            surv_op[surv_op["modality"] == "camera"]
            .groupby(["site_id", "species_id", "wave"], as_index=False)
            .agg(camera_score_mean=("model_score", "mean"), camera_rep_rate=("reported_detection", "mean"))
        )
    else:
        op_agg = pd.DataFrame(columns=["site_id", "species_id", "wave"])
        f1_agg = op_agg
        f2_agg = op_agg
        aud_agg = op_agg
        cam_agg = op_agg

    panel = (
        scaffold.merge(sw_all, on=["site_id", "species_id", "wave"], how="left")
        .merge(op_agg, on=["site_id", "species_id", "wave"], how="left")
        .merge(f1_agg, on=["site_id", "species_id", "wave"], how="left")
        .merge(f2_agg, on=["site_id", "species_id", "wave"], how="left")
        .merge(aud_agg, on=["site_id", "species_id", "wave"], how="left")
        .merge(cam_agg, on=["site_id", "species_id", "wave"], how="left")
    )

    cal_set = set(cleaned.reference_occupancy["site_id"].unique())
    panel["partition"] = np.where(panel["site_id"].isin(cal_set), "CAL", "BLIND")
    panel["wave_idx"] = panel["wave"].map(WAVE_ORDER)
    panel["operational_fraction"] = panel["operational_replicates"] / np.maximum(panel["total_replicates"], 1.0)
    panel["outage_fraction"] = panel["outage_replicates"] / np.maximum(panel["total_replicates"], 1.0)
    panel["std_model_score"] = panel["std_model_score"].fillna(0.0)
    panel["pos_rep_count"] = panel["pos_rep_count"].fillna(0.0)
    panel["sum_event_count"] = panel["sum_event_count"].fillna(0.0)
    panel["f1_n"] = panel["f1_n"].fillna(0.0)
    panel["f2_n"] = panel["f2_n"].fillna(0.0)

    # Attach CAL targets strictly for CAL sites (NaN for BLIND sites)
    ref_clean = cleaned.reference_occupancy[["site_id", "species_id", "wave", "occupied"]].copy()
    panel = panel.merge(ref_clean, on=["site_id", "species_id", "wave"], how="left")
    panel = panel.sort_values(["site_id", "species_id", "wave_idx"]).reset_index(drop=True)
    return panel
