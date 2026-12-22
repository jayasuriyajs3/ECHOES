"""Transparent species scoring, shortlisting, and known/unfamiliar partitioning."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd


@dataclass(frozen=True)
class SelectionPreferences:
    """Preferred (non-rigid) targets for known and held-out unfamiliar species."""

    target_known_count: int = 10
    target_unfamiliar_count: int = 4
    known_audio_target: int = 100
    known_image_target: int = 150
    known_min_audio: int = 100
    known_min_images: int = 150
    known_min_authors: int = 35
    unfamiliar_audio_target: int = 50
    unfamiliar_image_target: int = 50
    unfamiliar_min_audio: int = 45
    unfamiliar_min_images: int = 100
    unfamiliar_min_authors: int = 20


def _bounded_ratio(value: float, target: float) -> float:
    if target <= 0:
        return 0.0
    return min(max(float(value) / float(target), 0.0), 1.0)


def build_species_availability_matrix(
    birdclef_df: pd.DataFrame,
    image_df: pd.DataFrame,
    initial_named_labels: set[str] | None = None,
) -> pd.DataFrame:
    """Merge BirdCLEF audio metadata and iNaturalist image availability cleanly."""
    initial_named_labels = initial_named_labels or set()

    merged = pd.merge(
        image_df,
        birdclef_df,
        on="primary_label",
        how="outer",
        suffixes=("_inat", "_bc"),
    )

    rows: list[dict[str, Any]] = []
    for _, r in merged.iterrows():
        label = str(r.get("primary_label", "")).strip()
        if not label:
            continue

        # Only include rows that were either checked on iNaturalist or have BirdCLEF stats
        api_status = str(r.get("api_status", "NOT_QUERIED")) if pd.notna(r.get("api_status")) else "NOT_QUERIED"
        in_image_audit = api_status != "NOT_QUERIED"
        if not in_image_audit and label not in initial_named_labels:
            # Keep the matrix focused on audited candidates + all initial named species
            continue

        primary_audio = int(r.get("primary_recordings", 0) if pd.notna(r.get("primary_recordings")) else 0)
        sec_only_audio = int(r.get("secondary_only_recordings", 0) if pd.notna(r.get("secondary_only_recordings")) else 0)
        unique_authors = int(r.get("unique_authors", 0) if pd.notna(r.get("unique_authors")) else 0)
        mean_rating = float(r.get("mean_rating", 0.0) if pd.notna(r.get("mean_rating")) else 0.0)
        hq_audio = int(r.get("high_quality_recordings_ge_3_5", 0) if pd.notna(r.get("high_quality_recordings_ge_3_5")) else 0)
        india_audio = int(r.get("india_bbox_recordings", 0) if pd.notna(r.get("india_bbox_recordings")) else 0)
        wg_audio = int(r.get("western_ghats_bbox_recordings", 0) if pd.notna(r.get("western_ghats_bbox_recordings")) else 0)
        coords_audio = int(r.get("recordings_with_coords", 0) if pd.notna(r.get("recordings_with_coords")) else 0)

        eligible_images = int(r.get("eligible_licensed_photo_obs", 0) if pd.notna(r.get("eligible_licensed_photo_obs")) else 0)
        india_images = int(r.get("india_eligible_photo_obs", 0) if pd.notna(r.get("india_eligible_photo_obs")) else 0)
        wg_images = int(r.get("western_ghats_eligible_photo_obs", 0) if pd.notna(r.get("western_ghats_eligible_photo_obs")) else 0)
        rg_images = int(r.get("research_grade_with_photos", 0) if pd.notna(r.get("research_grade_with_photos")) else 0)
        total_inat_obs = int(r.get("total_observations", 0) if pd.notna(r.get("total_observations")) else 0)

        common_name = str(
            r.get("common_name")
            if pd.notna(r.get("common_name")) and str(r.get("common_name")).strip()
            else r.get("query_common_name", "")
        )
        scientific_name = str(
            r.get("scientific_name")
            if pd.notna(r.get("scientific_name")) and str(r.get("scientific_name")).strip()
            else r.get("query_scientific_name", "")
        )

        # Transparent 0-100 composite score
        audio_score = 22.0 * _bounded_ratio(primary_audio, 120)
        image_score = 18.0 * (
            0.5 * _bounded_ratio(eligible_images, 200)
            + 0.5 * _bounded_ratio(india_images, 150)
        )
        quality_ratio = (hq_audio / primary_audio) if primary_audio > 0 else 0.0
        quality_score = 15.0 * (0.5 * quality_ratio + 0.5 * _bounded_ratio(mean_rating, 4.5))
        contributor_score = 15.0 * _bounded_ratio(unique_authors, 45)
        wg_audio_share = (wg_audio / primary_audio) if primary_audio > 0 else 0.0
        india_audio_share = (india_audio / primary_audio) if primary_audio > 0 else 0.0
        regional_score = 20.0 * (
            0.35 * _bounded_ratio(wg_audio, 40)
            + 0.25 * _bounded_ratio(wg_audio_share, 0.35)
            + 0.20 * _bounded_ratio(india_audio_share, 0.65)
            + 0.20 * _bounded_ratio(wg_images, 200)
        )
        eco_meta_ratio = (coords_audio / primary_audio) if primary_audio > 0 else 0.0
        eco_score = 10.0 * (0.5 * eco_meta_ratio + 0.5 * _bounded_ratio(wg_images, 100))
        composite_score = round(
            audio_score + image_score + quality_score + contributor_score + regional_score + eco_score,
            2,
        )

        verified_multimodal = (
            api_status == "VERIFIED"
            and primary_audio > 0
            and eligible_images > 0
        )

        rows.append(
            {
                "primary_label": label,
                "common_name": common_name,
                "scientific_name": scientific_name,
                "ebird_order": str(r.get("ebird_order", "") if pd.notna(r.get("ebird_order")) else ""),
                "ebird_family": str(r.get("ebird_family", "") if pd.notna(r.get("ebird_family")) else ""),
                "inat_taxon_id": int(r["inat_taxon_id"]) if pd.notna(r.get("inat_taxon_id")) else None,
                "in_initial_named_list": label in initial_named_labels,
                "api_status": api_status,
                "verified_multimodal": verified_multimodal,
                "primary_audio_recordings": primary_audio,
                "secondary_only_audio": sec_only_audio,
                "unique_audio_authors": unique_authors,
                "mean_audio_rating": round(mean_rating, 3) if primary_audio > 0 else 0.0,
                "hq_audio_recordings": hq_audio,
                "india_audio_recordings": india_audio,
                "wg_audio_recordings": wg_audio,
                "total_inat_observations": total_inat_obs,
                "rg_photo_observations": rg_images,
                "eligible_licensed_photos": eligible_images,
                "india_eligible_photos": india_images,
                "wg_eligible_photos": wg_images,
                "downloaded_validated_images": 0,
                "composite_score": composite_score,
            }
        )

    matrix_df = pd.DataFrame(rows).sort_values(
        by=["composite_score", "primary_audio_recordings", "wg_audio_recordings"],
        ascending=[False, False, False],
    ).reset_index(drop=True)
    return matrix_df


def select_known_and_unfamiliar_species(
    matrix_df: pd.DataFrame,
    prefs: SelectionPreferences | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Select 10 known species and 4 held-out unfamiliar species transparently.

    Balances regional Western Ghats relevance, multimodal sample sufficiency,
    sibling/confusable species pairs, and taxonomic diversity.
    """
    prefs = prefs or SelectionPreferences()
    df = matrix_df.copy()

    # Step 1: Identify verified candidates that pass minimum regional & multimodal bars
    known_eligible = df[
        (df["api_status"] == "VERIFIED")
        & (df["primary_audio_recordings"] >= prefs.known_min_audio)
        & (df["eligible_licensed_photos"] >= prefs.known_min_images)
        & (df["unique_audio_authors"] >= prefs.known_min_authors)
        & (df["wg_audio_recordings"] >= 15)
        & (df["wg_eligible_photos"] >= 20)
    ].copy()

    # Step 2: Select 10 known species ensuring sibling pairs & multi-order diversity
    # Prefer verified species with strong WG relevance while capping single-family dominance
    selected_known: list[str] = []
    family_counts: dict[str, int] = {}

    # Pass A: Allow up to 2 species per family so confusable pairs (e.g., Bulbuls, Drongos, Barbets) are kept
    for _, row in known_eligible.iterrows():
        if len(selected_known) >= prefs.target_known_count:
            break
        fam = str(row["ebird_family"])
        if family_counts.get(fam, 0) < 2:
            selected_known.append(str(row["primary_label"]))
            family_counts[fam] = family_counts.get(fam, 0) + 1

    # Pass B: Fill remaining slots if needed without family cap
    if len(selected_known) < prefs.target_known_count:
        for _, row in known_eligible.iterrows():
            if len(selected_known) >= prefs.target_known_count:
                break
            lbl = str(row["primary_label"])
            if lbl not in selected_known:
                selected_known.append(lbl)
                fam = str(row["ebird_family"])
                family_counts[fam] = family_counts.get(fam, 0) + 1

    known_set = set(selected_known)
    known_families = set(
        df.loc[df["primary_label"].isin(known_set), "ebird_family"].tolist()
    )

    # Step 3: Select 4 held-out unfamiliar species from remaining verified candidates
    # Target 2 acoustically/visually similar (same family as a known species)
    # and 2 taxonomically distinct (family NOT in known_families), with strong WG presence.
    unfamiliar_pool = df[
        (~df["primary_label"].isin(known_set))
        & (df["api_status"] == "VERIFIED")
        & (df["primary_audio_recordings"] >= prefs.unfamiliar_min_audio)
        & (df["eligible_licensed_photos"] >= prefs.unfamiliar_min_images)
        & (df["unique_audio_authors"] >= prefs.unfamiliar_min_authors)
        & (df["wg_audio_recordings"] >= 10)
        & (df["wg_eligible_photos"] >= 15)
    ].copy()

    # Rank unfamiliar pool prioritizing Western Ghats endemism/concentration
    # while still keeping solid audio/image support (45+ audio, 150+ photos).
    unfamiliar_pool["wg_share"] = (
        unfamiliar_pool["wg_audio_recordings"]
        / unfamiliar_pool["primary_audio_recordings"].clip(lower=1)
    )
    unfamiliar_pool["india_share"] = (
        unfamiliar_pool["india_audio_recordings"]
        / unfamiliar_pool["primary_audio_recordings"].clip(lower=1)
    )
    unfamiliar_pool["unfamiliar_rank_score"] = (
        unfamiliar_pool["composite_score"] * 0.4
        + 45.0 * unfamiliar_pool["wg_share"]
        + 15.0 * unfamiliar_pool["india_share"]
    )
    unfamiliar_pool = unfamiliar_pool.sort_values(
        by=["unfamiliar_rank_score", "wg_audio_recordings", "primary_audio_recordings"],
        ascending=[False, False, False],
    )

    similar_unfamiliar: list[str] = []
    distinct_unfamiliar: list[str] = []
    used_unfam_families: set[str] = set()

    for _, row in unfamiliar_pool.iterrows():
        lbl = str(row["primary_label"])
        fam = str(row["ebird_family"])
        if fam in known_families and len(similar_unfamiliar) < 2 and fam not in used_unfam_families:
            similar_unfamiliar.append(lbl)
            used_unfam_families.add(fam)
        elif fam not in known_families and len(distinct_unfamiliar) < 2 and fam not in used_unfam_families:
            distinct_unfamiliar.append(lbl)
            used_unfam_families.add(fam)

    selected_unfamiliar = similar_unfamiliar + distinct_unfamiliar
    if len(selected_unfamiliar) < prefs.target_unfamiliar_count:
        for _, row in unfamiliar_pool.iterrows():
            if len(selected_unfamiliar) >= prefs.target_unfamiliar_count:
                break
            lbl = str(row["primary_label"])
            if lbl not in selected_unfamiliar:
                selected_unfamiliar.append(lbl)

    unfamiliar_set = set(selected_unfamiliar)

    # Step 4: Assign transparent status and rationale for every row
    statuses: list[str] = []
    roles: list[str] = []
    reasons: list[str] = []

    for _, row in df.iterrows():
        lbl = str(row["primary_label"])
        api_status = str(row["api_status"])
        aud = int(row["primary_audio_recordings"])
        img = int(row["eligible_licensed_photos"])
        auth = int(row["unique_audio_authors"])
        wg_aud = int(row["wg_audio_recordings"])
        wg_img = int(row["wg_eligible_photos"])
        fam = str(row["ebird_family"])

        if api_status not in {"VERIFIED"}:
            statuses.append("UNVERIFIED")
            roles.append("PROVISIONAL")
            reasons.append(
                f"Provisional/unverified ({api_status}); primary_audio={aud}, eligible_photos={img}."
            )
        elif lbl in known_set:
            statuses.append("SELECTED_KNOWN")
            roles.append("KNOWN")
            reasons.append(
                f"Selected KNOWN: {aud} primary audio ({auth} authors, {wg_aud} WG), "
                f"{img:,} eligible photos ({wg_img:,} WG), score={row['composite_score']}."
            )
        elif lbl in unfamiliar_set:
            statuses.append("SELECTED_UNFAMILIAR")
            sim_tag = "similar_to_known_family" if fam in known_families else "taxonomically_distinct"
            roles.append(f"UNFAMILIAR ({sim_tag})")
            reasons.append(
                f"Selected UNFAMILIAR ({sim_tag}): {aud} primary audio ({auth} authors, {wg_aud} WG), "
                f"{img:,} eligible photos ({wg_img:,} WG)."
            )
        elif aud == 0:
            statuses.append("REJECTED_NO_PRIMARY_AUDIO")
            roles.append("REJECTED")
            reasons.append(
                f"0 primary BirdCLEF recordings (secondary_only={int(row['secondary_only_audio'])}); unsuitable for supervised training."
            )
        elif aud < prefs.unfamiliar_min_audio or auth < prefs.unfamiliar_min_authors:
            statuses.append("REJECTED_LOW_AUDIO_SUPPORT")
            roles.append("REJECTED")
            reasons.append(
                f"Insufficient independent audio for reliable splits (primary={aud}, authors={auth})."
            )
        elif wg_aud < 10 or wg_img < 15:
            statuses.append("REJECTED_LOW_WG_REPRESENTATION")
            roles.append("REJECTED")
            reasons.append(
                f"Lower Western Ghats regional concentration (wg_audio={wg_aud}, wg_photos={wg_img}) than selected species."
            )
        else:
            statuses.append("CANDIDATE_RESERVE")
            roles.append("RESERVE")
            reasons.append(
                f"Strong verified backup candidate (audio={aud}, photos={img:,}, wg_audio={wg_aud}, score={row['composite_score']})."
            )

    df["selection_status"] = statuses
    df["selection_role"] = roles
    df["selection_reason"] = reasons

    summary = {
        "selected_known": selected_known,
        "selected_unfamiliar": selected_unfamiliar,
        "similar_unfamiliar": similar_unfamiliar,
        "distinct_unfamiliar": distinct_unfamiliar,
        "known_count": len(selected_known),
        "unfamiliar_count": len(selected_unfamiliar),
        "reserve_count": int((df["selection_status"] == "CANDIDATE_RESERVE").sum()),
        "unverified_count": int((df["selection_status"] == "UNVERIFIED").sum()),
    }
    return df, summary
