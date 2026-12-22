"""Generate Phase 3C ecological and soundscape visualizations using aggregated distributions."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))


def generate_all_phase3c_figures(project_root: Path = PROJECT_ROOT) -> dict[str, Any]:
    """Generate the 8 Phase 3C charts inside reports/figures/phase3c/."""
    fig_dir = project_root / "reports" / "figures" / "phase3c"
    fig_dir.mkdir(parents=True, exist_ok=True)

    profiles_csv = project_root / "datasets" / "metadata" / "species_ecological_profiles.csv"
    known_json = project_root / "datasets" / "metadata" / "known_ecological_profiles.json"
    unfam_json = project_root / "datasets" / "metadata" / "unfamiliar_ecological_profiles.json"
    cleaned_csv = project_root / "datasets" / "processed" / "ecological" / "gbif_cleaned.csv"
    soundscape_manifest_csv = project_root / "datasets" / "metadata" / "soundscape_manifest.csv"

    profiles_df = pd.read_csv(profiles_csv)
    cleaned_df = pd.read_csv(cleaned_csv, low_memory=False)
    with known_json.open("r", encoding="utf-8") as fh:
        known_profiles = json.load(fh).get("species_profiles", {})
    with unfam_json.open("r", encoding="utf-8") as fh:
        unfam_profiles = json.load(fh).get("species_profiles", {})
    all_profiles = {**known_profiles, **unfam_profiles}

    sns.set_theme(style="whitegrid", context="notebook")
    generated: list[str] = []
    skipped: dict[str, str] = {}

    # 1. Species observation distribution (raw vs valid cleaned GBIF)
    fig, ax = plt.subplots(figsize=(11, 5.5))
    plot_df = profiles_df.sort_values("valid_observation_count", ascending=True)
    y_pos = np.arange(len(plot_df))
    ax.barh(y_pos - 0.18, plot_df["total_raw_observations"], height=0.35, label="Raw Collected", color="#94a3b8")
    ax.barh(y_pos + 0.18, plot_df["valid_observation_count"], height=0.35, label="Valid Cleaned", color="#0f766e")
    ax.set_yticks(y_pos)
    ax.set_yticklabels([f"{r.species_code} ({r.role})" for r in plot_df.itertuples()], fontsize=9)
    ax.set_xlabel("GBIF Occurrence Records (Stratified Sample, cap=2,000)")
    ax.set_title("1. GBIF Ecological Observation Counts per Species (Raw vs. Validated)")
    ax.legend()
    plt.tight_layout()
    p1 = fig_dir / "01_species_observation_distribution.png"
    fig.savefig(p1, dpi=160)
    plt.close(fig)
    generated.append(p1.name)

    # 2. State-wise species distribution (top Indian states across species)
    state_rows: list[dict[str, Any]] = []
    for sp_code, prof in all_profiles.items():
        for state_name, cnt in (prof.get("geographical_coverage", {}).get("state_wise_counts") or {}).items():
            state_rows.append({"species_code": sp_code, "state": state_name, "count": int(cnt)})
    state_df = pd.DataFrame(state_rows)
    if not state_df.empty:
        top_states = (
            state_df.groupby("state")["count"].sum().sort_values(ascending=False).head(8).index.tolist()
        )
        state_pivot = (
            state_df[state_df["state"].isin(top_states)]
            .pivot(index="species_code", columns="state", values="count")
            .fillna(0)
        )
        state_pivot = state_pivot.reindex(columns=top_states)
        fig, ax = plt.subplots(figsize=(12, 6.2))
        sns.heatmap(state_pivot, annot=True, fmt=".0f", cmap="YlGnBu", ax=ax, cbar_kws={"label": "Records"})
        ax.set_title("2. State-wise GBIF Ecological Distribution (Top 8 States/Regions)")
        ax.set_xlabel("State / Region")
        ax.set_ylabel("Species Code")
        plt.tight_layout()
        p2 = fig_dir / "02_state_wise_species_distribution.png"
        fig.savefig(p2, dpi=160)
        plt.close(fig)
        generated.append(p2.name)
    else:
        skipped["02_state_wise_species_distribution.png"] = "No state metadata available."

    # 3. Monthly observation heatmap (percentage share per species so seasonal profile is clear)
    month_matrix = pd.DataFrame(
        {
            sp_code: {
                int(m): int(cnt)
                for m, cnt in (prof.get("monthly_distribution") or {}).items()
            }
            for sp_code, prof in all_profiles.items()
        }
    ).T.reindex(columns=list(range(1, 13)), fill_value=0)
    month_share = month_matrix.div(month_matrix.sum(axis=1).replace(0, np.nan), axis=0).fillna(0) * 100.0
    fig, ax = plt.subplots(figsize=(12, 6))
    sns.heatmap(
        month_share,
        annot=True,
        fmt=".1f",
        cmap="OrRd",
        ax=ax,
        xticklabels=["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"],
        cbar_kws={"label": "% of Species Dated Records"},
    )
    ax.set_title("3. Monthly Observation Distribution (% Share per Species)")
    ax.set_xlabel("Month")
    ax.set_ylabel("Species Code")
    plt.tight_layout()
    p3 = fig_dir / "03_monthly_observation_heatmap.png"
    fig.savefig(p3, dpi=160)
    plt.close(fig)
    generated.append(p3.name)

    # 4. Western Ghats & Nilgiris species coverage (bbox approximation)
    fig, ax = plt.subplots(figsize=(11, 5.5))
    cov_df = profiles_df.sort_values("western_ghats_observation_count", ascending=True)
    y_pos = np.arange(len(cov_df))
    ax.barh(y_pos + 0.18, cov_df["western_ghats_observation_count"], height=0.35, label="Western Ghats BBox", color="#1d4ed8")
    ax.barh(y_pos - 0.18, cov_df["nilgiris_observation_count"], height=0.35, label="Nilgiris BBox", color="#f59e0b")
    ax.set_yticks(y_pos)
    ax.set_yticklabels([f"{r.species_code} ({r.role})" for r in cov_df.itertuples()], fontsize=9)
    ax.set_xlabel("Cleaned Occurrence Count (Bounding-Box Approximation)")
    ax.set_title("4. Western Ghats & Nilgiris Reference Coverage per Species")
    ax.legend()
    plt.tight_layout()
    p4 = fig_dir / "04_western_ghats_nilgiris_coverage.png"
    fig.savefig(p4, dpi=160)
    plt.close(fig)
    generated.append(p4.name)

    # 5. Known vs Unfamiliar reference availability (isolated vs operational pool)
    role_summary = (
        profiles_df.groupby("role")[
            ["valid_observation_count", "western_ghats_observation_count", "nilgiris_observation_count"]
        ]
        .sum()
    )
    fig, ax = plt.subplots(figsize=(8.5, 5))
    role_summary.plot(kind="bar", ax=ax, color=["#0f766e", "#2563eb", "#d97706"])
    ax.set_title("5. Known (Operational) vs. Held-Out Unfamiliar (Isolated) Reference Availability")
    ax.set_ylabel("Aggregated Cleaned Observations")
    ax.set_xlabel("Species Role")
    ax.tick_params(axis="x", rotation=0)
    plt.tight_layout()
    p5 = fig_dir / "05_known_vs_unfamiliar_reference_availability.png"
    fig.savefig(p5, dpi=160)
    plt.close(fig)
    generated.append(p5.name)

    # 6. Elevation distribution where sufficient data exists
    elev_df = cleaned_df.dropna(subset=["elevation"]).copy()
    elev_df["elevation"] = pd.to_numeric(elev_df["elevation"], errors="coerce")
    elev_df = elev_df.dropna(subset=["elevation"])
    valid_elev_species = [sp for sp, cnt in elev_df["species_code"].value_counts().items() if cnt >= 10]
    if len(valid_elev_species) >= 2 and len(elev_df) >= 30:
        sub_elev = elev_df[elev_df["species_code"].isin(valid_elev_species)]
        fig, ax = plt.subplots(figsize=(11, 5.5))
        sns.boxplot(data=sub_elev, x="species_code", y="elevation", ax=ax, color="#38bdf8")
        ax.set_title("6. Observed Elevation Distribution (Only Species with >=10 Elevation Records)")
        ax.set_ylabel("Elevation (m)")
        ax.set_xlabel("Species Code")
        ax.tick_params(axis="x", rotation=35)
        plt.tight_layout()
        p6 = fig_dir / "06_elevation_distribution.png"
        fig.savefig(p6, dpi=160)
        plt.close(fig)
        generated.append(p6.name)
    else:
        # Produce an honest completeness chart or skip with explicit documentation
        skipped["06_elevation_distribution.png"] = (
            f"Insufficient GBIF elevation metadata ({len(elev_df)} records across {len(valid_elev_species)} species with >=10 samples); "
            "omitted rather than interpolating missing elevation."
        )

    # 7. Soundscape species coverage before vs after Phase 3C corrective acquisition
    if soundscape_manifest_csv.exists():
        ss_df = pd.read_csv(soundscape_manifest_csv)
        valid_ss = ss_df[ss_df["validation_status"] == "VALID"]
        # Count occurrences of known species tokens in downloaded valid soundscapes
        known_codes = [str(r["species_code"]) for _, r in profiles_df[profiles_df["role"] == "KNOWN"].iterrows()]
        after_counts = {}
        for code in known_codes:
            after_counts[code] = int(
                valid_ss["known_species_present"].fillna("").apply(lambda x: code in [t.strip() for t in str(x).split(";") if t.strip()]).sum()
            )
        cov_ss_df = pd.DataFrame(
            {
                "species_code": known_codes,
                "Before Phase 3C": [0] * len(known_codes),
                "After Phase 3C": [after_counts[c] for c in known_codes],
            }
        ).set_index("species_code")
        fig, ax = plt.subplots(figsize=(10, 5))
        cov_ss_df.plot(kind="bar", ax=ax, color=["#cbd5e1", "#16a34a"])
        ax.set_title("7. Downloaded Western Ghats Soundscapes Containing Known Species (Before vs. After Phase 3C)")
        ax.set_ylabel("Validated Soundscape Files")
        ax.set_xlabel("Known Species Code")
        ax.tick_params(axis="x", rotation=35)
        plt.tight_layout()
        p7 = fig_dir / "07_soundscape_coverage_before_after.png"
        fig.savefig(p7, dpi=160)
        plt.close(fig)
        generated.append(p7.name)
    else:
        skipped["07_soundscape_coverage_before_after.png"] = "Missing soundscape_manifest.csv."

    # 8. Aggregated geographical observation density map (0.5-deg grid cells, never sensitive raw GPS!)
    if not cleaned_df.empty:
        grid_df = cleaned_df.dropna(subset=["latitude", "longitude"]).copy()
        grid_df["lat_bin"] = (pd.to_numeric(grid_df["latitude"], errors="coerce") / 0.5).round() * 0.5
        grid_df["lon_bin"] = (pd.to_numeric(grid_df["longitude"], errors="coerce") / 0.5).round() * 0.5
        grid_counts = grid_df.groupby(["lon_bin", "lat_bin"]).size().reset_index(name="obs_count")
        fig, ax = plt.subplots(figsize=(8.5, 8))
        sc = ax.scatter(
            grid_counts["lon_bin"],
            grid_counts["lat_bin"],
            c=np.log1p(grid_counts["obs_count"]),
            s=np.clip(grid_counts["obs_count"] * 1.4, 18, 220),
            cmap="viridis",
            alpha=0.82,
            edgecolors="none",
        )
        # Overlay Western Ghats and Nilgiris bounding boxes
        wg_rect = plt.Rectangle((72.5, 8.0), 6.0, 13.5, fill=False, edgecolor="#2563eb", linewidth=1.6, linestyle="--", label="Western Ghats BBox")
        nil_rect = plt.Rectangle((76.2, 11.0), 1.0, 0.8, fill=False, edgecolor="#dc2626", linewidth=1.8, label="Nilgiris BBox")
        ax.add_patch(wg_rect)
        ax.add_patch(nil_rect)
        cbar = fig.colorbar(sc, ax=ax)
        cbar.set_label("log(1 + Aggregated Records per 0.5° Cell)")
        ax.set_xlim(67.5, 98.0)
        ax.set_ylim(6.0, 36.5)
        ax.set_xlabel("Longitude (°E, 0.5° Aggregated Grid)")
        ax.set_ylabel("Latitude (°N, 0.5° Aggregated Grid)")
        ax.set_title("8. Aggregated Geographical Observation Density Across India (0.5° Grid Bins)")
        ax.legend(loc="upper right")
        plt.tight_layout()
        p8 = fig_dir / "08_aggregated_observation_density_map.png"
        fig.savefig(p8, dpi=160)
        plt.close(fig)
        generated.append(p8.name)
    else:
        skipped["08_aggregated_observation_density_map.png"] = "Cleaned ecological dataframe is empty."

    summary_manifest = {"generated_figures": generated, "skipped_figures": skipped, "output_dir": str(fig_dir)}
    with (fig_dir / "figures_manifest.json").open("w", encoding="utf-8") as fh:
        json.dump(summary_manifest, fh, indent=2)
    print(f"Generated {len(generated)} Phase 3C figures in {fig_dir}; skipped={len(skipped)}")
    return summary_manifest


if __name__ == "__main__":
    generate_all_phase3c_figures()
