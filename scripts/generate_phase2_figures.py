"""Generate Phase 2 exploratory visual analysis charts from verified data only."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def generate_figures(reports_dir: Path | None = None) -> list[Path]:
    reports_dir = reports_dir or (PROJECT_ROOT / "reports")
    figures_dir = reports_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    birdclef_csv = reports_dir / "birdclef_analysis.csv"
    summary_json = reports_dir / "birdclef_summary.json"
    matrix_csv = reports_dir / "species_availability_matrix.csv"

    if not birdclef_csv.is_file() or not summary_json.is_file() or not matrix_csv.is_file():
        raise FileNotFoundError("Required Phase 2 CSV/JSON reports not found.")

    bc_df = pd.read_csv(birdclef_csv)
    summary = json.loads(summary_json.read_text(encoding="utf-8"))
    matrix_df = pd.read_csv(matrix_csv)

    sns.set_theme(style="whitegrid", context="notebook")
    created: list[Path] = []

    # 1. Audio recordings per species (Top 25 + WG-relevant audited)
    fig, ax = plt.subplots(figsize=(11, 7))
    top_bc = bc_df.head(25).sort_values("primary_recordings", ascending=True)
    ax.barh(top_bc["common_name"], top_bc["primary_recordings"], color="#2a6f97", label="Primary")
    ax.barh(
        top_bc["common_name"],
        top_bc["secondary_only_recordings"],
        left=top_bc["primary_recordings"],
        color="#89c2d9",
        label="Secondary-only",
    )
    ax.set_title("BirdCLEF 2024: Top 25 Species by Recording Count")
    ax.set_xlabel("Number of Recordings")
    ax.legend()
    fig.tight_layout()
    p1 = figures_dir / "01_audio_recordings_per_species.png"
    fig.savefig(p1, dpi=160)
    plt.close(fig)
    created.append(p1)

    # 2. Species class imbalance across all 182 BirdCLEF species
    fig, ax = plt.subplots(figsize=(10, 5))
    sorted_counts = bc_df["primary_recordings"].sort_values(ascending=False).reset_index(drop=True)
    ax.plot(range(1, len(sorted_counts) + 1), sorted_counts, color="#1d3557", linewidth=2)
    ax.fill_between(range(1, len(sorted_counts) + 1), sorted_counts, color="#a8dadc", alpha=0.5)
    ax.axhline(100, color="#e63946", linestyle="--", linewidth=1.2, label="100-recording threshold")
    ax.axhline(50, color="#f4a261", linestyle=":", linewidth=1.4, label="50-recording threshold")
    ax.set_title(
        f"BirdCLEF 2024 Species Class Imbalance (182 species, Gini={summary['class_imbalance']['gini_coefficient']})"
    )
    ax.set_xlabel("Species Rank (1 = most frequent)")
    ax.set_ylabel("Primary Recordings")
    ax.legend()
    fig.tight_layout()
    p2 = figures_dir / "02_species_class_imbalance.png"
    fig.savefig(p2, dpi=160)
    plt.close(fig)
    created.append(p2)

    # 3. Audio quality (rating) distribution
    fig, ax = plt.subplots(figsize=(9, 5))
    ratings = summary["rating_distribution"]
    r_keys = sorted(ratings.keys(), key=lambda x: float(x) if x != "missing" else -1.0)
    r_vals = [ratings[k] for k in r_keys]
    ax.bar(r_keys, r_vals, color="#457b9d")
    ax.set_title("BirdCLEF 2024 Audio Quality Rating Distribution (n=24,459)")
    ax.set_xlabel("Xeno-canto Quality Rating (0.0 = unrated)")
    ax.set_ylabel("Recording Count")
    fig.tight_layout()
    p3 = figures_dir / "03_audio_quality_distribution.png"
    fig.savefig(p3, dpi=160)
    plt.close(fig)
    created.append(p3)

    # 4. Audio vs eligible image availability (verified audited species)
    verified = matrix_df[matrix_df["api_status"] == "VERIFIED"].copy()
    if not verified.empty:
        fig, ax = plt.subplots(figsize=(10, 6))
        palette = {
            "SELECTED_KNOWN": "#2a9d8f",
            "SELECTED_UNFAMILIAR": "#e76f51",
            "CANDIDATE_RESERVE": "#264653",
            "REJECTED_NO_PRIMARY_AUDIO": "#999999",
            "REJECTED_LOW_AUDIO_SUPPORT": "#bdbdbd",
            "REJECTED_LOW_WG_REPRESENTATION": "#8d99ae",
        }
        for status, grp in verified.groupby("selection_status"):
            ax.scatter(
                grp["primary_audio_recordings"],
                grp["eligible_licensed_photos"],
                label=status,
                color=palette.get(status, "#6c757d"),
                s=70,
                alpha=0.88,
            )
            if status in {"SELECTED_KNOWN", "SELECTED_UNFAMILIAR"}:
                for _, row in grp.iterrows():
                    ax.annotate(
                        row["primary_label"],
                        (row["primary_audio_recordings"], row["eligible_licensed_photos"]),
                        fontsize=8,
                        xytext=(4, 3),
                        textcoords="offset points",
                    )
        ax.set_yscale("log")
        ax.axvline(100, color="#2a9d8f", linestyle="--", alpha=0.5, label="Audio pref (100)")
        ax.axhline(150, color="#e9c46a", linestyle="--", alpha=0.8, label="Image pref (150)")
        ax.set_title("Primary BirdCLEF Audio vs. Eligible Licensed iNaturalist Photos")
        ax.set_xlabel("Primary BirdCLEF Recordings")
        ax.set_ylabel("Eligible Licensed iNaturalist Photo Observations (log scale)")
        ax.legend(fontsize=8, loc="lower right")
        fig.tight_layout()
        p4 = figures_dir / "04_audio_vs_image_availability.png"
        fig.savefig(p4, dpi=160)
        plt.close(fig)
        created.append(p4)

    # 5. Known vs Unfamiliar selected species comparison
    selected = matrix_df[
        matrix_df["selection_status"].isin({"SELECTED_KNOWN", "SELECTED_UNFAMILIAR"})
    ].sort_values(["selection_status", "primary_audio_recordings"], ascending=[True, True])
    if not selected.empty:
        fig, ax = plt.subplots(figsize=(11, 6))
        colors = [
            "#2a9d8f" if s == "SELECTED_KNOWN" else "#e76f51"
            for s in selected["selection_status"]
        ]
        ax.barh(selected["common_name"], selected["primary_audio_recordings"], color=colors)
        ax.axvline(100, color="#2a9d8f", linestyle="--", alpha=0.7, label="Known pref (100)")
        ax.axvline(50, color="#e76f51", linestyle=":", alpha=0.8, label="Unfamiliar pref (50)")
        ax.set_title("Selected Known (10) vs. Held-Out Unfamiliar (4) Species — Audio Counts")
        ax.set_xlabel("Primary BirdCLEF Audio Recordings")
        ax.legend()
        fig.tight_layout()
        p5 = figures_dir / "05_known_vs_unfamiliar_candidates.png"
        fig.savefig(p5, dpi=160)
        plt.close(fig)
        created.append(p5)

    # 6. Missing metadata analysis
    missing_vals = summary["missing_values"]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    cols = list(missing_vals.keys())
    counts = [missing_vals[c] for c in cols]
    ax.barh(cols, counts, color="#e63946")
    ax.set_title("BirdCLEF 2024 Missing Metadata Counts by Column (n=24,459)")
    ax.set_xlabel("Missing Row Count")
    fig.tight_layout()
    p6 = figures_dir / "06_missing_metadata_analysis.png"
    fig.savefig(p6, dpi=160)
    plt.close(fig)
    created.append(p6)

    return created


def main() -> int:
    paths = generate_figures()
    for p in paths:
        print(f"Generated figure: {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
