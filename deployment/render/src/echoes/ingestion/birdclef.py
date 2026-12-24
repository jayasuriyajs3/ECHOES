"""BirdCLEF 2024 metadata parsing, quality audit, and summary analytics."""

from __future__ import annotations

import ast
from collections import Counter, defaultdict
import math
from pathlib import Path
from typing import Any

from echoes.ingestion.taxonomy import build_taxonomy_lookup, load_ebird_taxonomy

# Approximate bounding boxes for geographic context (not strict political boundaries)
INDIA_BOUNDS = {"lat_min": 6.5, "lat_max": 37.5, "lon_min": 68.0, "lon_max": 97.5}
WESTERN_GHATS_BOUNDS = {"lat_min": 8.0, "lat_max": 21.5, "lon_min": 72.5, "lon_max": 78.5}
NILGIRIS_BOUNDS = {"lat_min": 11.0, "lat_max": 11.8, "lon_min": 76.2, "lon_max": 77.2}


def parse_secondary_labels(raw_value: Any) -> list[str]:
    """Parse BirdCLEF secondary_labels string (e.g. \"['sp1', 'sp2']\" or \"[]\")."""
    if raw_value is None or (isinstance(raw_value, float) and math.isnan(raw_value)):
        return []
    text = str(raw_value).strip()
    if not text or text == "[]":
        return []
    try:
        parsed = ast.literal_eval(text)
        if isinstance(parsed, (list, tuple, set)):
            return [str(item).strip() for item in parsed if str(item).strip()]
    except (ValueError, SyntaxError):
        pass
    cleaned = text.strip("[]")
    return [part.strip().strip("'\"") for part in cleaned.split(",") if part.strip().strip("'\"")]


def _in_bounds(lat_series: pd.Series, lon_series: pd.Series, bounds: dict[str, float]) -> pd.Series:
    valid = lat_series.notna() & lon_series.notna()
    return (
        valid
        & (lat_series >= bounds["lat_min"])
        & (lat_series <= bounds["lat_max"])
        & (lon_series >= bounds["lon_min"])
        & (lon_series <= bounds["lon_max"])
    )


def compute_gini(counts: list[int]) -> float:
    """Compute Gini coefficient of species class imbalance (0 = balanced, ->1 = imbalanced)."""
    if not counts:
        return 0.0
    sorted_counts = sorted(max(0, int(c)) for c in counts)
    total = sum(sorted_counts)
    n = len(sorted_counts)
    if total == 0 or n == 0:
        return 0.0
    weighted_sum = sum((i + 1) * val for i, val in enumerate(sorted_counts))
    return (2.0 * weighted_sum) / (n * total) - (n + 1.0) / n


def analyse_birdclef_metadata(
    train_metadata_csv: Path,
    taxonomy_csv: Path | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Analyse BirdCLEF metadata CSV and optional eBird taxonomy CSV.

    Returns:
        species_df: Per-species statistics distinguishing primary vs. secondary-only labels.
        summary: Comprehensive dataset-level quality, imbalance, geography, and license summary.
    """
    import pandas as pd

    df = pd.read_csv(train_metadata_csv, low_memory=False)
    total_recordings = int(len(df))

    # Missing values
    missing_counts = {col: int(df[col].isna().sum()) for col in df.columns}
    missing_pct = {
        col: round((count / total_recordings) * 100.0, 4) if total_recordings else 0.0
        for col, count in missing_counts.items()
    }

    # Duplicate detection
    exact_duplicate_rows = int(df.duplicated().sum())
    duplicate_filenames = (
        int(df["filename"].dropna().duplicated().sum()) if "filename" in df.columns else 0
    )
    duplicate_urls = int(df["url"].dropna().duplicated().sum()) if "url" in df.columns else 0
    duplicate_filename_values = (
        df.loc[df["filename"].duplicated(keep=False), "filename"].dropna().unique().tolist()
        if "filename" in df.columns and duplicate_filenames > 0
        else []
    )

    # Parse secondary labels cleanly
    df = df.copy()
    df["primary_label_clean"] = df["primary_label"].fillna("").astype(str).str.strip()
    df["parsed_secondary_labels"] = df["secondary_labels"].map(parse_secondary_labels)
    df["has_secondary_labels"] = df["parsed_secondary_labels"].map(lambda x: len(x) > 0)

    # Geographic masks
    lat = pd.to_numeric(df.get("latitude"), errors="coerce")
    lon = pd.to_numeric(df.get("longitude"), errors="coerce")
    df["has_coords"] = lat.notna() & lon.notna()
    df["in_india_bbox"] = _in_bounds(lat, lon, INDIA_BOUNDS)
    df["in_western_ghats_bbox"] = _in_bounds(lat, lon, WESTERN_GHATS_BOUNDS)
    df["in_nilgiris_bbox"] = _in_bounds(lat, lon, NILGIRIS_BOUNDS)

    # Secondary-only counts per species (distinct from primary_label)
    secondary_only_counts: Counter[str] = Counter()
    secondary_total_counts: Counter[str] = Counter()
    for primary, sec_list in zip(df["primary_label_clean"], df["parsed_secondary_labels"]):
        unique_sec = set(sec_list)
        for sp in unique_sec:
            secondary_total_counts[sp] += 1
            if sp != primary:
                secondary_only_counts[sp] += 1

    # Taxonomy integration
    taxonomy_lookup: dict[str, dict[str, Any]] = {}
    taxonomy_summary: dict[str, Any] = {"loaded": False}
    if taxonomy_csv is not None and taxonomy_csv.exists():
        tax_df = load_ebird_taxonomy(taxonomy_csv)
        taxonomy_lookup = build_taxonomy_lookup(tax_df)
        taxonomy_summary = {
            "loaded": True,
            "total_rows": int(len(tax_df)),
            "missing_values": {col: int(tax_df[col].isna().sum()) for col in tax_df.columns if not col.startswith("norm_")},
            "duplicate_species_codes": int(tax_df["SPECIES_CODE"].dropna().duplicated().sum()),
        }

    # Per-species aggregation on primary_label
    species_rows: list[dict[str, Any]] = []
    primary_groups = df.groupby("primary_label_clean", dropna=False)
    for label, grp in primary_groups:
        if not label:
            continue
        ratings = pd.to_numeric(grp["rating"], errors="coerce")
        valid_ratings = ratings.dropna()
        rated_nonzero = valid_ratings[valid_ratings > 0]
        high_quality = valid_ratings[valid_ratings >= 3.5]

        sci_names = grp["scientific_name"].dropna().astype(str).unique().tolist()
        com_names = grp["common_name"].dropna().astype(str).unique().tolist()
        authors = grp["author"].dropna().astype(str).str.strip()
        unique_authors = int(authors[authors != ""].nunique())
        licenses = grp["license"].dropna().astype(str).value_counts().to_dict()

        tax_rec = taxonomy_lookup.get(label, {})
        primary_count = int(len(grp))
        sec_only_count = int(secondary_only_counts.get(label, 0))
        sec_total_count = int(secondary_total_counts.get(label, 0))

        species_rows.append(
            {
                "primary_label": label,
                "common_name": com_names[0] if com_names else tax_rec.get("PRIMARY_COM_NAME", ""),
                "scientific_name": sci_names[0] if sci_names else tax_rec.get("SCI_NAME", ""),
                "ebird_order": tax_rec.get("ORDER1", ""),
                "ebird_family": tax_rec.get("FAMILY", ""),
                "ebird_species_group": tax_rec.get("SPECIES_GROUP", ""),
                "primary_recordings": primary_count,
                "secondary_only_recordings": sec_only_count,
                "secondary_total_appearances": sec_total_count,
                "total_labelled_appearances": primary_count + sec_only_count,
                "unique_authors": unique_authors,
                "mean_rating": round(float(valid_ratings.mean()), 3) if len(valid_ratings) else None,
                "median_rating": round(float(valid_ratings.median()), 3) if len(valid_ratings) else None,
                "high_quality_recordings_ge_3_5": int(len(high_quality)),
                "zero_rating_recordings": int((valid_ratings == 0).sum()),
                "nonzero_rating_recordings": int(len(rated_nonzero)),
                "missing_rating_recordings": int(ratings.isna().sum()),
                "recordings_with_coords": int(grp["has_coords"].sum()),
                "india_bbox_recordings": int(grp["in_india_bbox"].sum()),
                "western_ghats_bbox_recordings": int(grp["in_western_ghats_bbox"].sum()),
                "nilgiris_bbox_recordings": int(grp["in_nilgiris_bbox"].sum()),
                "recordings_with_secondary_labels": int(grp["has_secondary_labels"].sum()),
                "unique_licenses": len(licenses),
                "top_license": next(iter(licenses.keys()), ""),
                "all_licenses_json": str(licenses),
                "sufficient_ge_100_primary": primary_count >= 100 and unique_authors >= 5,
                "sufficient_ge_50_primary": primary_count >= 50 and unique_authors >= 3,
                "in_ebird_taxonomy": bool(tax_rec),
            }
        )

    species_df = pd.DataFrame(species_rows).sort_values(
        by=["primary_recordings", "unique_authors", "primary_label"],
        ascending=[False, False, True],
    ).reset_index(drop=True)

    # Secondary labels that do not appear as any primary_label
    primary_label_set = set(species_df["primary_label"].tolist())
    secondary_only_unseen_as_primary = sorted(
        sp for sp in secondary_only_counts if sp not in primary_label_set
    )

    # Append secondary-only species rows (with primary_recordings=0) so downstream audits
    # accurately reflect secondary-only appearances (e.g. magrob=15).
    sec_only_extra_rows: list[dict[str, Any]] = []
    for sp in secondary_only_unseen_as_primary:
        tax_rec = taxonomy_lookup.get(sp, {})
        sec_cnt = int(secondary_only_counts[sp])
        sec_only_extra_rows.append(
            {
                "primary_label": sp,
                "common_name": tax_rec.get("PRIMARY_COM_NAME", ""),
                "scientific_name": tax_rec.get("SCI_NAME", ""),
                "ebird_order": tax_rec.get("ORDER1", ""),
                "ebird_family": tax_rec.get("FAMILY", ""),
                "ebird_species_group": tax_rec.get("SPECIES_GROUP", ""),
                "primary_recordings": 0,
                "secondary_only_recordings": sec_cnt,
                "secondary_total_appearances": int(secondary_total_counts[sp]),
                "total_labelled_appearances": sec_cnt,
                "unique_authors": 0,
                "mean_rating": None,
                "median_rating": None,
                "high_quality_recordings_ge_3_5": 0,
                "zero_rating_recordings": 0,
                "nonzero_rating_recordings": 0,
                "missing_rating_recordings": 0,
                "recordings_with_coords": 0,
                "india_bbox_recordings": 0,
                "western_ghats_bbox_recordings": 0,
                "nilgiris_bbox_recordings": 0,
                "recordings_with_secondary_labels": 0,
                "unique_licenses": 0,
                "top_license": "",
                "all_licenses_json": "{}",
                "sufficient_ge_100_primary": False,
                "sufficient_ge_50_primary": False,
                "in_ebird_taxonomy": bool(tax_rec),
            }
        )
    if sec_only_extra_rows:
        species_df = pd.concat([species_df, pd.DataFrame(sec_only_extra_rows)], ignore_index=True)

    # Quality / rating distribution overall
    all_ratings = pd.to_numeric(df["rating"], errors="coerce")
    rating_dist = {
        str(k): int(v)
        for k, v in all_ratings.fillna(-1).value_counts().sort_index().items()
    }
    # Replace -1 key label cleanly
    if "-1.0" in rating_dist:
        rating_dist["missing"] = rating_dist.pop("-1.0")
    elif "-1" in rating_dist:
        rating_dist["missing"] = rating_dist.pop("-1")

    primary_only_df = species_df[species_df["primary_recordings"] > 0]
    primary_counts = primary_only_df["primary_recordings"].tolist()
    min_count = min(primary_counts) if primary_counts else 0
    max_count = max(primary_counts) if primary_counts else 0

    # Top authors & licenses overall
    author_series = df["author"].dropna().astype(str).str.strip()
    unique_authors_total = int(author_series[author_series != ""].nunique())
    license_dist = {
        str(k): int(v) for k, v in df["license"].fillna("MISSING").astype(str).value_counts().items()
    }

    summary: dict[str, Any] = {
        "dataset": "BirdCLEF 2024 train_metadata",
        "source_file": str(train_metadata_csv),
        "total_recordings": total_recordings,
        "unique_primary_species": int(len(primary_only_df)),
        "secondary_labels_not_in_primary": secondary_only_unseen_as_primary,
        "unique_authors_total": unique_authors_total,
        "recordings_with_secondary_labels": int(df["has_secondary_labels"].sum()),
        "geographical_distribution": {
            "recordings_with_coords": int(df["has_coords"].sum()),
            "recordings_missing_coords": int((~df["has_coords"]).sum()),
            "india_bbox_recordings": int(df["in_india_bbox"].sum()),
            "western_ghats_bbox_recordings": int(df["in_western_ghats_bbox"].sum()),
            "nilgiris_bbox_recordings": int(df["in_nilgiris_bbox"].sum()),
            "bounds_used": {
                "india": INDIA_BOUNDS,
                "western_ghats": WESTERN_GHATS_BOUNDS,
                "nilgiris": NILGIRIS_BOUNDS,
            },
        },
        "rating_distribution": rating_dist,
        "license_distribution": license_dist,
        "missing_values": missing_counts,
        "missing_percentages": missing_pct,
        "duplicates": {
            "exact_duplicate_rows": exact_duplicate_rows,
            "duplicate_filenames": duplicate_filenames,
            "duplicate_filename_examples": duplicate_filename_values[:20],
            "duplicate_urls": duplicate_urls,
        },
        "class_imbalance": {
            "min_primary_recordings": min_count,
            "max_primary_recordings": max_count,
            "mean_primary_recordings": round(float(primary_only_df["primary_recordings"].mean()), 2) if len(primary_only_df) else 0.0,
            "median_primary_recordings": round(float(primary_only_df["primary_recordings"].median()), 2) if len(primary_only_df) else 0.0,
            "imbalance_ratio_max_to_min": round(max_count / min_count, 2) if min_count > 0 else None,
            "gini_coefficient": round(compute_gini(primary_counts), 4),
            "species_ge_100_primary": int((primary_only_df["primary_recordings"] >= 100).sum()),
            "species_ge_50_primary": int((primary_only_df["primary_recordings"] >= 50).sum()),
            "species_lt_20_primary": int((primary_only_df["primary_recordings"] < 20).sum()),
        },
        "taxonomy": taxonomy_summary,
        "species_missing_from_ebird_taxonomy": primary_only_df.loc[
            ~primary_only_df["in_ebird_taxonomy"], "primary_label"
        ].tolist(),
    }

    return species_df, summary
