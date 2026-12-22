"""Check iNaturalist image availability for promising Western Ghats bird species."""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from echoes.ingestion.birdclef import WESTERN_GHATS_BOUNDS  # noqa: E402
from echoes.ingestion.inaturalist import INaturalistClient  # noqa: E402

# Initial candidate species explicitly named in Phase 2 task instructions
INITIAL_NAMED_CANDIDATES: list[dict[str, str]] = [
    {"primary_label": "rewbul", "common_name": "Red-whiskered Bulbul", "scientific_name": "Pycnonotus jocosus"},
    {"primary_label": "revbul", "common_name": "Red-vented Bulbul", "scientific_name": "Pycnonotus cafer"},
    {"primary_label": "whcbar1", "common_name": "White-cheeked Barbet", "scientific_name": "Psilopogon viridis"},
    {"primary_label": "copbar1", "common_name": "Coppersmith Barbet", "scientific_name": "Psilopogon haemacephalus"},
    {"primary_label": "mawthr1", "common_name": "Malabar Whistling-Thrush", "scientific_name": "Myophonus horsfieldii"},
    {"primary_label": "asikoe2", "common_name": "Asian Koel", "scientific_name": "Eudynamys scolopaceus"},
    {"primary_label": "grecou1", "common_name": "Greater Coucal", "scientific_name": "Centropus sinensis"},
    {"primary_label": "commyn", "common_name": "Common Myna", "scientific_name": "Acridotheres tristis"},
    {"primary_label": "whtkin2", "common_name": "White-throated Kingfisher", "scientific_name": "Halcyon smyrnensis"},
    {"primary_label": "magrob", "common_name": "Oriental Magpie-Robin", "scientific_name": "Copsychus saularis"},
    {"primary_label": "nilfly2", "common_name": "Nilgiri Flycatcher", "scientific_name": "Eumyias albicaudatus"},
    {"primary_label": "crfbar1", "common_name": "Malabar Barbet", "scientific_name": "Psilopogon malabaricus"},
    {"primary_label": "yebbul3", "common_name": "Yellow-browed Bulbul", "scientific_name": "Iole indica"},
    {"primary_label": "nillau1", "common_name": "Nilgiri Laughingthrush", "scientific_name": "Montecincla cachinnans"},
]


def build_candidate_query_list(birdclef_csv: Path, top_audio_n: int = 32) -> list[dict[str, str]]:
    """Combine the 14 named candidates with top Western-Ghats-relevant BirdCLEF species."""
    df = pd.read_csv(birdclef_csv)
    # Prioritize species that have both substantial primary recordings and India/WG presence
    wg_relevant = df[
        (df["primary_recordings"] >= 40)
        & (df["india_bbox_recordings"] >= 15)
        & (df["western_ghats_bbox_recordings"] >= 8)
    ].copy()
    wg_relevant["priority_score"] = (
        wg_relevant["primary_recordings"].clip(upper=250) * 0.5
        + wg_relevant["western_ghats_bbox_recordings"] * 2.0
        + wg_relevant["unique_authors"] * 0.5
    )
    wg_relevant = wg_relevant.sort_values("priority_score", ascending=False).head(top_audio_n)

    seen_labels: set[str] = set()
    candidates: list[dict[str, str]] = []

    for item in INITIAL_NAMED_CANDIDATES:
        lbl = item["primary_label"]
        if lbl not in seen_labels:
            seen_labels.add(lbl)
            candidates.append(item)

    for _, row in wg_relevant.iterrows():
        lbl = str(row["primary_label"]).strip()
        if lbl not in seen_labels:
            seen_labels.add(lbl)
            candidates.append(
                {
                    "primary_label": lbl,
                    "common_name": str(row["common_name"]),
                    "scientific_name": str(row["scientific_name"]),
                }
            )

    return candidates


def main() -> int:
    birdclef_csv = PROJECT_ROOT / "reports" / "birdclef_analysis.csv"
    if not birdclef_csv.is_file():
        print(f"ERROR: Run scripts/analyse_birdclef.py first; missing {birdclef_csv}", file=sys.stderr)
        return 1

    cache_path = PROJECT_ROOT / "datasets" / "metadata" / "cache" / "inaturalist_cache.json"
    client = INaturalistClient(cache_path=cache_path, min_interval_sec=1.05, timeout_sec=15.0)

    try:
        india_place_id = client.resolve_place_id("India")
    except Exception as exc:
        print(f"WARNING: Could not resolve India place_id via iNaturalist API: {exc}")
        india_place_id = None

    candidates = build_candidate_query_list(birdclef_csv, top_audio_n=32)
    print(f"Querying iNaturalist API for {len(candidates)} candidate species (India place_id={india_place_id})...")

    availability_rows: list[dict[str, Any]] = []
    taxonomy_rows: list[dict[str, Any]] = []

    for idx, cand in enumerate(candidates, start=1):
        try:
            res = client.check_species_availability(
                primary_label=cand["primary_label"],
                scientific_name=cand["scientific_name"],
                common_name=cand["common_name"],
                india_place_id=india_place_id,
                wg_bounds=WESTERN_GHATS_BOUNDS,
            )
        except Exception as exc:
            res = {
                "primary_label": cand["primary_label"],
                "query_scientific_name": cand["scientific_name"],
                "query_common_name": cand["common_name"],
                "matched": False,
                "match_type": "api_error",
                "inat_taxon_id": None,
                "inat_scientific_name": "",
                "inat_common_name": "",
                "inat_rank": "",
                "inat_global_observations": 0,
                "total_observations": 0,
                "research_grade_observations": 0,
                "research_grade_with_photos": 0,
                "eligible_licensed_photo_obs": 0,
                "india_eligible_photo_obs": 0,
                "western_ghats_eligible_photo_obs": 0,
                "downloaded_validated_images": 0,
                "api_status": f"API_ERROR: {exc}",
            }

        availability_rows.append(res)
        taxonomy_rows.append(
            {
                "primary_label": res["primary_label"],
                "ebird_common_name": res["query_common_name"],
                "ebird_scientific_name": res["query_scientific_name"],
                "inat_matched": res["matched"],
                "match_type": res["match_type"],
                "inat_taxon_id": res["inat_taxon_id"],
                "inat_scientific_name": res["inat_scientific_name"],
                "inat_common_name": res["inat_common_name"],
                "inat_rank": res["inat_rank"],
                "api_status": res["api_status"],
            }
        )
        print(
            f"  [{idx:02d}/{len(candidates)}] {res['primary_label']:<8} "
            f"{res['query_common_name']:<28} -> "
            f"eligible_photos={res['eligible_licensed_photo_obs']:,} | "
            f"india={res['india_eligible_photo_obs']:,} | "
            f"wg={res['western_ghats_eligible_photo_obs']:,} ({res['api_status']})"
        )

    reports_dir = PROJECT_ROOT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    avail_df = pd.DataFrame(availability_rows)
    tax_df = pd.DataFrame(taxonomy_rows)

    avail_out = reports_dir / "image_availability.csv"
    tax_out = reports_dir / "taxonomy_mapping.csv"
    avail_df.to_csv(avail_out, index=False, encoding="utf-8")
    tax_df.to_csv(tax_out, index=False, encoding="utf-8")

    print(f"Wrote: {avail_out}")
    print(f"Wrote: {tax_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
