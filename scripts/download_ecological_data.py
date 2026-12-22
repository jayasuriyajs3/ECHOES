"""Acquire stratified GBIF ecological occurrence metadata for the 14 selected species."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import yaml
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from echoes.ecology.gbif_client import GBIFClient, save_unified_raw_occurrences  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download GBIF ecological occurrence metadata.")
    parser.add_argument(
        "--species-config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "species.yaml",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "datasets" / "raw" / "ecological" / "gbif",
    )
    parser.add_argument(
        "--target-per-species",
        type=int,
        default=2000,
    )
    parser.add_argument(
        "--page-size",
        type=int,
        default=100,
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    with args.species_config.open("r", encoding="utf-8") as fh:
        species_cfg = yaml.safe_load(fh)

    species_list: list[dict[str, Any]] = list(species_cfg.get("species") or [])
    if not species_list:
        raise ValueError(f"No species entries found in {args.species_config}")

    output_dir: Path = args.output_dir
    cache_dir = output_dir / "cache"
    raw_dir = output_dir / "raw_species"
    output_dir.mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)

    client = GBIFClient(cache_dir=cache_dir)

    taxonomy_records: list[dict[str, Any]] = []
    per_species_summary: dict[str, Any] = {}
    jsonl_paths: list[Path] = []

    for sp in tqdm(species_list, desc="GBIF ecological download", unit="species"):
        result = client.collect_species_occurrences(
            species_info=sp,
            raw_species_dir=raw_dir,
            target_per_species=args.target_per_species,
            page_size=args.page_size,
        )
        tax = dict(result["taxonomy"])
        tax["synonyms_joined"] = ";".join(tax.get("synonyms") or [])
        tax["uncertain_reasons_joined"] = ";".join(tax.get("uncertain_reasons") or [])
        taxonomy_records.append(tax)

        per_species_summary[result["species_code"]] = {
            "role": sp.get("role"),
            "common_name": sp.get("common_name"),
            "scientific_name": sp.get("scientific_name"),
            "accepted_scientific_name": tax.get("accepted_scientific_name"),
            "gbif_accepted_taxon_key": tax.get("gbif_accepted_taxon_key"),
            "match_type": tax.get("match_type"),
            "match_confidence": tax.get("match_confidence"),
            "uncertain_match": tax.get("uncertain_match"),
            "status": result["status"],
            "downloaded_records": result["downloaded_records"],
            "stratum_totals": result["stratum_totals"],
        }
        if result["jsonl_path"]:
            jsonl_paths.append(Path(result["jsonl_path"]))

    # Persist taxonomy resolution
    tax_json_path = output_dir / "taxonomy_resolution.json"
    with tax_json_path.open("w", encoding="utf-8") as fh:
        json.dump(taxonomy_records, fh, indent=2, ensure_ascii=False)

    tax_csv_path = output_dir / "taxonomy_resolution.csv"
    pd.DataFrame(taxonomy_records).to_csv(tax_csv_path, index=False)

    # Combine raw occurrences CSV
    unified_csv = output_dir / "gbif_occurrences_raw.csv"
    df_raw = save_unified_raw_occurrences(jsonl_paths, unified_csv)

    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source": "GBIF API v1 (https://api.gbif.org/v1/)",
        "target_per_species": args.target_per_species,
        "species_count": len(species_list),
        "total_raw_records": int(len(df_raw)),
        "uncertain_taxonomic_matches": [
            t["species_code"] for t in taxonomy_records if t.get("uncertain_match")
        ],
        "client_stats": client.stats,
        "per_species": per_species_summary,
        "outputs": {
            "raw_csv": str(unified_csv),
            "taxonomy_json": str(tax_json_path),
            "taxonomy_csv": str(tax_csv_path),
        },
    }
    summary_path = output_dir / "download_summary.json"
    with summary_path.open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False)

    print(
        f"GBIF acquisition complete: {len(df_raw)} raw records across {len(species_list)} species. "
        f"API requests={client.stats['api_requests']}, cache_hits={client.stats['cache_hits']}."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
