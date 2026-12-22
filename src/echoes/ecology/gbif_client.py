"""GBIF Ecological Occurrence & Taxonomy Client for ECHOES Phase 3C."""

from __future__ import annotations

import hashlib
import json
import random
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import requests

from echoes.ingestion.birdclef import INDIA_BOUNDS, NILGIRIS_BOUNDS, WESTERN_GHATS_BOUNDS
from echoes.ingestion.taxonomy import normalize_scientific_binomial

GBIF_API_BASE = "https://api.gbif.org/v1"

SEASON_QUARTERS: list[tuple[str, str]] = [
    ("Q1_Jan_Mar", "1,3"),
    ("Q2_Apr_Jun", "4,6"),
    ("Q3_Jul_Sep", "7,9"),
    ("Q4_Oct_Dec", "10,12"),
]

RAW_OCCURRENCE_COLUMNS = [
    "gbif_occurrence_id",
    "species_code",
    "role",
    "common_name",
    "scientific_name",
    "accepted_scientific_name",
    "raw_scientific_name",
    "taxon_key",
    "accepted_taxon_key",
    "taxonomic_status",
    "country",
    "country_code",
    "state",
    "locality",
    "latitude",
    "longitude",
    "coordinate_uncertainty",
    "elevation",
    "habitat",
    "observation_date",
    "month",
    "year",
    "basis_of_record",
    "dataset_key",
    "occurrence_status",
    "licence",
    "data_quality_issues",
    "original_occurrence_identifier",
    "references_url",
    "catalog_number",
    "captive_cultivated_flag",
    "sampling_stratum",
    "region_approximation_note",
]


@dataclass(frozen=True)
class SamplingStratum:
    """Deterministic geographical/seasonal stratum for GBIF occurrence sampling."""

    name: str
    params: dict[str, Any]
    target_count: int
    approximation_note: str


def build_default_strata(target_per_species: int = 2000) -> list[SamplingStratum]:
    """Build stratified geographical and seasonal query strata up to target_per_species.

    Bounding boxes for Nilgiris and Western Ghats approximate the ecological regions.
    """
    scale = max(target_per_species / 2000.0, 0.05)

    def scaled(n: int) -> int:
        return max(1, int(round(n * scale)))

    strata: list[SamplingStratum] = []

    # 1. Nilgiris bounding box across 4 seasonal quarters (~400 at 2,000 target)
    for q_name, m_range in SEASON_QUARTERS:
        strata.append(
            SamplingStratum(
                name=f"nilgiris_bbox_{q_name}",
                params={
                    "country": "IN",
                    "decimalLatitude": f"{NILGIRIS_BOUNDS['lat_min']},{NILGIRIS_BOUNDS['lat_max']}",
                    "decimalLongitude": f"{NILGIRIS_BOUNDS['lon_min']},{NILGIRIS_BOUNDS['lon_max']}",
                    "month": m_range,
                },
                target_count=scaled(100),
                approximation_note=(
                    f"Bounding box approximation for Nilgiris "
                    f"(lat {NILGIRIS_BOUNDS['lat_min']}..{NILGIRIS_BOUNDS['lat_max']}, "
                    f"lon {NILGIRIS_BOUNDS['lon_min']}..{NILGIRIS_BOUNDS['lon_max']})"
                ),
            )
        )

    # 2. Western Ghats bounding box across 4 seasonal quarters (~560 at 2,000 target)
    for q_name, m_range in SEASON_QUARTERS:
        strata.append(
            SamplingStratum(
                name=f"western_ghats_bbox_{q_name}",
                params={
                    "country": "IN",
                    "decimalLatitude": f"{WESTERN_GHATS_BOUNDS['lat_min']},{WESTERN_GHATS_BOUNDS['lat_max']}",
                    "decimalLongitude": f"{WESTERN_GHATS_BOUNDS['lon_min']},{WESTERN_GHATS_BOUNDS['lon_max']}",
                    "month": m_range,
                },
                target_count=scaled(140),
                approximation_note=(
                    f"Bounding box approximation for Western Ghats "
                    f"(lat {WESTERN_GHATS_BOUNDS['lat_min']}..{WESTERN_GHATS_BOUNDS['lat_max']}, "
                    f"lon {WESTERN_GHATS_BOUNDS['lon_min']}..{WESTERN_GHATS_BOUNDS['lon_max']})"
                ),
            )
        )

    # 3. Southern focus states (Tamil Nadu, Kerala, Karnataka) across quarters (~540 at 2,000 target)
    for state_name in ("Tamil Nadu", "Kerala", "Karnataka"):
        for q_name, m_range in SEASON_QUARTERS:
            strata.append(
                SamplingStratum(
                    name=f"state_{state_name.lower().replace(' ', '_')}_{q_name}",
                    params={
                        "country": "IN",
                        "stateProvince": state_name,
                        "month": m_range,
                    },
                    target_count=scaled(45),
                    approximation_note=f"Administrative stateProvince={state_name}, country=IN",
                )
            )

    # 4. Broader India across quarters for regional comparison & missing-coordinate diagnostics (~500 at 2,000 target)
    for q_name, m_range in SEASON_QUARTERS:
        strata.append(
            SamplingStratum(
                name=f"india_general_{q_name}",
                params={
                    "country": "IN",
                    "month": m_range,
                },
                target_count=scaled(125),
                approximation_note=(
                    f"National filter country=IN (includes regional India outside Western Ghats "
                    f"and uncoordinated records if returned; bounding reference "
                    f"lat {INDIA_BOUNDS['lat_min']}..{INDIA_BOUNDS['lat_max']}, "
                    f"lon {INDIA_BOUNDS['lon_min']}..{INDIA_BOUNDS['lon_max']})"
                ),
            )
        )

    return strata


def _cache_key(endpoint: str, params: dict[str, Any] | None) -> str:
    payload = json.dumps(
        {"endpoint": endpoint, "params": sorted((params or {}).items())},
        sort_keys=True,
        ensure_ascii=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def extract_occurrence_record(
    raw_record: dict[str, Any],
    *,
    species_code: str,
    role: str,
    common_name: str,
    query_scientific_name: str,
    accepted_scientific_name: str | None,
    accepted_taxon_key: int | None,
    sampling_stratum: str,
    region_approximation_note: str,
) -> dict[str, Any]:
    """Flatten a raw GBIF occurrence JSON object without inventing missing attributes."""
    issues = raw_record.get("issues")
    if isinstance(issues, list):
        issues_str = ";".join(str(x) for x in issues) if issues else None
    elif issues is None or issues == "":
        issues_str = None
    else:
        issues_str = str(issues)

    captive_raw = raw_record.get("http://unknown.org/captive_cultivated")
    if captive_raw is None:
        captive_raw = raw_record.get("captive")

    orig_occ_id = (
        raw_record.get("occurrenceID")
        or raw_record.get("references")
        or raw_record.get("identifier")
        or None
    )

    return {
        "gbif_occurrence_id": raw_record.get("key") or raw_record.get("gbifID"),
        "species_code": species_code,
        "role": role,
        "common_name": common_name,
        "scientific_name": query_scientific_name,
        "accepted_scientific_name": accepted_scientific_name or raw_record.get("acceptedScientificName"),
        "raw_scientific_name": raw_record.get("scientificName"),
        "taxon_key": raw_record.get("taxonKey"),
        "accepted_taxon_key": accepted_taxon_key or raw_record.get("acceptedTaxonKey"),
        "taxonomic_status": raw_record.get("taxonomicStatus"),
        "country": raw_record.get("country"),
        "country_code": raw_record.get("countryCode"),
        "state": raw_record.get("stateProvince"),
        "locality": raw_record.get("locality") or raw_record.get("verbatimLocality"),
        "latitude": raw_record.get("decimalLatitude"),
        "longitude": raw_record.get("decimalLongitude"),
        "coordinate_uncertainty": raw_record.get("coordinateUncertaintyInMeters"),
        "elevation": raw_record.get("elevation"),
        "habitat": raw_record.get("habitat"),
        "observation_date": raw_record.get("eventDate"),
        "month": raw_record.get("month"),
        "year": raw_record.get("year"),
        "basis_of_record": raw_record.get("basisOfRecord"),
        "dataset_key": raw_record.get("datasetKey"),
        "occurrence_status": raw_record.get("occurrenceStatus"),
        "licence": raw_record.get("license"),
        "data_quality_issues": issues_str,
        "original_occurrence_identifier": orig_occ_id,
        "references_url": raw_record.get("references"),
        "catalog_number": raw_record.get("catalogNumber"),
        "captive_cultivated_flag": captive_raw,
        "sampling_stratum": sampling_stratum,
        "region_approximation_note": region_approximation_note,
    }


class GBIFClient:
    """Rate-limited, caching client for GBIF v1 taxonomy and occurrence endpoints."""

    def __init__(
        self,
        cache_dir: Path,
        base_url: str = GBIF_API_BASE,
        timeout: float = 15.0,
        min_interval_seconds: float = 0.15,
        max_retries: int = 4,
        session: requests.Session | None = None,
        seed: int = 42,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.min_interval_seconds = min_interval_seconds
        self.max_retries = max_retries
        self.session = session or requests.Session()
        self.session.headers.setdefault(
            "User-Agent",
            "ECHOES-OotyHacks2026/0.1 (Biodiversity Research Platform)",
        )
        self.rng = random.Random(seed)
        self._last_request_ts: float = 0.0
        self.stats = {"api_requests": 0, "cache_hits": 0, "retries": 0}

    def _throttle(self) -> None:
        elapsed = time.monotonic() - self._last_request_ts
        if elapsed < self.min_interval_seconds:
            time.sleep(self.min_interval_seconds - elapsed)

    def get_json(
        self,
        endpoint: str,
        params: dict[str, Any] | None = None,
        use_cache: bool = True,
    ) -> dict[str, Any]:
        """Fetch JSON from GBIF API with deterministic disk caching and backoff retries."""
        endpoint_norm = "/" + endpoint.lstrip("/")
        key = _cache_key(endpoint_norm, params)
        cache_path = self.cache_dir / f"{key}.json"

        if use_cache and cache_path.exists():
            with cache_path.open("r", encoding="utf-8") as fh:
                payload = json.load(fh)
            self.stats["cache_hits"] += 1
            return payload["response"]

        url = f"{self.base_url}{endpoint_norm}"
        last_error: Exception | None = None

        for attempt in range(1, self.max_retries + 1):
            self._throttle()
            self._last_request_ts = time.monotonic()
            self.stats["api_requests"] += 1
            try:
                resp = self.session.get(url, params=params, timeout=self.timeout)
                if resp.status_code in (429, 500, 502, 503, 504):
                    retry_after = resp.headers.get("Retry-After")
                    wait_s = (
                        float(retry_after)
                        if retry_after and retry_after.replace(".", "", 1).isdigit()
                        else min(30.0, (1.8**attempt) + self.rng.uniform(0.1, 0.8))
                    )
                    last_error = requests.HTTPError(
                        f"GBIF HTTP {resp.status_code} for {endpoint_norm}",
                        response=resp,
                    )
                    if attempt < self.max_retries:
                        self.stats["retries"] += 1
                        time.sleep(wait_s)
                        continue
                    resp.raise_for_status()

                resp.raise_for_status()
                data = resp.json()

                if use_cache:
                    envelope = {
                        "endpoint": endpoint_norm,
                        "params": params or {},
                        "fetched_at": datetime.now(timezone.utc).isoformat(),
                        "response": data,
                    }
                    tmp_path = cache_path.with_suffix(".tmp")
                    with tmp_path.open("w", encoding="utf-8") as fh:
                        json.dump(envelope, fh, ensure_ascii=False)
                    tmp_path.replace(cache_path)

                return data
            except (requests.RequestException, ValueError) as exc:
                last_error = exc
                if attempt < self.max_retries:
                    self.stats["retries"] += 1
                    time.sleep(min(20.0, (1.6**attempt) + self.rng.uniform(0.1, 0.6)))
                    continue
                raise

        if last_error is not None:
            raise last_error
        raise RuntimeError(f"Unexpected GBIF request failure for {endpoint_norm}")

    def resolve_species(
        self,
        species_code: str,
        scientific_name: str,
        common_name: str | None = None,
    ) -> dict[str, Any]:
        """Resolve accepted GBIF taxonomy and synonyms, flagging any uncertain match."""
        query_binomial = normalize_scientific_binomial(scientific_name)
        match = self.get_json(
            "/species/match",
            params={"name": query_binomial, "class": "Aves", "strict": "true"},
        )

        match_type = str(match.get("matchType") or "NONE").upper()
        confidence = int(match.get("confidence") or 0)
        usage_key = match.get("usageKey")

        # Fallback non-strict check only to surface candidate for review, never silently accept
        fallback_used = False
        if match_type == "NONE" or usage_key is None:
            fallback = self.get_json(
                "/species/match",
                params={"name": query_binomial, "class": "Aves", "strict": "false"},
            )
            if fallback.get("usageKey") is not None:
                match = fallback
                match_type = str(match.get("matchType") or "NONE").upper()
                confidence = int(match.get("confidence") or 0)
                usage_key = match.get("usageKey")
                fallback_used = True

        status = str(match.get("status") or "").upper()
        accepted_key = match.get("acceptedUsageKey") or usage_key
        accepted_details: dict[str, Any] = {}
        if accepted_key is not None and (status == "SYNONYM" or accepted_key != usage_key):
            accepted_details = self.get_json(f"/species/{int(accepted_key)}")
        elif usage_key is not None:
            accepted_details = self.get_json(f"/species/{int(usage_key)}")

        accepted_scientific = (
            accepted_details.get("canonicalName")
            or accepted_details.get("scientificName")
            or match.get("canonicalName")
            or match.get("scientificName")
        )
        accepted_binomial = normalize_scientific_binomial(accepted_scientific)

        synonyms: list[str] = []
        if accepted_key is not None:
            offset = 0
            while True:
                syn_page = self.get_json(
                    f"/species/{int(accepted_key)}/synonyms",
                    params={"limit": 100, "offset": offset},
                )
                for row in syn_page.get("results", []):
                    syn_name = row.get("canonicalName") or row.get("scientificName")
                    if syn_name and syn_name not in synonyms:
                        synonyms.append(syn_name)
                if syn_page.get("endOfRecords", True) or len(synonyms) >= 100:
                    break
                offset += 100

        uncertain_reasons: list[str] = []
        if usage_key is None:
            uncertain_reasons.append("no_usage_key")
        if match_type not in {"EXACT"}:
            uncertain_reasons.append(f"match_type={match_type}")
        if confidence < 90:
            uncertain_reasons.append(f"low_confidence={confidence}")
        if fallback_used:
            uncertain_reasons.append("non_strict_fallback_used")
        if status not in {"ACCEPTED", "SYNONYM"}:
            uncertain_reasons.append(f"taxonomic_status={status or 'UNKNOWN'}")
        if accepted_binomial and query_binomial and accepted_binomial != query_binomial:
            if query_binomial not in {normalize_scientific_binomial(s) for s in synonyms}:
                uncertain_reasons.append(
                    f"binomial_mismatch:{query_binomial}!={accepted_binomial}"
                )

        return {
            "species_code": species_code,
            "common_name": common_name,
            "query_scientific_name": query_binomial,
            "gbif_usage_key": usage_key,
            "gbif_accepted_taxon_key": accepted_key,
            "accepted_scientific_name": accepted_binomial or accepted_scientific,
            "full_scientific_name": accepted_details.get("scientificName") or match.get("scientificName"),
            "taxonomic_rank": accepted_details.get("rank") or match.get("rank"),
            "taxonomic_status": status,
            "match_type": match_type,
            "match_confidence": confidence,
            "order": accepted_details.get("order") or match.get("order"),
            "family": accepted_details.get("family") or match.get("family"),
            "genus": accepted_details.get("genus") or match.get("genus"),
            "synonyms": synonyms,
            "uncertain_match": bool(uncertain_reasons),
            "uncertain_reasons": uncertain_reasons,
        }

    def fetch_stratum_occurrences(
        self,
        taxon_key: int,
        stratum: SamplingStratum,
        page_size: int = 100,
    ) -> tuple[list[dict[str, Any]], int]:
        """Fetch geographically/seasonally representative pages for one stratum.

        When total_available exceeds stratum.target_count, samples across recent
        and historical year windows at low offsets (GBIF stalls on deep offsets).
        """
        effective_limit = min(300, max(page_size, stratum.target_count)) if page_size >= 50 else page_size
        base_params = {"taxonKey": int(taxon_key), **stratum.params}
        first_page = self.get_json(
            "/occurrence/search",
            params={**base_params, "limit": effective_limit, "offset": 0},
        )
        total_available = int(first_page.get("count") or 0)
        first_results = list(first_page.get("results") or [])
        if total_available == 0 or not first_results:
            return [], total_available

        if total_available <= stratum.target_count or page_size < 20:
            collected = list(first_results)
            seen_keys = {r.get("key") or r.get("gbifID") for r in collected}
            offset = effective_limit
            last_page = first_page
            while len(collected) < stratum.target_count and not last_page.get("endOfRecords", True):
                last_page = self.get_json(
                    "/occurrence/search",
                    params={**base_params, "limit": effective_limit, "offset": offset},
                )
                rows = list(last_page.get("results") or [])
                if not rows:
                    break
                for row in rows:
                    k = row.get("key") or row.get("gbifID")
                    if k is not None and k in seen_keys:
                        continue
                    seen_keys.add(k)
                    collected.append(row)
                offset += effective_limit
            return collected[: stratum.target_count], total_available

        # Sample across 2 complementary year windows (recent + historical) + offset=0 remainder
        half_target = max(1, stratum.target_count // 2)
        collected: list[dict[str, Any]] = []
        seen_keys: set[Any] = set()

        for yr_range in ("2022,2026", "2012,2021"):
            if len(collected) >= stratum.target_count:
                break
            page = self.get_json(
                "/occurrence/search",
                params={**base_params, "year": yr_range, "limit": min(300, half_target), "offset": 0},
            )
            for row in page.get("results") or []:
                k = row.get("key") or row.get("gbifID")
                if k is not None and k in seen_keys:
                    continue
                seen_keys.add(k)
                collected.append(row)
                if len(collected) >= stratum.target_count:
                    break

        for row in first_results:
            if len(collected) >= stratum.target_count:
                break
            k = row.get("key") or row.get("gbifID")
            if k is not None and k in seen_keys:
                continue
            seen_keys.add(k)
            collected.append(row)

        return collected[: stratum.target_count], total_available

    def collect_species_occurrences(
        self,
        species_info: dict[str, Any],
        raw_species_dir: Path,
        target_per_species: int = 2000,
        page_size: int = 100,
    ) -> dict[str, Any]:
        """Resolve taxonomy and fetch stratified occurrences for one species, with resume support."""
        species_code = str(species_info["primary_label"])
        scientific_name = str(species_info["scientific_name"])
        common_name = str(species_info.get("common_name") or "")
        role = str(species_info.get("role") or "UNKNOWN")

        raw_species_dir.mkdir(parents=True, exist_ok=True)
        jsonl_path = raw_species_dir / f"occurrences_raw_{species_code}.jsonl"

        taxonomy = self.resolve_species(
            species_code=species_code,
            scientific_name=scientific_name,
            common_name=common_name,
        )
        accepted_key = taxonomy["gbif_accepted_taxon_key"]
        if accepted_key is None or taxonomy["uncertain_match"]:
            # If uncertain, do NOT silently download under an unverified fuzzy key
            if accepted_key is None or taxonomy["match_type"] in {"NONE", "FUZZY"}:
                return {
                    "species_code": species_code,
                    "taxonomy": taxonomy,
                    "status": "SKIPPED_UNCERTAIN_TAXONOMY",
                    "downloaded_records": 0,
                    "stratum_totals": {},
                    "jsonl_path": None,
                }

        strata = build_default_strata(target_per_species=target_per_species)
        seen_ids: set[int] = set()
        records: list[dict[str, Any]] = []
        stratum_totals: dict[str, dict[str, int]] = {}

        for stratum in strata:
            if len(records) >= target_per_species:
                break
            raw_rows, available_count = self.fetch_stratum_occurrences(
                taxon_key=int(accepted_key),
                stratum=stratum,
                page_size=page_size,
            )
            added_from_stratum = 0
            for raw_row in raw_rows:
                occ_id = raw_row.get("key") or raw_row.get("gbifID")
                if occ_id is None:
                    continue
                occ_int = int(occ_id)
                if occ_int in seen_ids:
                    continue
                seen_ids.add(occ_int)
                flat = extract_occurrence_record(
                    raw_row,
                    species_code=species_code,
                    role=role,
                    common_name=common_name,
                    query_scientific_name=scientific_name,
                    accepted_scientific_name=taxonomy.get("accepted_scientific_name"),
                    accepted_taxon_key=accepted_key,
                    sampling_stratum=stratum.name,
                    region_approximation_note=stratum.approximation_note,
                )
                records.append(flat)
                added_from_stratum += 1
                if len(records) >= target_per_species:
                    break

            stratum_totals[stratum.name] = {
                "gbif_total_available": available_count,
                "unique_added": added_from_stratum,
            }

        # Persist raw JSONL deterministically
        tmp_jsonl = jsonl_path.with_suffix(".tmp")
        with tmp_jsonl.open("w", encoding="utf-8") as fh:
            for rec in records:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        tmp_jsonl.replace(jsonl_path)

        return {
            "species_code": species_code,
            "taxonomy": taxonomy,
            "status": "COMPLETED",
            "downloaded_records": len(records),
            "stratum_totals": stratum_totals,
            "jsonl_path": str(jsonl_path),
        }


def save_unified_raw_occurrences(
    species_jsonl_paths: list[Path],
    output_csv: Path,
) -> pd.DataFrame:
    """Combine per-species JSONL files into one unified raw CSV while preserving nulls."""
    rows: list[dict[str, Any]] = []
    for path in species_jsonl_paths:
        if not path.exists():
            continue
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))

    df = pd.DataFrame(rows, columns=RAW_OCCURRENCE_COLUMNS)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    tmp_csv = output_csv.with_suffix(".tmp")
    df.to_csv(tmp_csv, index=False)
    tmp_csv.replace(output_csv)
    return df
