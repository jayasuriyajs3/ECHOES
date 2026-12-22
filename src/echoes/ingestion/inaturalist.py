"""iNaturalist API v1 client with caching, rate limiting, retries, and synonym handling."""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any

import requests

from echoes.ingestion.taxonomy import normalize_scientific_binomial, normalize_species_name

INAT_API_BASE = "https://api.inaturalist.org/v1"
ELIGIBLE_PHOTO_LICENSES = "cc0,cc-by,cc-by-nc,cc-by-sa,cc-by-nc-sa"


class INaturalistClient:
    """Rate-limited, cached client for iNaturalist API v1 metadata queries."""

    def __init__(
        self,
        cache_path: Path | None = None,
        min_interval_sec: float = 1.05,
        timeout_sec: float = 15.0,
        max_retries: int = 3,
        session: requests.Session | None = None,
    ) -> None:
        self.cache_path = cache_path
        self.min_interval_sec = min_interval_sec
        self.timeout_sec = timeout_sec
        self.max_retries = max_retries
        self.session = session or requests.Session()
        self.session.headers.setdefault(
            "User-Agent",
            "ECHOES-Biodiversity-Research/0.2 (OotyHacks2026-Phase2-MetadataAudit)",
        )
        self._last_request_ts = 0.0
        self._cache: dict[str, Any] = {}
        if self.cache_path and self.cache_path.is_file():
            try:
                self._cache = json.loads(self.cache_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                self._cache = {}

    def _save_cache(self) -> None:
        if self.cache_path is None:
            return
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache_path.write_text(json.dumps(self._cache, indent=2), encoding="utf-8")

    def _make_cache_key(self, endpoint: str, params: dict[str, Any]) -> str:
        sorted_items = "&".join(f"{k}={params[k]}" for k in sorted(params.keys()))
        return f"{endpoint}?{sorted_items}"

    def get_json(self, endpoint: str, params: dict[str, Any]) -> dict[str, Any]:
        """Perform a cached GET request against iNaturalist API with retries and backoff."""
        cache_key = self._make_cache_key(endpoint, params)
        if cache_key in self._cache:
            return self._cache[cache_key]

        url = f"{INAT_API_BASE}/{endpoint.lstrip('/')}"
        last_error: Exception | None = None

        for attempt in range(self.max_retries):
            elapsed = time.monotonic() - self._last_request_ts
            if elapsed < self.min_interval_sec:
                time.sleep(self.min_interval_sec - elapsed)

            try:
                self._last_request_ts = time.monotonic()
                resp = self.session.get(url, params=params, timeout=self.timeout_sec)
                if resp.status_code == 429 or resp.status_code >= 500:
                    backoff = min(2.0 ** attempt * 1.5, 12.0)
                    time.sleep(backoff)
                    last_error = requests.HTTPError(
                        f"HTTP {resp.status_code} from {url}", response=resp
                    )
                    continue
                resp.raise_for_status()
                payload = resp.json()
                self._cache[cache_key] = payload
                self._save_cache()
                return payload
            except (requests.RequestException, ValueError) as exc:
                last_error = exc
                if attempt < self.max_retries - 1:
                    time.sleep(min(2.0 ** attempt, 8.0))

        raise RuntimeError(f"iNaturalist API request failed after {self.max_retries} attempts: {last_error}")

    def resolve_place_id(self, query: str) -> int | None:
        """Resolve an iNaturalist place_id dynamically by name."""
        payload = self.get_json("places/autocomplete", {"q": query, "per_page": 5})
        results = payload.get("results", [])
        if not results:
            return None
        query_norm = normalize_species_name(query)
        for item in results:
            if normalize_species_name(item.get("name")) == query_norm:
                return int(item["id"])
        return int(results[0]["id"])

    def resolve_taxon(
        self,
        scientific_name: str,
        common_name: str | None = None,
    ) -> dict[str, Any]:
        """Resolve a bird species to its iNaturalist taxon record, handling synonyms."""
        target_norm = normalize_scientific_binomial(scientific_name)
        payload = self.get_json(
            "taxa",
            {"q": scientific_name, "rank": "species", "iconic_taxa": "Aves", "per_page": 10},
        )
        results = payload.get("results", [])

        # Fallback query without iconic_taxa constraint if empty
        if not results:
            payload = self.get_json("taxa", {"q": scientific_name, "per_page": 10})
            results = payload.get("results", [])

        chosen: dict[str, Any] | None = None
        match_type = "unmatched"

        # 1. Exact scientific name match
        for item in results:
            if normalize_scientific_binomial(item.get("name")) == target_norm:
                chosen = item
                match_type = "exact_scientific"
                break

        # 2. Synonym / matched_term match (e.g. eBird vs iNat taxonomy differences)
        if chosen is None:
            for item in results:
                matched_term = normalize_scientific_binomial(item.get("matched_term"))
                if matched_term == target_norm and item.get("rank") in {"species", "subspecies"}:
                    chosen = item
                    match_type = "synonym_or_matched_term"
                    break

        # 3. Common name fallback if provided
        if chosen is None and common_name:
            com_payload = self.get_json(
                "taxa",
                {"q": common_name, "rank": "species", "iconic_taxa": "Aves", "per_page": 5},
            )
            com_results = com_payload.get("results", [])
            com_norm = normalize_species_name(common_name)
            for item in com_results:
                if normalize_species_name(item.get("preferred_common_name")) == com_norm:
                    chosen = item
                    match_type = "common_name_match"
                    break

        if chosen is None:
            return {
                "matched": False,
                "match_type": "unmatched",
                "inat_taxon_id": None,
                "inat_scientific_name": "",
                "inat_common_name": "",
                "inat_rank": "",
                "inat_global_observations": 0,
            }

        return {
            "matched": True,
            "match_type": match_type,
            "inat_taxon_id": int(chosen["id"]),
            "inat_scientific_name": chosen.get("name", ""),
            "inat_common_name": chosen.get("preferred_common_name", ""),
            "inat_rank": chosen.get("rank", ""),
            "inat_global_observations": int(chosen.get("observations_count", 0) or 0),
        }

    def count_observations(self, **params: Any) -> int:
        """Return total_results for an observations query using per_page=0."""
        query_params = {"per_page": 0, **params}
        payload = self.get_json("observations", query_params)
        return int(payload.get("total_results", 0) or 0)

    def check_species_availability(
        self,
        primary_label: str,
        scientific_name: str,
        common_name: str,
        india_place_id: int | None = None,
        wg_bounds: dict[str, float] | None = None,
    ) -> dict[str, Any]:
        """Collect multi-tier iNaturalist observation and licensed photo counts."""
        taxon_info = self.resolve_taxon(scientific_name, common_name=common_name)
        if not taxon_info["matched"] or taxon_info["inat_taxon_id"] is None:
            return {
                "primary_label": primary_label,
                "query_scientific_name": scientific_name,
                "query_common_name": common_name,
                **taxon_info,
                "total_observations": 0,
                "research_grade_observations": 0,
                "research_grade_with_photos": 0,
                "eligible_licensed_photo_obs": 0,
                "india_eligible_photo_obs": 0,
                "western_ghats_eligible_photo_obs": 0,
                "downloaded_validated_images": 0,
                "api_status": "UNMATCHED",
            }

        tid = taxon_info["inat_taxon_id"]
        total_obs = self.count_observations(taxon_id=tid)
        rg_obs = self.count_observations(taxon_id=tid, quality_grade="research")
        rg_photos = self.count_observations(taxon_id=tid, quality_grade="research", photos="true")
        eligible_photos = self.count_observations(
            taxon_id=tid,
            quality_grade="research",
            photos="true",
            photo_license=ELIGIBLE_PHOTO_LICENSES,
        )

        india_eligible = 0
        if india_place_id is not None:
            india_eligible = self.count_observations(
                taxon_id=tid,
                quality_grade="research",
                photos="true",
                photo_license=ELIGIBLE_PHOTO_LICENSES,
                place_id=india_place_id,
            )

        wg_eligible = 0
        if wg_bounds is not None:
            wg_eligible = self.count_observations(
                taxon_id=tid,
                quality_grade="research",
                photos="true",
                photo_license=ELIGIBLE_PHOTO_LICENSES,
                swlat=wg_bounds["lat_min"],
                nelat=wg_bounds["lat_max"],
                swlng=wg_bounds["lon_min"],
                nelng=wg_bounds["lon_max"],
            )

        return {
            "primary_label": primary_label,
            "query_scientific_name": scientific_name,
            "query_common_name": common_name,
            **taxon_info,
            "total_observations": total_obs,
            "research_grade_observations": rg_obs,
            "research_grade_with_photos": rg_photos,
            "eligible_licensed_photo_obs": eligible_photos,
            "india_eligible_photo_obs": india_eligible,
            "western_ghats_eligible_photo_obs": wg_eligible,
            "downloaded_validated_images": 0,
            "api_status": "VERIFIED",
        }
