"""Licensed iNaturalist bird photograph acquisition and Pillow/ImageHash validation."""

from __future__ import annotations

from collections import Counter
import hashlib
from pathlib import Path
import time
from typing import Any

import imagehash
import pandas as pd
from PIL import Image
import requests
from tqdm import tqdm
import yaml

from echoes.ingestion.birdclef import WESTERN_GHATS_BOUNDS
from echoes.ingestion.inaturalist import ELIGIBLE_PHOTO_LICENSES, INaturalistClient

ALLOWED_PHOTO_LICENSES = {"cc0", "cc-by", "cc-by-nc", "cc-by-sa", "cc-by-nc-sa"}


def _compute_sha256(path: Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def validate_image_file(path: Path) -> dict[str, Any]:
    """Validate an image file by decoding pixels with Pillow and computing hashes."""
    if not path.is_file():
        return {"valid": False, "error": "file_missing"}
    size = path.stat().st_size
    if size <= 0:
        return {"valid": False, "error": "zero_byte_file", "file_size_bytes": 0}
    try:
        with Image.open(path) as img:
            img.load()
            width, height = img.size
            fmt = str(img.format or "").upper()
            if width <= 0 or height <= 0:
                return {"valid": False, "error": "invalid_dimensions", "file_size_bytes": size}
            phash = str(imagehash.phash(img))
        return {
            "valid": True,
            "error": "",
            "width": int(width),
            "height": int(height),
            "image_format": fmt,
            "file_size_bytes": size,
            "sha256": _compute_sha256(path),
            "phash": phash,
        }
    except Exception as exc:
        return {
            "valid": False,
            "error": f"image_decode_error:{type(exc).__name__}:{exc}",
            "file_size_bytes": size,
        }


def _build_photo_url(photo_obj: dict[str, Any], preferred_size: str = "large") -> str:
    """Derive a licensed medium/large iNaturalist photo URL from API photo object."""
    raw_url = str(photo_obj.get("url") or "").strip()
    if not raw_url:
        return ""
    for token in ("/square.", "/small.", "/thumb.", "/medium.", "/large.", "/original."):
        if token in raw_url:
            return raw_url.replace(token, f"/{preferred_size}.")
    return raw_url


def _select_eligible_photo(obs: dict[str, Any]) -> dict[str, Any] | None:
    """Pick the first photo in an observation whose photo-level license is eligible."""
    for photo in obs.get("photos", []) or []:
        lic = str(photo.get("license_code") or "").strip().lower()
        if lic in ALLOWED_PHOTO_LICENSES:
            return photo
    return None


def _fetch_candidate_observations(
    client: INaturalistClient,
    taxon_id: int,
    target_count: int,
    india_place_id: int | None,
) -> list[dict[str, Any]]:
    """Fetch diverse Research-Grade observations prioritizing WG -> India -> Global."""
    passes: list[tuple[str, dict[str, Any]]] = [
        (
            "western_ghats",
            {
                "swlat": WESTERN_GHATS_BOUNDS["lat_min"],
                "nelat": WESTERN_GHATS_BOUNDS["lat_max"],
                "swlng": WESTERN_GHATS_BOUNDS["lon_min"],
                "nelng": WESTERN_GHATS_BOUNDS["lon_max"],
            },
        )
    ]
    if india_place_id is not None:
        passes.append(("india", {"place_id": india_place_id}))
    passes.append(("global", {}))

    seen_obs_ids: set[int] = set()
    collected: list[dict[str, Any]] = []
    # Fetch slightly above target so contributor caps and dedup still hit target cleanly
    desired_pool = max(target_count * 3, target_count + 40)

    for geo_tier, geo_params in passes:
        if len(collected) >= desired_pool:
            break
        page = 1
        while len(collected) < desired_pool and page <= 6:
            params = {
                "taxon_id": taxon_id,
                "quality_grade": "research",
                "photos": "true",
                "photo_license": ELIGIBLE_PHOTO_LICENSES,
                "order_by": "votes",
                "per_page": 100,
                "page": page,
                **geo_params,
            }
            payload = client.get_json("observations", params)
            results = payload.get("results", []) or []
            if not results:
                break
            for obs in results:
                obs_id = int(obs["id"])
                if obs_id in seen_obs_ids:
                    continue
                seen_obs_ids.add(obs_id)
                obs["_geo_tier"] = geo_tier
                collected.append(obs)
            if len(results) < 100:
                break
            page += 1

    return collected


def _download_image_bytes(
    session: requests.Session,
    url: str,
    dest_path: Path,
    timeout_sec: float = 20.0,
    max_retries: int = 3,
) -> tuple[bool, str]:
    """Stream an image URL to a staging path with retries."""
    last_err = ""
    for attempt in range(max_retries):
        try:
            with session.get(url, stream=True, timeout=timeout_sec) as resp:
                if resp.status_code == 429 or resp.status_code >= 500:
                    time.sleep(min(2.0 ** attempt * 1.5, 10.0))
                    last_err = f"HTTP_{resp.status_code}"
                    continue
                resp.raise_for_status()
                with dest_path.open("wb") as handle:
                    for chunk in resp.iter_content(chunk_size=32768):
                        if chunk:
                            handle.write(chunk)
            return True, ""
        except requests.RequestException as exc:
            last_err = f"{type(exc).__name__}:{exc}"
            time.sleep(min(1.5 * (attempt + 1), 6.0))
    return False, last_err


def acquire_inaturalist_images(
    species_yaml_path: Path,
    manifest_csv: Path,
    failed_csv: Path,
    project_root: Path,
    known_target: int = 150,
    unfamiliar_target: int = 50,
    pilot_per_species: int | None = None,
    max_per_contributor: int = 4,
    client: INaturalistClient | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Acquire and validate licensed iNaturalist photographs for selected species."""
    species_cfg = yaml.safe_load(species_yaml_path.read_text(encoding="utf-8"))
    species_entries = species_cfg.get("species", [])
    known_ids = set(species_cfg.get("known_species_ids", []))

    cache_path = project_root / "datasets" / "metadata" / "cache" / "inaturalist_obs_cache.json"
    client = client or INaturalistClient(cache_path=cache_path, min_interval_sec=1.05, timeout_sec=15.0)
    img_session = requests.Session()
    img_session.headers.setdefault(
        "User-Agent",
        "ECHOES-Biodiversity-Research/0.3 (OotyHacks2026-Phase3A-ImageAcquisition)",
    )

    try:
        india_place_id = client.resolve_place_id("India")
    except Exception:
        india_place_id = 6681  # Verified in Phase 2

    # Resume from existing manifest if present
    manifest_rows: list[dict[str, Any]] = []
    valid_by_species: dict[str, list[dict[str, Any]]] = {}
    seen_obs_global: set[int] = set()
    seen_photo_global: set[int] = set()
    seen_sha256_global: set[str] = set()

    if manifest_csv.is_file():
        existing_df = pd.read_csv(manifest_csv, low_memory=False)
        for rec in existing_df.to_dict(orient="records"):
            local_rel = str(rec.get("local_path") or "")
            local_abs = project_root / local_rel if local_rel else None
            if (
                rec.get("validation_status") == "VALID"
                and local_abs is not None
                and local_abs.is_file()
                and local_abs.stat().st_size > 0
            ):
                sp = str(rec["species_code"])
                valid_by_species.setdefault(sp, []).append(rec)
                seen_obs_global.add(int(rec["observation_id"]))
                seen_photo_global.add(int(rec["photo_id"]))
                if rec.get("sha256"):
                    seen_sha256_global.add(str(rec["sha256"]))
                manifest_rows.append(rec)

    failed_rows: list[dict[str, Any]] = []
    staging_dir = project_root / "datasets" / "interim" / "_image_staging"
    staging_dir.mkdir(parents=True, exist_ok=True)

    duplicate_skips = 0
    corrupt_count = 0

    for entry in species_entries:
        sp_code = str(entry["primary_label"])
        sci_name = str(entry["scientific_name"])
        taxon_id = int(entry["inat_taxon_id"])
        role = "KNOWN" if sp_code in known_ids else "UNFAMILIAR"
        target = pilot_per_species if pilot_per_species is not None else (
            known_target if role == "KNOWN" else unfamiliar_target
        )

        existing_count = len(valid_by_species.get(sp_code, []))
        if existing_count >= target:
            print(f"  [SKIP] {sp_code:<8} already has {existing_count}/{target} valid images.")
            continue

        out_dir = project_root / "datasets" / "raw" / "images" / role.lower() / sp_code
        out_dir.mkdir(parents=True, exist_ok=True)

        contributor_counts: Counter[str] = Counter(
            str(r.get("photographer", "")) for r in valid_by_species.get(sp_code, [])
        )

        candidates = _fetch_candidate_observations(client, taxon_id, target, india_place_id)

        # Two-pass selection over candidates: strict contributor cap first, relaxed cap if short
        for cap in (max_per_contributor, max_per_contributor * 3, 9999):
            if len(valid_by_species.get(sp_code, [])) >= target:
                break

            pbar = tqdm(
                candidates,
                desc=f"Images {sp_code} (cap={cap})",
                leave=False,
            )
            for obs in pbar:
                if len(valid_by_species.get(sp_code, [])) >= target:
                    break

                obs_id = int(obs["id"])
                if obs_id in seen_obs_global:
                    continue

                photo = _select_eligible_photo(obs)
                if photo is None:
                    continue
                photo_id = int(photo["id"])
                if photo_id in seen_photo_global:
                    duplicate_skips += 1
                    continue

                user_obj = obs.get("user") or {}
                contributor = str(
                    photo.get("attribution")
                    or user_obj.get("name")
                    or user_obj.get("login")
                    or f"user_{user_obj.get('id', 'unknown')}"
                ).strip()
                user_key = str(user_obj.get("id") or contributor)
                if contributor_counts[user_key] >= cap:
                    continue

                url_large = _build_photo_url(photo, "large")
                url_med = _build_photo_url(photo, "medium")
                if not url_large:
                    continue

                ext = Path(url_large.split("?")[0]).suffix.lower()
                if ext not in {".jpg", ".jpeg", ".png", ".webp"}:
                    ext = ".jpg"

                target_rel = f"datasets/raw/images/{role.lower()}/{sp_code}/inat_{obs_id}_{photo_id}{ext}"
                target_abs = project_root / target_rel
                stage_abs = staging_dir / f"inat_{obs_id}_{photo_id}{ext}"

                ok, err = _download_image_bytes(img_session, url_large, stage_abs)
                used_url = url_large
                if not ok and url_med and url_med != url_large:
                    ok, err = _download_image_bytes(img_session, url_med, stage_abs)
                    used_url = url_med

                if not ok:
                    stage_abs.unlink(missing_ok=True)
                    failed_rows.append(
                        {
                            "modality": "image",
                            "species_code": sp_code,
                            "source_identifier": f"obs_{obs_id}_photo_{photo_id}",
                            "url": used_url,
                            "error": err,
                        }
                    )
                    continue

                check = validate_image_file(stage_abs)
                if not check["valid"]:
                    stage_abs.unlink(missing_ok=True)
                    corrupt_count += 1
                    failed_rows.append(
                        {
                            "modality": "image",
                            "species_code": sp_code,
                            "source_identifier": f"obs_{obs_id}_photo_{photo_id}",
                            "url": used_url,
                            "error": check["error"],
                        }
                    )
                    continue

                if check["sha256"] in seen_sha256_global:
                    stage_abs.unlink(missing_ok=True)
                    duplicate_skips += 1
                    continue

                if target_abs.exists():
                    target_abs.unlink(missing_ok=True)
                stage_abs.replace(target_abs)

                # Extract permitted geographic metadata cleanly without inventing missing coords
                geojson = obs.get("geojson") or {}
                coords = geojson.get("coordinates") if isinstance(geojson, dict) else None
                lon = float(coords[0]) if isinstance(coords, list) and len(coords) >= 2 else None
                lat = float(coords[1]) if isinstance(coords, list) and len(coords) >= 2 else None

                rec = {
                    "species_code": sp_code,
                    "scientific_name": sci_name,
                    "observation_id": obs_id,
                    "photo_id": photo_id,
                    "taxon_id": taxon_id,
                    "photographer": contributor,
                    "contributor_id": user_key,
                    "source_url": used_url,
                    "observation_url": f"https://www.inaturalist.org/observations/{obs_id}",
                    "photo_license": str(photo.get("license_code") or "").lower(),
                    "observation_date": str(obs.get("observed_on") or ""),
                    "geo_tier": str(obs.get("_geo_tier") or ""),
                    "place_guess": str(obs.get("place_guess") or ""),
                    "geoprivacy": str(obs.get("geoprivacy") or ""),
                    "coordinates_obscured": bool(obs.get("obscured", False)),
                    "latitude": lat,
                    "longitude": lon,
                    "local_path": target_rel,
                    "width": check["width"],
                    "height": check["height"],
                    "image_format": check["image_format"],
                    "file_size_bytes": check["file_size_bytes"],
                    "sha256": check["sha256"],
                    "phash": check["phash"],
                    "validation_status": "VALID",
                    "observation_role": role,
                }

                seen_obs_global.add(obs_id)
                seen_photo_global.add(photo_id)
                seen_sha256_global.add(check["sha256"])
                contributor_counts[user_key] += 1
                valid_by_species.setdefault(sp_code, []).append(rec)
                manifest_rows.append(rec)

                # Periodic flush for interruption resilience
                if len(manifest_rows) % 25 == 0:
                    _write_manifest(manifest_csv, manifest_rows)

        print(
            f"  [DONE] {sp_code:<8} ({role:<10}) -> {len(valid_by_species.get(sp_code, []))}/{target} valid images "
            f"(unique contributors={len(contributor_counts)})"
        )

    _write_manifest(manifest_csv, manifest_rows)
    if failed_rows:
        failed_csv.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(failed_rows).to_csv(failed_csv, index=False, encoding="utf-8")

    # Clean up staging dir
    try:
        staging_dir.rmdir()
    except OSError:
        pass

    final_df = pd.read_csv(manifest_csv, low_memory=False) if manifest_csv.is_file() else pd.DataFrame()
    summary = {
        "total_valid_images": int(len(final_df)),
        "known_images": int((final_df["observation_role"] == "KNOWN").sum()) if not final_df.empty else 0,
        "unfamiliar_images": int((final_df["observation_role"] == "UNFAMILIAR").sum()) if not final_df.empty else 0,
        "duplicate_skips": duplicate_skips,
        "corrupt_images_rejected": corrupt_count,
        "failed_download_attempts": len(failed_rows),
    }
    return final_df, summary


def _write_manifest(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values(
            by=["observation_role", "species_code", "observation_id"]
        ).reset_index(drop=True)
    tmp = path.with_suffix(".csv.tmp")
    df.to_csv(tmp, index=False, encoding="utf-8")
    tmp.replace(path)
