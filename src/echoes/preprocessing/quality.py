"""Reusable audio and image quality assessment modules for ECHOES Phase 3D."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import imagehash
import numpy as np
from PIL import Image, ImageOps
from scipy import ndimage, signal
import soundfile as sf

# Documented quality thresholds (used strictly for flagging, never silent discarding)
AUDIO_THRESHOLDS = {
    "empty_rms_max": 1e-4,
    "silence_frame_rms_max": 0.002,
    "high_silence_pct": 50.0,
    "clipping_abs_min": 0.99,
    "clipping_pct_flag": 0.1,
    "short_duration_sec": 5.0,
    "very_short_duration_sec": 2.0,
}

IMAGE_THRESHOLDS = {
    "low_res_min_dim_px": 256,
    "low_light_mean_luminance": 45.0,
    "overexposed_mean_luminance": 225.0,
    "low_contrast_std": 20.0,
    "blurry_laplacian_var": 100.0,
    "extreme_blur_laplacian_var": 30.0,
    "laplacian_eval_max_dim": 512,
}


def compute_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest using bounded chunk streaming."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1 << 16):
            digest.update(chunk)
    return digest.hexdigest()


def _compute_audio_spectral_stats(mono: np.ndarray, sr: int) -> dict[str, Any]:
    """Compute spectral centroid, bandwidth, flatness, and a 16-bin acoustic fingerprint."""
    if mono.size == 0 or sr <= 0:
        return {
            "spectral_centroid_hz": 0.0,
            "spectral_bandwidth_hz": 0.0,
            "spectral_flatness_mean": 0.0,
            "acoustic_fingerprint": [0.0] * 16,
        }

    # For very long soundscapes (>60s), sample evenly spaced windows so PSD stays fast
    max_samples = sr * 60
    if mono.size > max_samples:
        step = max(1, mono.size // max_samples)
        work = mono[::step]
        eff_sr = max(1, int(round(sr / step)))
    else:
        work = mono
        eff_sr = sr

    nperseg = min(2048, work.size)
    if nperseg < 16:
        return {
            "spectral_centroid_hz": 0.0,
            "spectral_bandwidth_hz": 0.0,
            "spectral_flatness_mean": 0.0,
            "acoustic_fingerprint": [0.0] * 16,
        }

    freqs, psd = signal.welch(work, fs=eff_sr, nperseg=nperseg)
    psd = np.maximum(psd, 1e-18)
    psd_sum = float(psd.sum())
    if psd_sum <= 1e-15:
        return {
            "spectral_centroid_hz": 0.0,
            "spectral_bandwidth_hz": 0.0,
            "spectral_flatness_mean": 0.0,
            "acoustic_fingerprint": [0.0] * 16,
        }

    weights = psd / psd_sum
    centroid = float(np.sum(freqs * weights))
    bandwidth = float(np.sqrt(np.sum(((freqs - centroid) ** 2) * weights)))

    # Geometric mean / arithmetic mean spectral flatness
    geo_mean = float(np.exp(np.mean(np.log(psd))))
    arith_mean = float(np.mean(psd))
    flatness = float(np.clip(geo_mean / max(arith_mean, 1e-18), 0.0, 1.0))

    # 16-bin log-normalized spectral energy vector for near-duplicate audio comparison
    bins = np.array_split(psd, 16)
    fp = np.array([float(np.log1p(b.mean() * 1e6)) for b in bins], dtype=np.float64)
    norm = float(np.linalg.norm(fp))
    if norm > 1e-12:
        fp = fp / norm
    fp_list = [round(float(v), 5) for v in fp]

    return {
        "spectral_centroid_hz": round(centroid, 2),
        "spectral_bandwidth_hz": round(bandwidth, 2),
        "spectral_flatness_mean": round(flatness, 5),
        "acoustic_fingerprint": fp_list,
    }


def assess_audio_file(path: Path, compute_checksum: bool = False) -> dict[str, Any]:
    """Measure real waveform and spectral quality indicators for one audio file."""
    if not path.is_file():
        return {
            "decoding_status": "MISSING_FILE",
            "duration_sec": 0.0,
            "sample_rate": 0,
            "channels": 0,
            "rms_energy": 0.0,
            "peak_amplitude": 0.0,
            "silence_pct": 100.0,
            "clipping_pct": 0.0,
            "spectral_centroid_hz": 0.0,
            "spectral_bandwidth_hz": 0.0,
            "spectral_flatness_mean": 0.0,
            "acoustic_fingerprint_json": json.dumps([0.0] * 16),
            "sha256": "",
            "quality_flags": ["IS_CORRUPTED", "MISSING_FILE"],
        }

    try:
        data, sr = sf.read(str(path), dtype="float32", always_2d=True)
        n_samples, channels = data.shape
        duration_sec = float(n_samples / sr) if sr > 0 else 0.0
        mono = data.mean(axis=1) if channels > 1 else data[:, 0]

        if mono.size == 0 or duration_sec <= 0.0 or sr <= 0:
            raise ValueError("Empty audio buffer or non-positive duration/sample rate")

        rms = float(np.sqrt(np.mean(np.square(mono, dtype=np.float64))))
        peak = float(np.max(np.abs(mono)))
        clipping_pct = float(100.0 * np.mean(np.abs(mono) >= AUDIO_THRESHOLDS["clipping_abs_min"]))

        # Frame-wise silence percentage (50 ms frames)
        frame_len = max(1, int(0.05 * sr))
        usable = (mono.size // frame_len) * frame_len
        if usable >= frame_len:
            frames = mono[:usable].reshape(-1, frame_len)
            frame_rms = np.sqrt(np.mean(np.square(frames, dtype=np.float64), axis=1))
            silence_pct = float(100.0 * np.mean(frame_rms < AUDIO_THRESHOLDS["silence_frame_rms_max"]))
        else:
            silence_pct = 100.0 if rms < AUDIO_THRESHOLDS["silence_frame_rms_max"] else 0.0

        spec = _compute_audio_spectral_stats(mono, sr)

        flags: list[str] = []
        if rms < AUDIO_THRESHOLDS["empty_rms_max"] or silence_pct >= 99.5:
            flags.append("IS_EMPTY_OR_NEAR_SILENT")
        elif silence_pct >= AUDIO_THRESHOLDS["high_silence_pct"]:
            flags.append("HIGH_SILENCE_GT_50PCT")
        if clipping_pct >= AUDIO_THRESHOLDS["clipping_pct_flag"]:
            flags.append("CLIPPING_DETECTED")
        if duration_sec < AUDIO_THRESHOLDS["very_short_duration_sec"]:
            flags.append("VERY_SHORT_LT_2S")
        elif duration_sec < AUDIO_THRESHOLDS["short_duration_sec"]:
            flags.append("SHORT_DURATION_LT_5S")

        sha = compute_sha256(path) if compute_checksum else ""
        return {
            "decoding_status": "OK",
            "duration_sec": round(duration_sec, 4),
            "sample_rate": int(sr),
            "channels": int(channels),
            "rms_energy": round(rms, 6),
            "peak_amplitude": round(peak, 6),
            "silence_pct": round(silence_pct, 2),
            "clipping_pct": round(clipping_pct, 4),
            "spectral_centroid_hz": spec["spectral_centroid_hz"],
            "spectral_bandwidth_hz": spec["spectral_bandwidth_hz"],
            "spectral_flatness_mean": spec["spectral_flatness_mean"],
            "acoustic_fingerprint_json": json.dumps(spec["acoustic_fingerprint"]),
            "sha256": sha,
            "quality_flags": flags,
        }
    except Exception as exc:
        return {
            "decoding_status": f"DECODE_ERROR:{exc}",
            "duration_sec": 0.0,
            "sample_rate": 0,
            "channels": 0,
            "rms_energy": 0.0,
            "peak_amplitude": 0.0,
            "silence_pct": 100.0,
            "clipping_pct": 0.0,
            "spectral_centroid_hz": 0.0,
            "spectral_bandwidth_hz": 0.0,
            "spectral_flatness_mean": 0.0,
            "acoustic_fingerprint_json": json.dumps([0.0] * 16),
            "sha256": compute_sha256(path) if compute_checksum and path.is_file() else "",
            "quality_flags": ["IS_CORRUPTED"],
        }


def assess_image_file(path: Path, compute_checksum: bool = False) -> dict[str, Any]:
    """Measure real visual dimensions, EXIF-corrected orientation, brightness, contrast, blur, and pHash."""
    if not path.is_file():
        return {
            "decoding_status": "MISSING_FILE",
            "width": 0,
            "height": 0,
            "aspect_ratio": 0.0,
            "resolution_px": 0,
            "brightness_mean": 0.0,
            "contrast_std": 0.0,
            "blur_laplacian_var": 0.0,
            "phash": "",
            "sha256": "",
            "quality_flags": ["IS_CORRUPTED", "MISSING_FILE"],
        }

    try:
        with Image.open(path) as im_raw:
            im_exif = ImageOps.exif_transpose(im_raw)
            rgb = im_exif.convert("RGB")
            width, height = rgb.size
            if width <= 0 or height <= 0:
                raise ValueError("Non-positive image dimensions")

            gray = rgb.convert("L")
            gray_arr = np.asarray(gray, dtype=np.float32)
            brightness = float(gray_arr.mean())
            contrast = float(gray_arr.std())

            # Standardized aspect-preserving resize (max_dim=512) for fair cross-sensor blur metric
            max_dim = IMAGE_THRESHOLDS["laplacian_eval_max_dim"]
            if max(width, height) > max_dim:
                scale = max_dim / max(width, height)
                new_size = (max(8, int(round(width * scale))), max(8, int(round(height * scale))))
                gray_eval = np.asarray(gray.resize(new_size, Image.Resampling.LANCZOS), dtype=np.float64)
            else:
                gray_eval = gray_arr.astype(np.float64)

            lap = ndimage.laplace(gray_eval)
            blur_var = float(np.var(lap))
            ph = str(imagehash.phash(rgb))

        flags: list[str] = []
        if min(width, height) < IMAGE_THRESHOLDS["low_res_min_dim_px"]:
            flags.append("LOW_RESOLUTION_LT_256PX")
        if brightness < IMAGE_THRESHOLDS["low_light_mean_luminance"]:
            flags.append("LOW_LIGHT_LT_45")
        elif brightness > IMAGE_THRESHOLDS["overexposed_mean_luminance"]:
            flags.append("OVEREXPOSED_GT_225")
        if contrast < IMAGE_THRESHOLDS["low_contrast_std"]:
            flags.append("LOW_CONTRAST_STD_LT_20")
        if blur_var < IMAGE_THRESHOLDS["extreme_blur_laplacian_var"]:
            flags.append("EXTREME_BLUR_LT_30")
        elif blur_var < IMAGE_THRESHOLDS["blurry_laplacian_var"]:
            flags.append("BLURRY_LAPLACIAN_LT_100")

        sha = compute_sha256(path) if compute_checksum else ""
        return {
            "decoding_status": "OK",
            "width": int(width),
            "height": int(height),
            "aspect_ratio": round(float(width) / float(height), 4),
            "resolution_px": int(width * height),
            "brightness_mean": round(brightness, 2),
            "contrast_std": round(contrast, 2),
            "blur_laplacian_var": round(blur_var, 2),
            "phash": ph,
            "sha256": sha,
            "quality_flags": flags,
        }
    except Exception as exc:
        return {
            "decoding_status": f"DECODE_ERROR:{exc}",
            "width": 0,
            "height": 0,
            "aspect_ratio": 0.0,
            "resolution_px": 0,
            "brightness_mean": 0.0,
            "contrast_std": 0.0,
            "blur_laplacian_var": 0.0,
            "phash": "",
            "sha256": compute_sha256(path) if compute_checksum and path.is_file() else "",
            "quality_flags": ["IS_CORRUPTED"],
        }


def assess_audio_corpus(
    registry_df: pd.DataFrame,
    project_root: Path,
    audio_manifest_df: pd.DataFrame | None = None,
    show_progress: bool = True,
) -> pd.DataFrame:
    """Run audio quality inspection across all registered audio observations."""
    import pandas as pd
    from tqdm import tqdm

    aud_df = registry_df[registry_df["modality"] == "audio"].copy()
    sec_map: dict[str, str] = {}
    url_map: dict[str, str] = {}
    if audio_manifest_df is not None and not audio_manifest_df.empty:
        for _, row in audio_manifest_df.iterrows():
            key = f"aud_{row.get('primary_label')}_{row.get('source_identifier')}"
            sec_map[key] = str(row.get("secondary_label_list") or "") if pd.notna(row.get("secondary_label_list")) else ""
            url_map[key] = str(row.get("recording_url") or "") if pd.notna(row.get("recording_url")) else ""

    rows: list[dict[str, Any]] = []
    iterator = tqdm(aud_df.itertuples(), total=len(aud_df), desc="Audio quality assessment", disable=not show_progress)
    for rec in iterator:
        abs_path = project_root / str(rec.local_path)
        sha_existing = str(rec.sha256 or "").strip() if pd.notna(rec.sha256) else ""
        metrics = assess_audio_file(abs_path, compute_checksum=(not sha_existing))
        if sha_existing:
            metrics["sha256"] = sha_existing

        flags = list(metrics["quality_flags"])
        if pd.isna(rec.latitude) or pd.isna(rec.longitude):
            flags.append("MISSING_COORDINATES")
        if rec.dataset_source == "BirdCLEF-2024" and pd.isna(rec.quality_rating):
            flags.append("MISSING_QUALITY_RATING")
        if rec.observation_role == "QUARANTINED":
            flags.append("SECONDARY_UNFAMILIAR_QUARANTINE")

        obs_id = str(rec.observation_id)
        rows.append(
            {
                "observation_id": obs_id,
                "dataset_source": rec.dataset_source,
                "dataset_purpose": rec.dataset_purpose,
                "observation_role": rec.observation_role,
                "species_code": rec.species_code if pd.notna(rec.species_code) else None,
                "secondary_labels": sec_map.get(obs_id, ""),
                "recording_url": url_map.get(obs_id, ""),
                "source_identifier": rec.source_identifier if pd.notna(rec.source_identifier) else "",
                "source_group_id": rec.source_group_id if pd.notna(rec.source_group_id) else "",
                "contributor": rec.contributor if pd.notna(rec.contributor) else "",
                "local_path": rec.local_path,
                "file_size_bytes": int(rec.file_size_bytes) if pd.notna(rec.file_size_bytes) else 0,
                "quality_rating": float(rec.quality_rating) if pd.notna(rec.quality_rating) else None,
                "decoding_status": metrics["decoding_status"],
                "duration_sec": metrics["duration_sec"],
                "sample_rate": metrics["sample_rate"],
                "channels": metrics["channels"],
                "rms_energy": metrics["rms_energy"],
                "peak_amplitude": metrics["peak_amplitude"],
                "silence_pct": metrics["silence_pct"],
                "clipping_pct": metrics["clipping_pct"],
                "spectral_centroid_hz": metrics["spectral_centroid_hz"],
                "spectral_bandwidth_hz": metrics["spectral_bandwidth_hz"],
                "spectral_flatness_mean": metrics["spectral_flatness_mean"],
                "acoustic_fingerprint_json": metrics["acoustic_fingerprint_json"],
                "sha256": metrics["sha256"],
                "quality_flags": ";".join(flags) if flags else "CLEAN",
            }
        )
    return pd.DataFrame(rows)


def assess_image_corpus(
    registry_df: pd.DataFrame,
    project_root: Path,
    image_manifest_df: pd.DataFrame | None = None,
    show_progress: bool = True,
) -> pd.DataFrame:
    """Run visual quality inspection across all registered image observations."""
    import pandas as pd
    from tqdm import tqdm

    img_df = registry_df[registry_df["modality"] == "image"].copy()
    contrib_id_map: dict[str, str] = {}
    obs_url_map: dict[str, str] = {}
    obscured_map: dict[str, bool] = {}
    if image_manifest_df is not None and not image_manifest_df.empty:
        for _, row in image_manifest_df.iterrows():
            key = f"img_{row.get('species_code')}_{row.get('observation_id')}_{row.get('photo_id')}"
            cid = row.get("contributor_id")
            contrib_id_map[key] = str(int(cid)) if pd.notna(cid) else ""
            obs_url_map[key] = str(row.get("observation_url") or "") if pd.notna(row.get("observation_url")) else ""
            obscured_map[key] = bool(row.get("coordinates_obscured", False))

    rows: list[dict[str, Any]] = []
    iterator = tqdm(img_df.itertuples(), total=len(img_df), desc="Image quality assessment", disable=not show_progress)
    for rec in iterator:
        abs_path = project_root / str(rec.local_path)
        sha_existing = str(rec.sha256 or "").strip() if pd.notna(rec.sha256) else ""
        metrics = assess_image_file(abs_path, compute_checksum=(not sha_existing))
        if sha_existing:
            metrics["sha256"] = sha_existing

        obs_id = str(rec.observation_id)
        flags = list(metrics["quality_flags"])
        if pd.isna(rec.latitude) or pd.isna(rec.longitude):
            flags.append("MISSING_COORDINATES")
        if obscured_map.get(obs_id, False):
            flags.append("COORDINATES_OBSCURED")
        if rec.observation_role in {"LOW_LIGHT_OR_IR", "PARTIAL_OR_DIFFICULT", "EMPTY_FRAME"}:
            flags.append(f"CAMERA_BUCKET_{rec.observation_role}")

        rows.append(
            {
                "observation_id": obs_id,
                "dataset_source": rec.dataset_source,
                "dataset_purpose": rec.dataset_purpose,
                "observation_role": rec.observation_role,
                "species_code": rec.species_code if pd.notna(rec.species_code) else None,
                "source_identifier": rec.source_identifier if pd.notna(rec.source_identifier) else "",
                "source_group_id": rec.source_group_id if pd.notna(rec.source_group_id) else "",
                "contributor": rec.contributor if pd.notna(rec.contributor) else "",
                "contributor_id": contrib_id_map.get(obs_id, ""),
                "observation_url": obs_url_map.get(obs_id, ""),
                "local_path": rec.local_path,
                "file_size_bytes": int(rec.file_size_bytes) if pd.notna(rec.file_size_bytes) else 0,
                "decoding_status": metrics["decoding_status"],
                "width": metrics["width"],
                "height": metrics["height"],
                "aspect_ratio": metrics["aspect_ratio"],
                "resolution_px": metrics["resolution_px"],
                "brightness_mean": metrics["brightness_mean"],
                "contrast_std": metrics["contrast_std"],
                "blur_laplacian_var": metrics["blur_laplacian_var"],
                "phash": metrics["phash"],
                "sha256": metrics["sha256"],
                "quality_flags": ";".join(flags) if flags else "CLEAN",
            }
        )
    return pd.DataFrame(rows)
