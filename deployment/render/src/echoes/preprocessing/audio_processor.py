"""Configurable audio segmentation, normalization, and log-mel spectrogram pipeline."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from math import gcd
from pathlib import Path
from typing import Any

import numpy as np
from scipy import signal
import soundfile as sf


@dataclass(frozen=True)
class AudioPreprocessConfig:
    """Configuration for reproducible baseline audio preprocessing."""

    mono: bool = True
    sample_rate_hz: int = 32000
    segment_duration_sec: float = 5.0
    segment_overlap_sec: float = 0.0
    pad_short: bool = True
    amplitude_norm: str = "peak"  # "none" | "peak" | "rms"
    target_rms: float = 0.05
    n_fft: int = 1024
    hop_length: int = 320
    n_mels: int = 128
    fmin_hz: float = 50.0
    fmax_hz: float = 14000.0
    silence_rms_threshold: float = 0.002


def _hz_to_mel(hz: np.ndarray) -> np.ndarray:
    return 2595.0 * np.log10(1.0 + hz / 700.0)


def _mel_to_hz(mel: np.ndarray) -> np.ndarray:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def build_mel_filterbank(
    sample_rate_hz: int,
    n_fft: int,
    n_mels: int,
    fmin_hz: float,
    fmax_hz: float | None = None,
) -> np.ndarray:
    """Construct a Slaney-style area-normalized mel filterbank matrix [n_mels, n_fft//2 + 1]."""
    nyquist = sample_rate_hz / 2.0
    fmax = min(nyquist, fmax_hz if fmax_hz is not None else nyquist)
    fmin = max(0.0, fmin_hz)

    mels = np.linspace(_hz_to_mel(np.array([fmin]))[0], _hz_to_mel(np.array([fmax]))[0], n_mels + 2)
    hz_points = _mel_to_hz(mels)
    fft_freqs = np.linspace(0.0, nyquist, n_fft // 2 + 1)

    fb = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float32)
    for m in range(n_mels):
        f_left, f_center, f_right = hz_points[m], hz_points[m + 1], hz_points[m + 2]
        lower_slope = (fft_freqs - f_left) / max(f_center - f_left, 1e-9)
        upper_slope = (f_right - fft_freqs) / max(f_right - f_center, 1e-9)
        weights = np.maximum(0.0, np.minimum(lower_slope, upper_slope))
        enorm = 2.0 / max(f_right - f_left, 1e-9)
        fb[m] = (weights * enorm).astype(np.float32)
    return fb


def load_and_resample_audio(path: Path, target_sr: int, mono: bool = True) -> tuple[np.ndarray, int]:
    """Load an audio file read-only without mutating the source file and resample if needed."""
    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    wave = data.mean(axis=1) if (mono and data.shape[1] > 1) else data[:, 0]
    if sr != target_sr and sr > 0 and wave.size > 0:
        g = gcd(int(sr), int(target_sr))
        up = int(target_sr) // g
        down = int(sr) // g
        wave = signal.resample_poly(wave, up, down).astype(np.float32)
        sr = int(target_sr)
    return wave, int(sr)


def segment_waveform(
    wave: np.ndarray,
    cfg: AudioPreprocessConfig,
) -> list[dict[str, Any]]:
    """Slice waveform into fixed-duration windows with overlap and short-clip padding."""
    seg_len = int(round(cfg.segment_duration_sec * cfg.sample_rate_hz))
    hop_sec = max(0.25, cfg.segment_duration_sec - cfg.segment_overlap_sec)
    hop_len = int(round(hop_sec * cfg.sample_rate_hz))

    segments: list[dict[str, Any]] = []
    n_total = wave.size
    if n_total == 0:
        return segments

    if n_total < seg_len:
        if cfg.pad_short:
            pad_samples = seg_len - n_total
            seg_wave = np.pad(wave, (0, pad_samples), mode="constant")
            padded_sec = round(pad_samples / cfg.sample_rate_hz, 4)
        else:
            seg_wave = wave
            padded_sec = 0.0
        seg_rms = float(np.sqrt(np.mean(np.square(seg_wave, dtype=np.float64))))
        segments.append(
            {
                "segment_index": 0,
                "start_sec": 0.0,
                "end_sec": round(n_total / cfg.sample_rate_hz, 4),
                "padded_sec": padded_sec,
                "segment_rms": round(seg_rms, 6),
                "is_silent_segment": seg_rms < cfg.silence_rms_threshold,
                "waveform": seg_wave,
            }
        )
        return segments

    idx = 0
    start = 0
    while start < n_total:
        end = start + seg_len
        if end <= n_total:
            seg_wave = wave[start:end]
            padded_sec = 0.0
        else:
            if not cfg.pad_short and (n_total - start) < seg_len * 0.5:
                break
            rem = wave[start:n_total]
            pad_samples = seg_len - rem.size
            seg_wave = np.pad(rem, (0, pad_samples), mode="constant") if cfg.pad_short else rem
            padded_sec = round(pad_samples / cfg.sample_rate_hz, 4) if cfg.pad_short else 0.0

        seg_rms = float(np.sqrt(np.mean(np.square(seg_wave, dtype=np.float64))))
        segments.append(
            {
                "segment_index": idx,
                "start_sec": round(start / cfg.sample_rate_hz, 4),
                "end_sec": round(min(end, n_total) / cfg.sample_rate_hz, 4),
                "padded_sec": padded_sec,
                "segment_rms": round(seg_rms, 6),
                "is_silent_segment": seg_rms < cfg.silence_rms_threshold,
                "waveform": seg_wave,
            }
        )
        if end >= n_total:
            break
        start += hop_len
        idx += 1

    return segments


def normalize_waveform(wave: np.ndarray, mode: str = "peak", target_rms: float = 0.05) -> np.ndarray:
    """Apply amplitude normalization to a waveform segment."""
    if wave.size == 0 or mode == "none":
        return wave
    if mode == "peak":
        peak = float(np.max(np.abs(wave)))
        return (wave / peak).astype(np.float32) if peak > 1e-8 else wave
    if mode == "rms":
        rms = float(np.sqrt(np.mean(np.square(wave, dtype=np.float64))))
        if rms > 1e-8:
            return np.clip(wave * (target_rms / rms), -1.0, 1.0).astype(np.float32)
        return wave
    raise ValueError(f"Unsupported amplitude_norm mode: {mode}")


def compute_log_mel_spectrogram(
    wave: np.ndarray,
    cfg: AudioPreprocessConfig,
    mel_fb: np.ndarray | None = None,
) -> np.ndarray:
    """Compute log10-power mel spectrogram [n_mels, n_frames] using scipy STFT."""
    norm_wave = normalize_waveform(wave, mode=cfg.amplitude_norm, target_rms=cfg.target_rms)
    if mel_fb is None:
        mel_fb = build_mel_filterbank(
            cfg.sample_rate_hz, cfg.n_fft, cfg.n_mels, cfg.fmin_hz, cfg.fmax_hz
        )
    noverlap = max(0, cfg.n_fft - cfg.hop_length)
    _, _, zxx = signal.stft(
        norm_wave,
        fs=cfg.sample_rate_hz,
        window="hann",
        nperseg=cfg.n_fft,
        noverlap=noverlap,
        boundary="zeros",
        padded=True,
    )
    power = np.square(np.abs(zxx), dtype=np.float32)
    mel_spec = np.dot(mel_fb, power)
    log_mel = np.log10(np.maximum(mel_spec, 1e-10)).astype(np.float32)
    return log_mel


def build_audio_segments_and_train_stats(
    split_dfs: dict[str, pd.DataFrame],
    audio_qa_df: pd.DataFrame,
    project_root: Path,
    cfg: AudioPreprocessConfig,
    max_stats_recordings: int = 400,
    show_progress: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build weak-label-aware segment manifest across audio splits and fit TRAIN-only mel stats."""
    import pandas as pd
    from tqdm import tqdm

    qa_map = audio_qa_df.set_index("observation_id").to_dict(orient="index")
    mel_fb = build_mel_filterbank(cfg.sample_rate_hz, cfg.n_fft, cfg.n_mels, cfg.fmin_hz, cfg.fmax_hz)

    target_split_keys = ["audio_train", "audio_validation", "audio_test", "unfamiliar_audio_test"]
    segment_rows: list[dict[str, Any]] = []

    # Welford running statistics computed STRICTLY over audio_train segments
    train_count = 0
    train_mean = 0.0
    train_m2 = 0.0
    train_recordings_sampled = 0

    for split_key in target_split_keys:
        df = split_dfs.get(split_key, pd.DataFrame())
        if df.empty:
            continue
        iterator = tqdm(
            df.itertuples(),
            total=len(df),
            desc=f"Audio segments ({split_key})",
            disable=not show_progress,
        )
        for rec in iterator:
            oid = str(rec.observation_id)
            abs_path = project_root / str(rec.local_path)
            meta = qa_map.get(oid, {})
            wave, _ = load_and_resample_audio(abs_path, cfg.sample_rate_hz, mono=cfg.mono)
            segs = segment_waveform(wave, cfg)

            is_train = (split_key == "audio_train")
            include_in_stats = is_train and (train_recordings_sampled < max_stats_recordings)
            if include_in_stats:
                train_recordings_sampled += 1

            for seg in segs:
                seg_id = f"{oid}_seg{seg['segment_index']:03d}"
                if include_in_stats and not seg["is_silent_segment"]:
                    lm = compute_log_mel_spectrogram(seg["waveform"], cfg, mel_fb=mel_fb)
                    vals = lm.ravel().astype(np.float64)
                    n_b = vals.size
                    mean_b = float(vals.mean())
                    m2_b = float(np.sum((vals - mean_b) ** 2))
                    if train_count == 0:
                        train_count = n_b
                        train_mean = mean_b
                        train_m2 = m2_b
                    else:
                        delta = mean_b - train_mean
                        new_count = train_count + n_b
                        train_mean += delta * (n_b / new_count)
                        train_m2 += m2_b + (delta ** 2) * (train_count * n_b / new_count)
                        train_count = new_count

                seg_flags: list[str] = []
                parent_flags = str(meta.get("quality_flags") or "")
                if parent_flags and parent_flags != "CLEAN":
                    seg_flags.append(parent_flags)
                if seg["is_silent_segment"]:
                    seg_flags.append("SILENT_SEGMENT_WEAK_LABEL_UNCERTAIN")
                if seg["padded_sec"] > 0:
                    seg_flags.append("PADDED_SHORT_CLIP")

                segment_rows.append(
                    {
                        "segment_id": seg_id,
                        "parent_observation_id": oid,
                        "species_code": rec.species_code,
                        "secondary_labels": meta.get("secondary_labels", ""),
                        "dataset_split": rec.split_status,
                        "manifest_name": split_key,
                        "local_path": rec.local_path,
                        "start_time_sec": seg["start_sec"],
                        "end_time_sec": seg["end_sec"],
                        "padded_sec": seg["padded_sec"],
                        "segment_rms": seg["segment_rms"],
                        "is_silent_segment": seg["is_silent_segment"],
                        "weak_label_caveat": "recording_level_label_may_not_span_all_segments",
                        "quality_flags": ";".join(seg_flags) if seg_flags else "CLEAN",
                    }
                )

    seg_df = pd.DataFrame(segment_rows)
    train_std = float(np.sqrt(train_m2 / max(1, train_count - 1))) if train_count > 1 else 1.0
    stats = {
        "config": asdict(cfg),
        "fit_split": "TRAIN_ONLY",
        "train_recordings_sampled": train_recordings_sampled,
        "train_mel_elements": int(train_count),
        "log_mel_mean": round(float(train_mean), 6),
        "log_mel_std": round(float(train_std), 6),
        "segment_counts_by_manifest": (
            seg_df["manifest_name"].value_counts().to_dict() if not seg_df.empty else {}
        ),
        "silent_segments_count": int(seg_df["is_silent_segment"].sum()) if not seg_df.empty else 0,
    }
    return seg_df, stats
