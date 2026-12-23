"""Lazy-loading, cached PyTorch audio bag dataset with weak-label MIL handling."""

from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from echoes.preprocessing.audio_processor import (
    AudioPreprocessConfig,
    build_mel_filterbank,
    compute_log_mel_spectrogram,
    load_and_resample_audio,
    segment_waveform,
)

ALLOWED_AUDIO_DEV_SPLITS = frozenset({"TRAIN", "VALIDATION"})


def compute_audio_cache_version(cfg: AudioPreprocessConfig) -> str:
    """Create deterministic version hash for cached unnormalized log-mel spectrograms."""
    payload = json.dumps(asdict(cfg), sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]


def load_audio_normalization_stats(stats_path: Path) -> tuple[float, float, AudioPreprocessConfig]:
    """Load TRAIN-only log-mel mean/std and consistent AudioPreprocessConfig."""
    data = json.loads(Path(stats_path).read_text(encoding="utf-8"))
    if data.get("fit_split") != "TRAIN_ONLY":
        raise ValueError("Refusing audio normalization stats not fit strictly on TRAIN_ONLY!")
    cfg_dict = data.get("config") or {}
    cfg = AudioPreprocessConfig(**cfg_dict)
    mean_val = float(data["log_mel_mean"])
    std_val = max(float(data["log_mel_std"]), 1e-6)
    return mean_val, std_val, cfg


def verify_and_load_shared_class_mapping(
    image_mapping_path: Path,
    audio_output_path: Path | None = None,
) -> dict[str, Any]:
    """Reuse exact species_to_idx mapping from Phase 4A image baseline."""
    mapping = json.loads(Path(image_mapping_path).read_text(encoding="utf-8"))
    if not mapping.get("closed_set_known_only", False) or mapping.get("num_classes") != 10:
        raise ValueError(f"Unexpected class mapping in {image_mapping_path}")
    if audio_output_path is not None:
        audio_output_path.parent.mkdir(parents=True, exist_ok=True)
        audio_output_path.write_text(json.dumps(mapping, indent=2), encoding="utf-8")
    return mapping


def _fix_time_frames(mel: np.ndarray, expected_frames: int = 501) -> np.ndarray:
    """Ensure fixed [n_mels, expected_frames] time dimension cleanly without resampling distortion."""
    n_mels, n_frames = mel.shape
    if n_frames == expected_frames:
        return mel
    if n_frames > expected_frames:
        return mel[:, :expected_frames]
    pad_w = expected_frames - n_frames
    pad_val = float(mel.min()) if mel.size > 0 else -10.0
    return np.pad(mel, ((0, 0), (0, pad_w)), mode="constant", constant_values=pad_val)


class EchoesAudioBagDataset(Dataset):
    """Recording-level Multiple-Instance Learning dataset returning standardized log-mel bags.

    - Each item corresponds to ONE parent recording (no cross-split segment leakage).
    - Excludes silent segments whenever >= 1 non-silent segment exists in the recording;
      falls back to highest-RMS segment if all segments in a recording are silent.
    - Uses versioned float16 disk cache for raw log10-mel spectrograms and applies TRAIN-only
      mean/std normalization exactly once on read.
    """

    def __init__(
        self,
        recording_manifest_or_df: Path | pd.DataFrame,
        segments_manifest_or_df: Path | pd.DataFrame | None,
        project_root: Path,
        species_to_idx: dict[str, int],
        norm_mean: float,
        norm_std: float,
        preprocess_cfg: AudioPreprocessConfig | None = None,
        expected_split: str | None = None,
        allowed_splits: frozenset[str] = ALLOWED_AUDIO_DEV_SPLITS,
        max_segments_per_bag: int | None = 4,
        training_mode: bool = True,
        cache_dir: Path | None = None,
        expected_frames: int = 501,
        seed: int = 42,
    ) -> None:
        if isinstance(recording_manifest_or_df, (str, Path)):
            rec_df = pd.read_csv(recording_manifest_or_df, low_memory=False)
        else:
            rec_df = recording_manifest_or_df.copy()

        if rec_df.empty:
            raise ValueError("Recording manifest is empty")

        if "split_status" in rec_df.columns:
            splits = set(rec_df["split_status"].dropna().astype(str).unique())
            if expected_split is not None and splits != {expected_split}:
                raise ValueError(f"Expected split_status={expected_split!r}, found {sorted(splits)}")
            disallowed = splits - set(allowed_splits)
            if disallowed:
                raise ValueError(f"Disallowed audio splits in dataset: {sorted(disallowed)}")

        if "observation_role" in rec_df.columns:
            roles = set(rec_df["observation_role"].dropna().astype(str).unique())
            if roles & {"QUARANTINED", "UNFAMILIAR", "SOUNDSCAPE"}:
                raise ValueError(f"Disallowed audio observation_role: {sorted(roles)}")

        species_set = set(rec_df["species_code"].dropna().astype(str).unique())
        unknown_sp = species_set - set(species_to_idx.keys())
        if unknown_sp:
            raise ValueError(f"Disallowed/unfamiliar species in audio dataset: {sorted(unknown_sp)}")

        self.rec_df = rec_df.reset_index(drop=True)
        self.project_root = Path(project_root)
        self.species_to_idx = dict(species_to_idx)
        self.norm_mean = float(norm_mean)
        self.norm_std = max(float(norm_std), 1e-6)
        self.cfg = preprocess_cfg or AudioPreprocessConfig()
        self.mel_fb = build_mel_filterbank(
            self.cfg.sample_rate_hz,
            self.cfg.n_fft,
            self.cfg.n_mels,
            self.cfg.fmin_hz,
            self.cfg.fmax_hz,
        )
        self.max_segments_per_bag = max_segments_per_bag
        self.training_mode = bool(training_mode)
        self.expected_frames = int(expected_frames)
        self.rng = random.Random(seed)

        self.cache_version = compute_audio_cache_version(self.cfg)
        self.cache_dir = (
            Path(cache_dir) / f"v_{self.cache_version}"
            if cache_dir is not None
            else None
        )
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

        # Group segments strictly by parent_observation_id; assert no parent-split mismatch
        self.seg_by_parent: dict[str, pd.DataFrame] = {}
        if segments_manifest_or_df is not None:
            seg_df = (
                pd.read_csv(segments_manifest_or_df, low_memory=False)
                if isinstance(segments_manifest_or_df, (str, Path))
                else segments_manifest_or_df.copy()
            )
            parent_ids = set(self.rec_df["observation_id"].astype(str))
            sub_seg = seg_df[seg_df["parent_observation_id"].astype(str).isin(parent_ids)]
            if "dataset_split" in sub_seg.columns and expected_split is not None and not sub_seg.empty:
                bad_seg_splits = set(sub_seg["dataset_split"].astype(str).unique()) - {expected_split}
                if bad_seg_splits:
                    raise ValueError(f"Cross-split segment leakage detected: {sorted(bad_seg_splits)}")
            for pid, grp in sub_seg.groupby("parent_observation_id"):
                self.seg_by_parent[str(pid)] = grp.sort_values("start_time_sec").reset_index(drop=True)

        # Track silent-segment exclusions and fallback counts honestly
        self.usable_segment_indices: list[list[int]] = []
        self.stats_summary = {
            "recordings": int(len(self.rec_df)),
            "total_segments_indexed": 0,
            "usable_non_silent_segments": 0,
            "silent_segments_excluded": 0,
            "all_silent_fallback_recordings": 0,
        }
        for _, r in self.rec_df.iterrows():
            oid = str(r["observation_id"])
            grp = self.seg_by_parent.get(oid)
            if grp is None or grp.empty:
                self.usable_segment_indices.append([0])
                continue
            self.stats_summary["total_segments_indexed"] += int(len(grp))
            non_silent_idxs = [int(i) for i, flag in enumerate(grp["is_silent_segment"]) if not bool(flag)]
            if non_silent_idxs:
                self.usable_segment_indices.append(non_silent_idxs)
                self.stats_summary["usable_non_silent_segments"] += len(non_silent_idxs)
                self.stats_summary["silent_segments_excluded"] += len(grp) - len(non_silent_idxs)
            else:
                # All segments silent -> fallback to single highest-RMS segment
                best_idx = int(np.argmax(grp["segment_rms"].to_numpy(dtype=np.float64)))
                self.usable_segment_indices.append([best_idx])
                self.stats_summary["all_silent_fallback_recordings"] += 1

    def __len__(self) -> int:
        return int(len(self.rec_df))

    def _load_or_compute_raw_mels(self, obs_id: str, rel_path: str) -> tuple[np.ndarray, list[dict[str, Any]]]:
        """Return unnormalized log10-mel array [n_all_segments, n_mels, expected_frames] and segment meta."""
        cache_file = self.cache_dir / f"{obs_id}.npy" if self.cache_dir is not None else None
        meta_file = self.cache_dir / f"{obs_id}_meta.json" if self.cache_dir is not None else None

        if cache_file is not None and cache_file.is_file() and meta_file is not None and meta_file.is_file():
            raw_mels = np.load(cache_file).astype(np.float32)
            seg_meta = json.loads(meta_file.read_text(encoding="utf-8"))
            return raw_mels, seg_meta

        wave, _ = load_and_resample_audio(
            self.project_root / rel_path,
            target_sr=self.cfg.sample_rate_hz,
            mono=self.cfg.mono,
        )
        segs = segment_waveform(wave, self.cfg)
        if not segs:
            segs = [
                {
                    "segment_index": 0,
                    "start_time_sec": 0.0,
                    "end_time_sec": self.cfg.segment_duration_sec,
                    "padded_sec": self.cfg.segment_duration_sec,
                    "segment_rms": 0.0,
                    "is_silent_segment": True,
                    "waveform": np.zeros(int(self.cfg.sample_rate_hz * self.cfg.segment_duration_sec), dtype=np.float32),
                }
            ]

        mels: list[np.ndarray] = []
        seg_meta: list[dict[str, Any]] = []
        for s in segs:
            lm = compute_log_mel_spectrogram(s["waveform"], self.cfg, mel_fb=self.mel_fb)
            lm = _fix_time_frames(lm, self.expected_frames)
            mels.append(lm)
            seg_meta.append(
                {
                    "segment_index": int(s["segment_index"]),
                    "start_time_sec": float(s.get("start_time_sec", s.get("start_sec", 0.0))),
                    "end_time_sec": float(s.get("end_time_sec", s.get("end_sec", 0.0))),
                    "segment_rms": float(s["segment_rms"]),
                    "is_silent_segment": bool(s["is_silent_segment"]),
                }
            )

        stacked = np.stack(mels, axis=0).astype(np.float32)
        if cache_file is not None and meta_file is not None:
            tmp_npy = cache_file.with_name(f"{obs_id}.tmp.npy")
            np.save(tmp_npy, stacked.astype(np.float16))
            tmp_npy.replace(cache_file)
            meta_file.write_text(json.dumps(seg_meta), encoding="utf-8")
        return stacked, seg_meta

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int, str, list[dict[str, Any]]]:
        row = self.rec_df.iloc[index]
        obs_id = str(row["observation_id"])
        rel_path = str(row["local_path"])
        label = int(self.species_to_idx[str(row["species_code"])])

        raw_mels, seg_meta = self._load_or_compute_raw_mels(obs_id, rel_path)
        n_total = raw_mels.shape[0]

        # Candidate non-silent indices aligned to computed segments
        non_silent = [i for i, m in enumerate(seg_meta) if not m["is_silent_segment"]]
        if non_silent:
            pool = non_silent
        else:
            pool = [int(np.argmax([m["segment_rms"] for m in seg_meta]))]

        if self.max_segments_per_bag is not None and len(pool) > self.max_segments_per_bag:
            if self.training_mode:
                # Sample up to K unique informative segments without overrepresenting long files
                chosen = sorted(self.rng.sample(pool, self.max_segments_per_bag))
            else:
                # Deterministic evenly spaced sampling when bounded in eval
                idxs = np.linspace(0, len(pool) - 1, self.max_segments_per_bag, dtype=int)
                chosen = [pool[int(i)] for i in idxs]
        else:
            chosen = pool

        chosen = [c for c in chosen if c < n_total] or [0]
        sel_raw = raw_mels[chosen]
        # Apply TRAIN-only normalization exactly once -> float32 [n_sel, 1, n_mels, n_frames]
        sel_norm = ((sel_raw - self.norm_mean) / self.norm_std).astype(np.float32)
        tensor = torch.from_numpy(sel_norm).unsqueeze(1)
        chosen_meta = [seg_meta[c] for c in chosen]
        return tensor, label, obs_id, chosen_meta


def collate_audio_bags(batch: list[tuple[torch.Tensor, int, str, list[dict[str, Any]]]]) -> dict[str, Any]:
    """Pad variable-length segment bags cleanly and produce boolean bag_mask."""
    bs = len(batch)
    max_k = max(item[0].shape[0] for item in batch)
    _, c, n_mels, n_frames = batch[0][0].shape

    bags = torch.zeros((bs, max_k, c, n_mels, n_frames), dtype=torch.float32)
    mask = torch.zeros((bs, max_k), dtype=torch.bool)
    labels = torch.zeros(bs, dtype=torch.long)
    obs_ids: list[str] = []
    seg_metas: list[list[dict[str, Any]]] = []

    for i, (segs, lbl, oid, smeta) in enumerate(batch):
        k = segs.shape[0]
        bags[i, :k] = segs
        mask[i, :k] = True
        labels[i] = lbl
        obs_ids.append(oid)
        seg_metas.append(smeta)

    return {
        "bags": bags,
        "bag_mask": mask,
        "labels": labels,
        "observation_ids": obs_ids,
        "segment_metas": seg_metas,
    }


def create_audio_dataloader(
    dataset: EchoesAudioBagDataset,
    batch_size: int = 4,
    shuffle: bool = False,
    num_workers: int = 0,
    seed: int = 42,
    pin_memory: bool | None = None,
) -> DataLoader:
    """Create reproducible, Windows-safe MIL bag DataLoader."""
    if pin_memory is None:
        pin_memory = torch.cuda.is_available()
    generator = torch.Generator()
    generator.manual_seed(seed)

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        collate_fn=collate_audio_bags,
        generator=generator if shuffle else None,
        drop_last=False,
    )
