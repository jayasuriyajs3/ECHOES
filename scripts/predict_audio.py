"""Command-line single-recording inference using Phase 4B closed-set EfficientNet-B0 audio MIL."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from echoes.audio.dataset import (  # noqa: E402
    _fix_time_frames,
    load_audio_normalization_stats,
)
from echoes.audio.model import EfficientNetB0AudioMIL  # noqa: E402
from echoes.preprocessing.audio_processor import (  # noqa: E402
    build_mel_filterbank,
    compute_log_mel_spectrogram,
    load_and_resample_audio,
    segment_waveform,
)
from echoes.preprocessing.quality import assess_audio_file  # noqa: E402


def predict_single_audio(
    audio_path: Path,
    model_dir: Path | None = None,
) -> dict:
    """Run closed-set recording-level inference (WAV, OGG, FLAC) over the 10 known bird species."""
    model_dir = model_dir or (PROJECT_ROOT / "models" / "trained" / "audio_baseline")
    mapping = json.loads((model_dir / "class_mapping.json").read_text(encoding="utf-8"))
    idx_to_species = {int(k): v for k, v in mapping["idx_to_species"].items()}
    sp_meta = mapping["species_metadata"]

    norm_mean, norm_std, prep_cfg = load_audio_normalization_stats(
        PROJECT_ROOT / "datasets" / "processed" / "audio_normalization_stats.json"
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(model_dir / "best_model.pt", map_location=device, weights_only=False)
    mcfg = ckpt.get("model_config") or {}

    model = EfficientNetB0AudioMIL(
        num_classes=mapping["num_classes"],
        dropout_rate=float(mcfg.get("dropout_rate", 0.3)),
        pretrained=False,
        mil_pooling=str(mcfg.get("mil_pooling", "topk_mean")),
        topk_fraction=float(mcfg.get("topk_fraction", 0.5)),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    qa = assess_audio_file(audio_path, compute_checksum=False)
    if qa["decoding_status"] != "OK":
        raise RuntimeError(f"Failed to decode audio {audio_path}: {qa['decoding_status']}")

    wave, _ = load_and_resample_audio(audio_path, prep_cfg.sample_rate_hz, mono=prep_cfg.mono)
    segs = segment_waveform(wave, prep_cfg)
    mel_fb = build_mel_filterbank(
        prep_cfg.sample_rate_hz, prep_cfg.n_fft, prep_cfg.n_mels, prep_cfg.fmin_hz, prep_cfg.fmax_hz
    )

    non_silent = [s for s in segs if not s["is_silent_segment"]]
    active_segs = non_silent if non_silent else [max(segs, key=lambda x: x["segment_rms"])]

    mels = []
    for s in active_segs:
        lm = compute_log_mel_spectrogram(s["waveform"], prep_cfg, mel_fb=mel_fb)
        lm = _fix_time_frames(lm, 501)
        mels.append(((lm - norm_mean) / norm_std).astype(np.float32))

    bag = torch.from_numpy(np.stack(mels, axis=0)).unsqueeze(0).unsqueeze(2).to(device)  # [1, K, 1, F, T]

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    rec_prob_t, seg_prob_t, _ = model.predict_recording_probabilities(bag)
    if device.type == "cuda":
        torch.cuda.synchronize()
    infer_ms = (time.perf_counter() - t0) * 1000.0

    rec_probs = rec_prob_t.cpu().numpy()[0]
    seg_probs = seg_prob_t.cpu().numpy()[0]
    order = np.argsort(-rec_probs)

    top3 = [
        {
            "species_code": idx_to_species[int(idx)],
            "common_name": sp_meta[idx_to_species[int(idx)]]["common_name"],
            "scientific_name": sp_meta[idx_to_species[int(idx)]]["scientific_name"],
            "probability": round(float(rec_probs[idx]), 5),
        }
        for idx in order[:3]
    ]
    seg_timeline = [
        {
            "segment_index": int(s["segment_index"]),
            "start_time_sec": float(s["start_sec"]),
            "end_time_sec": float(s["end_sec"]),
            "predicted_species": idx_to_species[int(np.argmax(seg_probs[i]))],
            "top_probability": round(float(np.max(seg_probs[i])), 5),
            "segment_rms": float(s["segment_rms"]),
            "is_silent_segment": bool(s["is_silent_segment"]),
        }
        for i, s in enumerate(active_segs)
    ]

    warnings = list(qa["quality_flags"])
    if not non_silent:
        warnings.append("ALL_SEGMENTS_SILENT_FALLBACK_USED")

    top1 = top3[0]
    return {
        "audio_path": str(audio_path),
        "classifier_scope": "CLOSED_SET_10_KNOWN_SPECIES_AUDIO_BASELINE",
        "notice": (
            "Closed-set audio baseline across the 10 known training bird species only; "
            "unfamiliar species and background noise rejection are deferred to Phase 5 open-set modeling."
        ),
        "predicted_species": top1["species_code"],
        "common_name": top1["common_name"],
        "scientific_name": top1["scientific_name"],
        "confidence_score": top1["probability"],
        "top3_predictions": top3,
        "duration_sec": qa["duration_sec"],
        "total_segments_in_file": len(segs),
        "active_segments_evaluated": len(active_segs),
        "segment_predictions": seg_timeline,
        "audio_quality_warnings": warnings,
        "inference_time_ms": round(infer_ms, 3),
        "device": str(device),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Single-recording closed-set audio inference.")
    parser.add_argument("audio_path", type=Path)
    args = parser.parse_args()
    result = predict_single_audio(args.audio_path)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
