"""Strict upload & coordinate validation with automatic temporary file cleanup."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
import tempfile
import uuid

from fastapi import HTTPException, UploadFile
import imagehash
from PIL import Image, ImageOps
import soundfile as sf

from backend.app.config import BackendSettings

ALLOWED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
ALLOWED_AUDIO_EXTENSIONS = {".wav", ".ogg", ".mp3"}


@dataclass(frozen=True)
class ValidatedUpload:
    path: Path
    sha256: str
    phash: str | None = None


def compute_sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def build_evidence_fingerprint(image_sha256: str | None, audio_sha256: str | None) -> str | None:
    """Create a deterministic SHA-256 evidence fingerprint from modality hashes (filename-independent)."""
    if image_sha256 and audio_sha256:
        payload = f"multimodal|image:{image_sha256}|audio:{audio_sha256}"
    elif image_sha256:
        payload = f"image:{image_sha256}"
    elif audio_sha256:
        payload = f"audio:{audio_sha256}"
    else:
        return None
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def phash_hamming_distance(hash_a: str | None, hash_b: str | None) -> int | None:
    """Return Hamming distance between two 64-bit hex perceptual hashes, or None if invalid."""
    if not hash_a or not hash_b:
        return None
    try:
        return (int(hash_a, 16) ^ int(hash_b, 16)).bit_count()
    except ValueError:
        return None


def validate_coordinates(latitude: float | None, longitude: float | None) -> None:
    """Validate paired decimal coordinates if supplied."""
    if (latitude is None) != (longitude is None):
        raise HTTPException(
            status_code=422,
            detail="Provide both latitude and longitude together, or omit both.",
        )
    if latitude is not None and not (-90.0 <= latitude <= 90.0):
        raise HTTPException(status_code=422, detail=f"Invalid latitude {latitude}; expected [-90, 90].")
    if longitude is not None and not (-180.0 <= longitude <= 180.0):
        raise HTTPException(status_code=422, detail=f"Invalid longitude {longitude}; expected [-180, 180].")


async def save_and_validate_image_upload(
    upload: UploadFile,
    settings: BackendSettings,
    tmp_dir: Path,
) -> ValidatedUpload:
    """Stream upload to temporary path and verify format, size, dimensions, SHA-256, and pHash."""
    filename = Path(upload.filename or "upload.jpg").name
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_IMAGE_EXTENSIONS:
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported image extension {ext!r}. Allowed: {sorted(ALLOWED_IMAGE_EXTENSIONS)}.",
        )

    raw = await upload.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Uploaded image file is empty.")
    if len(raw) > settings.max_upload_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"Image exceeds max upload size ({settings.max_upload_bytes // (1024 * 1024)} MB).",
        )

    digest = compute_sha256_bytes(raw)
    tmp_path = tmp_dir / f"{uuid.uuid4().hex}{ext}"
    tmp_path.write_bytes(raw)
    del raw
    phash_hex: str | None = None
    try:
        with Image.open(tmp_path) as im:
            oriented = ImageOps.exif_transpose(im)
            w, h = oriented.size
            if w < settings.min_image_dim_px or h < settings.min_image_dim_px:
                raise HTTPException(
                    status_code=422,
                    detail=f"Image dimensions ({w}x{h}) below minimum {settings.min_image_dim_px}px.",
                )
            if w > settings.max_image_dim_px or h > settings.max_image_dim_px:
                raise HTTPException(
                    status_code=422,
                    detail=f"Image dimensions ({w}x{h}) exceed maximum {settings.max_image_dim_px}px.",
                )
            phash_hex = str(imagehash.phash(oriented.convert("RGB")))
    except HTTPException:
        tmp_path.unlink(missing_ok=True)
        raise
    except Exception as exc:
        tmp_path.unlink(missing_ok=True)
        raise HTTPException(status_code=422, detail=f"Invalid or corrupted image file: {exc}") from exc

    return ValidatedUpload(path=tmp_path, sha256=digest, phash=phash_hex)


async def save_and_validate_audio_upload(
    upload: UploadFile,
    settings: BackendSettings,
    tmp_dir: Path,
) -> ValidatedUpload:
    """Stream upload to temporary path and verify format, size, decoding, duration, and SHA-256."""
    filename = Path(upload.filename or "upload.wav").name
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_AUDIO_EXTENSIONS:
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported audio extension {ext!r}. Allowed: {sorted(ALLOWED_AUDIO_EXTENSIONS)}.",
        )

    raw = await upload.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Uploaded audio file is empty.")
    if len(raw) > settings.max_upload_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"Audio file exceeds max upload size ({settings.max_upload_bytes // (1024 * 1024)} MB).",
        )

    digest = compute_sha256_bytes(raw)
    tmp_path = tmp_dir / f"{uuid.uuid4().hex}{ext}"
    tmp_path.write_bytes(raw)
    del raw
    try:
        data, sr = sf.read(str(tmp_path), dtype="float32", always_2d=True)
        if data.shape[0] <= 0 or sr <= 0:
            raise ValueError("Audio contains zero frames or invalid sampling rate.")
        dur = float(data.shape[0] / sr)
        if dur > settings.max_audio_duration_sec:
            raise HTTPException(
                status_code=422,
                detail=f"Audio duration ({dur:.1f}s) exceeds maximum allowed ({settings.max_audio_duration_sec:.0f}s).",
            )
    except HTTPException:
        tmp_path.unlink(missing_ok=True)
        raise
    except Exception as exc:
        tmp_path.unlink(missing_ok=True)
        raise HTTPException(status_code=422, detail=f"Invalid or undecodable audio file: {exc}") from exc

    return ValidatedUpload(path=tmp_path, sha256=digest)


def make_request_temp_dir() -> tempfile.TemporaryDirectory[str]:
    return tempfile.TemporaryDirectory(prefix="echoes_upload_")
