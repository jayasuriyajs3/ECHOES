"""Strict upload & coordinate validation with automatic temporary file cleanup."""

from __future__ import annotations

from pathlib import Path
import tempfile
import uuid

from fastapi import HTTPException, UploadFile
from PIL import Image, ImageOps
import soundfile as sf

from backend.app.config import BackendSettings

ALLOWED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
ALLOWED_AUDIO_EXTENSIONS = {".wav", ".ogg", ".mp3"}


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
) -> Path:
    """Stream upload to temporary path and verify format, size, and decoded dimensions."""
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

    tmp_path = tmp_dir / f"{uuid.uuid4().hex}{ext}"
    tmp_path.write_bytes(raw)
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
    except HTTPException:
        tmp_path.unlink(missing_ok=True)
        raise
    except Exception as exc:
        tmp_path.unlink(missing_ok=True)
        raise HTTPException(status_code=422, detail=f"Invalid or corrupted image file: {exc}") from exc

    return tmp_path


async def save_and_validate_audio_upload(
    upload: UploadFile,
    settings: BackendSettings,
    tmp_dir: Path,
) -> Path:
    """Stream upload to temporary path and verify format, size, decoding & duration."""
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

    tmp_path = tmp_dir / f"{uuid.uuid4().hex}{ext}"
    tmp_path.write_bytes(raw)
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

    return tmp_path


def make_request_temp_dir() -> tempfile.TemporaryDirectory[str]:
    return tempfile.TemporaryDirectory(prefix="echoes_upload_")
