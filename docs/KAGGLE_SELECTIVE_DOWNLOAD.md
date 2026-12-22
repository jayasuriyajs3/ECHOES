# Kaggle Notebook Selective Audio Fallback Guide

When Kaggle's individual file API (`DownloadDataFile`) hits `HTTP 429 Too Many Requests`, use this offline-safe Kaggle Notebook workflow to package **only** the missing BirdCLEF 2024 audio recordings (~300–450 MB) instead of downloading the full 23.43 GB competition archive.

## Step 1 — Export Remaining Audio Manifest Locally
This file is generated automatically by `scripts/download_audio.py`:
- [remaining_audio_files.csv](file:///d:/ooty%20hacks/datasets/metadata/remaining_audio_files.csv)

## Step 2 — Run the Selective Packager Notebook on Kaggle
1. Open [Kaggle Notebooks](https://www.kaggle.com/code) and create a new notebook (or upload [birdclef_selective_download.ipynb](file:///d:/ooty%20hacks/notebooks/birdclef_selective_download.ipynb)).
2. Click **Add Input** → **Competitions** → attach **`birdclef-2024`** (ensure you have accepted the competition rules).
3. *(Recommended)* Upload `datasets/metadata/remaining_audio_files.csv` as a small private dataset (or place it in `/kaggle/working/remaining_audio_files.csv`) and attach it as an input so the notebook packages **only** the unacquired recordings rather than all 1,903 files.
4. Click **Run All**. Verify the summary cell output:
   - Existing files validated & packaged
   - Missing files count (`0` expected)
   - Output archive saved at `/kaggle/working/birdclef_2024_echoes_selective.zip`
5. Download `birdclef_2024_echoes_selective.zip` from the Kaggle Notebook Output panel into `datasets/interim/birdclef_2024_echoes_selective.zip`.

## Step 3 — Import & Validate Locally in ECHOES
Run the safe local importer (rejects unsafe ZIP paths, skips already-valid files, preserves `known/`, `unfamiliar/`, and `quarantine/` directories, validates OGG decoding + SHA-256, updates `audio_download_status.csv`, and rebuilds `dataset_registry.csv`):

```powershell
.\.venv\Scripts\python.exe scripts\extract_audio_from_archive.py --archive datasets\interim\birdclef_2024_echoes_selective.zip
.\.venv\Scripts\python.exe scripts\generate_phase3a_report.py
.\.venv\Scripts\python.exe -m pytest -v
```
