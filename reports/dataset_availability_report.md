# Additional Dataset Availability Report (Phase 2)

All external endpoints below were directly verified via HTTP/API inspection during Phase 2 without bulk-downloading media.

## 1. ESC-50 Environmental Noise Dataset
- **Source URL:** https://github.com/karolpiczak/ESC-50
- **Accessibility:** Publicly accessible (`HTTP 200` via GitHub API/web).
- **Format & Size:** 2,000 audio clips (5 s each, single-channel 44.1 kHz OGG/WAV), organized in 5 pre-defined cross-validation folds. Compressed archive ~600 MB (full GitHub repository ~879 MB).
- **Metadata:** `meta/esc50.csv` mapping filename, fold, target (0–49), category, `esc10` boolean, `src_file`, and `take`.
- **Coverage:** 50 semantic classes (40 clips each): Animals, Natural soundscapes & water (rain, wind, thunderstorms, crickets, sea waves, fire), Human non-speech, Domestic, Urban noises (chainsaw, engine, helicopter, siren, train).
- **Licensing:** Dataset compiled under **CC BY-NC 3.0** (`ESC-10` subset under **CC BY 3.0**); per-clip Freesound attributions tracked in metadata.
- **Authentication:** None required.
- **Intended ECHOES Usage:** Train and evaluate environmental `NOISE` detection and construct controlled SNR background-mixing augmentations for training (`datasets/synthetic/`).
- **Overlap & Leakage Warning:** ESC-50 includes `chirping_birds` and `crow` classes under `Animals` / `Natural soundscapes`. These bird-containing classes **must be excluded** from pure non-biological `NOISE` negative pools so bird vocalizations are not mislabeled as noise.

## 2. Western Ghats Annotated Soundscapes (Zenodo 16881041)
- **Source URL:** https://zenodo.org/records/16881041 (DOI: `10.5281/zenodo.16881041`, API: `https://zenodo.org/api/records/16881041`)
- **Accessibility:** Publicly accessible (`HTTP 200`), published `2025-08-15` (Ramesh, Kahl, Joshi, Klinck et al.).
- **Format & Files (Selective Download Supported):**
  - `species.csv` — 5,499 bytes (116 Western Ghats bird species)
  - `recording_location.txt` — 205 bytes (Kodaikanal & Valparai, Tamil Nadu; ~10.3° N, 77.2° E)
  - `annotation.csv` — 1,900,854 bytes (~1.81 MB; 30,324 bounding-box annotations across 1,115 recordings, >79 hours, 48 kHz ARU audio)
  - `description.pdf` — 142,512 bytes (~139 KB)
  - `soundscape_data.zip` — 9,492,839,299 bytes (**~8.84 GiB**)
  - `unlabeled_soundscape_data.zip` — 40,334,255,538 bytes (**~37.56 GiB**)
- **Species Coverage:** 116 Western Ghats bird species including `grewar3`, `mawthr1`, `rewbul`, `whcbar1`, `yebbul3`, `insbab1`, `grtdro1`, `putbab1`, `grejun2`, `nilfly2`, `kerlau2`, `barfly1`, etc.
- **Licensing:** **CC BY 4.0** (`cc-by-4.0`).
- **Authentication:** None required.
- **Intended ECHOES Usage:** Selective download of metadata (`annotation.csv`, `species.csv`, `description.pdf` — ~2 MB) and a bounded subset of labelled soundscapes (from `soundscape_data.zip`) for **overlapping biological signal detection**, real-world soundscape evaluation, and **unlabelled self-supervised pretraining** (only with strict site/species isolation).
- **CRITICAL OVERLAP WARNING:** The Zenodo description explicitly notes: *"Parts of the collection were featured as the hidden test set in the BirdCLEF 2024 competition"*. Therefore, segments from `soundscape_data.zip` must NEVER be mixed into supervised training for any evaluation reporting BirdCLEF-aligned benchmarks, and held-out unfamiliar species must be audited in `annotation.csv` before any soundscape clip enters training or self-supervised learning.

## 3. GBIF Ecological Occurrence Records
- **Source URL:** https://www.gbif.org/ (REST API: `https://api.gbif.org/v1/occurrence/search`)
- **Accessibility:** Publicly accessible (`HTTP 200`; `52,726,637` Indian `Aves` occurrences indexed via `country=IN&classKey=212`).
- **Format & Metadata:** JSON search responses; Darwin Core Archive / CSV / Parquet via async download API. Includes decimal coordinates, coordinate uncertainty, elevation (where recorded), event date/month, state/province, basisOfRecord, and datasetKey.
- **Licensing:** Standardized per-dataset **CC0**, **CC BY**, or **CC BY-NC**.
- **Authentication:** None for lightweight REST search/count queries; **GBIF account username/password (HTTP Basic Auth)** required only for bulk asynchronous `POST /v1/occurrence/download/request` jobs.
- **Intended ECHOES Usage:** Build regional ecological priors (latitude/longitude range, elevation envelopes, seasonal phenology in Western Ghats & Nilgiris) for **Ecological Plausibility Analysis** and `AMBIGUOUS` / `POTENTIALLY_UNFAMILIAR` investigation ranking.
- **Overlap Warning:** GBIF aggregates Research-Grade **iNaturalist** observations and **eBird** checklists. Media or occurrence records fetched from GBIF must be deduplicated by `occurrenceID` / `catalogNumber` / `datasetKey` against iNaturalist data.

## 4. Xeno-canto (Supplementary Audio Only)
- **Source URL:** https://xeno-canto.org/ (API docs: https://xeno-canto.org/explore/api)
- **Accessibility & Authentication Blocker:** Direct HTTP check of legacy v2 endpoint (`https://xeno-canto.org/api/2/recordings?query=cnt:India`) returned **HTTP 404**: `"Xeno-canto API v2 is no longer available. Visit https://xeno-canto.org/explore/api for API v3 documentation."` **Xeno-canto API v3 requires a registered account API key (`XENO_CANTO_API_KEY`)**, which is currently not configured in `.env`.
- **Format & Licensing:** Primarily MP3/WAV recordings with quality ratings (`A`–`E`), recordist, coordinates, vocalisation type, and Creative Commons licenses (mostly `CC BY-NC-SA 4.0` / `CC BY-NC-ND`).
- **Intended ECHOES Usage:** Optional supplementary audio **only** if a selected species (such as a low-count endemic unfamiliar candidate) lacks sufficient clips in BirdCLEF 2024 and an API key is provided.
- **CRITICAL OVERLAP WARNING:** BirdCLEF 2024 `train_metadata.csv` is itself curated from Xeno-canto (`https://www.xeno-canto.org/<id>`, `XC<id>.ogg`). Any supplementary Xeno-canto acquisition must strictly exclude all `XC` IDs already present in BirdCLEF 2024 and group by recordist (`author`).
