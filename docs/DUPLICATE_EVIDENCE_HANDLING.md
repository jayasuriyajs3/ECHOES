# Duplicate Evidence Handling & Clustering Integrity (Phase 13D)

**Platform:** ECHOES — Multimodal Biodiversity Discovery and Investigation Platform

---

## 1. Root Cause & Biological Integrity Risk

Uploading an identical photograph or audio recording twice within the same demonstration session previously inserted two independent `observations` rows, creating a false recurring unfamiliar cluster (`mean_cosine_similarity = 1.0000`) and duplicate `CRITICAL`/`HIGH` alerts. Exact file resubmissions must never inflate species counts, independent observation counts, or unfamiliar cluster sizes.

---

## 2. Cryptographic & Perceptual Identity Layer

Implemented in [validation.py](file:///d:/ooty%20hacks/backend/app/services/validation.py):

1. **SHA-256 Content Hashes (`compute_sha256_bytes`):** Computed directly from uploaded raw bytes (filename-independent) separately for image and audio uploads.
2. **Deterministic Evidence Fingerprint (`build_evidence_fingerprint`):**
   - Image-only: `img:<image_sha256>`
   - Audio-only: `aud:<audio_sha256>`
   - Multimodal: `mm:<image_sha256>:<audio_sha256>`
3. **Perceptual Hashing (`ImageHash` average/phash):** Stored in `image_phash` and checked across the current session via Hamming distance (`phash_hamming_distance <= 8`) to surface a non-blocking **near-duplicate warning** for re-compressed or resized copies without falsely merging distinct photographs of similar birds.
4. **Cross-Modality Independence:** Submitting an already-seen image paired with a **new** audio recording produces a distinct multimodal fingerprint (`mm:<old_img>:<new_aud>`), preserves independent evidence (`duplication_status = "partial_media_reuse"`), and records `reused_modalities` provenance cleanly.

---

## 3. Session Isolation & Concurrency-Safe Database Schema

Implemented in [models.py](file:///d:/ooty%20hacks/backend/app/db/models.py) and [database.py](file:///d:/ooty%20hacks/backend/app/db/database.py):

- Added 8 backward-compatible nullable/defaulted columns on `observations`:
  - `image_sha256` (`VARCHAR(64)`, indexed)
  - `audio_sha256` (`VARCHAR(64)`, indexed)
  - `image_phash` (`VARCHAR(32)`)
  - `evidence_fingerprint` (`VARCHAR(64)`, indexed)
  - `is_duplicate` (`BOOLEAN NOT NULL DEFAULT false`)
  - `duplicate_of_observation_id` (`VARCHAR(64)`)
  - `duplication_status` (`VARCHAR(32) NOT NULL DEFAULT 'unverified'`)
  - `is_independent_evidence` (`BOOLEAN NOT NULL DEFAULT true`, indexed)
- Added partial unique index `ix_obs_session_unique_fingerprint` on `(session_id, evidence_fingerprint)` filtered to `is_independent_evidence = true AND evidence_fingerprint IS NOT NULL`.
- All lookups filter strictly by `session_id`; sessions cannot detect or access files uploaded by other sessions.
- Simultaneous race submissions of identical bytes hit `IntegrityError` cleanly in [inference.py](file:///d:/ooty%20hacks/backend/app/routers/inference.py), rolling back and returning the existing canonical record.

---

## 4. Non-Destructive Schema Migration & Backwards Compatibility

`_apply_non_destructive_migrations()` executes safely during `DatabaseManager.init_db()` using `sqlalchemy.inspect`:
- Inspects existing columns on `observations` and issues `ALTER TABLE observations ADD COLUMN ...` only for missing columns on both SQLite and Neon PostgreSQL.
- Historical rows created prior to Phase 13D remain intact with `duplication_status = "unverified"`, `is_duplicate = false`, and `is_independent_evidence = true`.
- Unfamiliar clustering (`recompute_session_unfamiliar_clusters` in [repository.py](file:///d:/ooty%20hacks/backend/app/db/repository.py)) filters to `is_independent_evidence == True` and additionally deduplicates identical modality SHA-256 hashes before computing cosine clusters.

---

## 5. User Experience

- **Default Duplicate Submission:** Returns the prior observation cleanly with `duplicate_detected: true` without running redundant heavy model inference or adding duplicate DB rows. The frontend ([InvestigatePage.tsx](file:///d:/ooty%20hacks/frontend/src/pages/InvestigatePage.tsx)) displays a clear banner offering **View Previous Investigation**, **Download Existing Report**, or **Cancel**.
- **Explicit Revision Recording (`allow_duplicate_record=true`):** Can link updated metadata to `duplicate_of_observation_id` while keeping `is_duplicate = true`, `is_independent_evidence = false`, zero alert duplication, and zero cluster inflation.
