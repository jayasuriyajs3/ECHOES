# ECHOES Backend — Frontend Integration & API Contract

**API Version:** `1.0.0`  
**Local Base URL:** `http://127.0.0.1:7860`  
**Swagger UI:** `http://127.0.0.1:7860/docs`  
**ReDoc:** `http://127.0.0.1:7860/redoc`  
**OpenAPI Spec:** [docs/openapi.json](file:///d:/ooty%20hacks/docs/openapi.json) (`/openapi.json`)

---

## 1. Authentication, Sessions & Privacy Isolation
- **Header:** Pass `X-Echoes-Session: <your-session-id>` on every request (and/or rely on the `HttpOnly` `echoes_session_id` cookie issued automatically).
- **Anonymous Isolation:** If no session header/cookie is provided, the backend issues a fresh ephemeral `anon_<uuid>` token and echoes it in the `X-Echoes-Session` response header.
- **Strict Data Isolation:** All observations, dashboard analytics, alerts, unfamiliar clusters, and PDF reports are strictly filtered by `session_id`. Accessing or deleting another session's observation ID returns `404`.
- **No Retained Raw Media:** Uploaded images and audio files are decoded inside ephemeral per-request temporary directories and deleted immediately after inference completes.
- **CORS:** Controlled by `ECHOES_CORS_ORIGINS` (defaults to `http://localhost:5173`, `http://127.0.0.1:5173`, `http://localhost:3000`, `http://127.0.0.1:3000`).

---

## 2. Standard JSON Envelopes

### Success Envelope (`ApiResponse<T>`)
```json
{
  "success": true,
  "request_id": "req_1fa95dbce089",
  "timestamp": "2026-12-24T05:32:32.981757+00:00",
  "session_id": "live-http-verify-session",
  "data": {}
}
```

### Error Envelope (`ErrorResponse`)
Returned on `400`, `404`, `413`, `415`, `422`, `429`, `500`, `503`:
```json
{
  "success": false,
  "request_id": "req_778e4e31994d",
  "timestamp": "2026-12-24T05:32:39.209888+00:00",
  "error": {
    "code": "HTTP_422",
    "message": "At least one media upload ('image' or 'audio') is required for investigation.",
    "details": null
  }
}
```

---

## 3. Supported Upload Formats & Validation Rules
| Parameter / Media | Allowed Formats | Limits & Validation |
|---|---|---|
| `image` | `.jpg`, `.jpeg`, `.png` | `<= 25 MB` (`ECHOES_MAX_UPLOAD_MB`), Pillow-decodable, dimensions `16 px` – `12000 px` |
| `audio` | `.wav`, `.ogg`, `.mp3` | `<= 25 MB`, `soundfile`-decodable, duration `> 0s` and `<= 600s` (`ECHOES_MAX_AUDIO_SEC`) |
| `latitude` / `longitude` | Decimal degrees (`float`) | Must be supplied together (paired); `-90 <= lat <= 90`, `-180 <= lon <= 180` |
| `observation_timestamp` | Optional ISO-8601 string | Parsed for seasonal month (`1–12`) in ecological lookup |
| `location_name`, `user_notes` | Optional plain text | Stored strictly in the owning session's SQLite observation record |

---

## 4. Endpoint Reference

| Endpoint | Method | Purpose | Auth / Session |
|---|---|---|---|
| `/api/health` | `GET` | Liveness check (`status`, `version`, `torch_version`) | Public |
| `/api/ready` | `GET` | Readiness check (DB, 14 SHA-256 artifacts, preloaded models) | Public |
| `/api/model-info` | `GET` | Model checkpoints, temperatures, thresholds & explainer mode | Session optional |
| `/api/species` | `GET` | 10 known Western Ghats/Nilgiris bird classes & open-set taxonomy | Session optional |
| `/api/predict/image` | `POST` | Stateless image prediction + open-set classification | Session + Rate-limited |
| `/api/predict/audio` | `POST` | Stateless audio MIL prediction + open-set/noise classification | Session + Rate-limited |
| `/api/investigate` | `POST` | Full multimodal investigation, fusion, ecology, DB save & alert/cluster update | Session + Rate-limited |
| `/api/observations` | `GET` | Paginated, filtered, sorted observation list (`limit`, `offset`, `assessment`, `species`, `modality`, `priority`, `sort_by`, `sort_order`) | Session-scoped |
| `/api/observations/{id}` | `GET` | Full investigation detail for one observation ID | Session-scoped |
| `/api/observations/{id}` | `DELETE` | Delete observation (cascades predictions/ecology/alerts & updates clusters) | Session-scoped + Rate-limited |
| `/api/dashboard/summary` | `GET` | Real DB-backed KPI totals, modality split & mean latency (`0` when empty) | Session-scoped |
| `/api/dashboard/species-distribution` | `GET` | Observation counts & mean confidence grouped by `candidate_species` | Session-scoped |
| `/api/dashboard/assessment-distribution` | `GET` | Counts grouped by `KNOWN`, `AMBIGUOUS`, `POTENTIALLY_UNFAMILIAR`, `NOISE`, `INSUFFICIENT_EVIDENCE` | Session-scoped |
| `/api/dashboard/timeline` | `GET` | Daily observation counts broken down by assessment category | Session-scoped |
| `/api/unfamiliar/clusters` | `GET` | Session-scoped cosine clusters of `POTENTIALLY_UNFAMILIAR` detections | Session-scoped |
| `/api/alerts` | `GET` | Session-scoped `HIGH` and `CRITICAL` investigation alerts (`?priority=HIGH\|CRITICAL`) | Session-scoped |
| `/api/reports/{id}` | `GET` | Structured JSON report payload + `download_url` | Session-scoped |
| `/api/reports/{id}/download` | `GET` | Downloadable branded PDF file (`application/pdf`) | Session-scoped |

---

## 5. Observed Request & Response Examples

### `POST /api/investigate` (`multipart/form-data`)
Form fields: `image` (file), `audio` (file), `latitude=11.412`, `longitude=76.695`, `location_name="Coonoor Ridge, Nilgiris"`, `observation_timestamp="2026-04-05T06:45:00Z"`, `user_notes="Live HTTP verification capture"`.

Real observed response (`data` summary):
```json
{
  "success": true,
  "request_id": "req_...",
  "session_id": "live-http-verify-session",
  "data": {
    "observation_id": "obs_8d7f7ecbcbb5",
    "assessment": "AMBIGUOUS",
    "candidate_species": "bladro1",
    "common_name": "Black Drongo",
    "scientific_name": "Dicrurus macrocercus",
    "confidence": 0.4257,
    "uncertainty_entropy": 1.3789,
    "uncertainty_margin": 0.1791,
    "top_three_candidates": {
      "image": [
        { "species_code": "bladro1", "common_name": "Black Drongo", "calibrated_prob": 0.425736 },
        { "species_code": "asikoe2", "common_name": "Asian Koel", "calibrated_prob": 0.246602 },
        { "species_code": "gybpri1", "common_name": "Gray-breasted Prinia", "calibrated_prob": 0.237238 }
      ],
      "audio": [
        { "species_code": "asikoe2", "common_name": "Asian Koel", "calibrated_prob": 0.788318 },
        { "species_code": "whtkin2", "common_name": "White-throated Kingfisher", "calibrated_prob": 0.053451 },
        { "species_code": "houcro1", "common_name": "House Crow", "calibrated_prob": 0.051854 }
      ]
    },
    "evidence_agreement": "IMAGE_VALID_AUDIO_NON_BIOLOGICAL",
    "investigation_priority": "MEDIUM",
    "recommended_next_action": "REQUEST_COMPLEMENTARY_MODALITY_OR_SEGMENT_REVIEW",
    "explanation_source": "deterministic_evidence_engine_v1",
    "processing_time_ms": 333.6,
    "model_and_threshold_provenance": {
      "device": "cpu",
      "image_checkpoint": "models/trained/image_baseline/best_model.pt",
      "audio_checkpoint": "models/trained/audio_baseline/best_model.pt",
      "image_temperature": 1.25628,
      "audio_temperature": 2.33808,
      "unfamiliar_profiles_blocked": true,
      "adaption_ai_connected": false
    }
  }
}
```

### `GET /api/dashboard/summary`
```json
{
  "success": true,
  "session_id": "live-http-verify-session",
  "data": {
    "total_observations": 1,
    "known_observations": 0,
    "potentially_unfamiliar_observations": 0,
    "ambiguous_observations": 1,
    "noise_observations": 0,
    "insufficient_evidence_observations": 0,
    "high_priority_investigations": 0,
    "unfamiliar_clusters_count": 0,
    "recurring_unfamiliar_clusters_count": 0,
    "active_alerts_count": 0,
    "average_inference_time_ms": 333.6,
    "modality_usage": {
      "image_only": 0,
      "audio_only": 0,
      "multimodal": 1
    }
  }
}
```
