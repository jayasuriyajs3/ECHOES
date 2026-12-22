# ECHOES — Adaption AI Integration Plan (Phase 2 Verified Spec)

## 1. Platform Verification Summary

Based on official documentation verified at `https://docs.adaptionlabs.ai/` (Phase 2, zero credits consumed, no undocumented endpoints assumed):

- **Python SDK & Auth:** `pip install adaption`, authenticated via `ADAPTION_API_KEY`.
- **Supported Input Formats:** `.csv`, `.json`, `.jsonl`, `.parquet`, plus document extraction (`.pdf`, `.docx`, `.pptx`, `.xlsx`, `.html`, `.txt`, `.zip`), Hugging Face URLs, and Kaggle dataset URLs.
- **Column Roles (`Adaptive Data`):** `prompt`, `completion`, `context` (supports multiple context columns, **including images**), and `chat`.
- **Verified Platform Scope & Critical Limitation:**
  - Official docs explicitly state: *"Adaptive Data does not currently support non-text tabular data such as financial time series."*
  - **AutoScientist** (`client.autoscientist`) automates SFT and DPO fine-tuning (LoRA or full) across open-weight LLM/VLM backbones (e.g., Gemma 3 4B, Gemma 4 31B, Llama 3.3 70B, Llama 4 Scout, Mistral 7B, Mixtral 8x7B, Qwen/etc.), requiring a **minimum of 1,000 training rows** per run.
  - **Implication for ECHOES:** Adaption AI is **not** a raw `.ogg`/spectrogram acoustic CNN trainer. Attempting to force raw audio waveforms directly into Adaptive Data would misalign with its verified capabilities. Instead, Adaption AI integrates meaningfully across **multimodal ecological reasoning, dataset curation/quality auditing, synthetic edge-case ecological/conflict scenario generation, AutoScientist evidence-fusion/explanation fine-tuning, and data quality evaluation**.

## 2. Capability-by-Capability Integration Plan

| Adaption Feature | Platform Support Verified | Intended Input (`datasets/adaption/input/`) | Expected Output (`datasets/adaption/output/`) | Role in ECHOES | Evaluation Method | Limitations |
|---|---|---|---|---|---|---|
| **Improve Data Quality** (`datasets.adapt`) | **Yes** (`docs.adaptionlabs.ai/adaptive-data/evaluate-dataset-quality/`) | Structured multimodal observation summaries + ecological metadata + acoustic/vision quality flags (CSV/JSONL) | Deduplicated, rephrased/cleaned SFT/reasoning rows + `score_before` / `score_after` quality evaluation | Removes noisy/contradictory metadata descriptions, generates structured reasoning traces for ecological plausibility & conflict resolution | Compare quality delta (`get_evaluation`) and downstream investigation/explanation accuracy on held-out real test cases | Requires text/prompt-completion-context schema; raw `.ogg` audio must first be summarized into acoustic descriptors/spectrogram features |
| **Expand Your Dataset** (`datasets.augment`) | **Yes** (`docs.adaptionlabs.ai/adaptive-data/expand-data/`) | Verified `train`-split ecological-multimodal decision records (min curated seed) | Augmented training records (`domain_rows` + `general_rows`) with provenance tags | Expands rare-species ecological context, modality-missing scenarios, and `AMBIGUOUS` / `POTENTIALLY_UNFAMILIAR` triage examples | Measure minority-species reasoning & triage F1 on the **untouched real-world test split** | Only applied to `train` split; strictly excluded from `val` and `test` |
| **Invent a Dataset** (`datasets.invent`) | **Yes** (`docs.adaptionlabs.ai/adaptive-data/invent-a-dataset/`) | Domain prompt covering Western Ghats/Nilgiris elevation, seasonality, acoustic-visual conflict & open-set safety policy (`estimate=True` first) | Synthetic SFT/DPO rows (`>= 1,000` rows if used for AutoScientist) for rare edge cases & novel-cluster triage | Generates structured training scenarios for conflict resolution, missing-modality fallback, and "never auto-claim new species" guardrails | Evaluate whether adding invented edge-case reasoning improves `AMBIGUOUS` vs `POTENTIALLY_UNFAMILIAR` triage without hurting real-test calibration | Must verify credit cost via `estimate=True` before generation; synthetic records never enter `test` |
| **Train with AutoScientist** (`autoscientist.create`) | **Yes** (`docs.adaptionlabs.ai/autoscientist/supported-models/`) | Adapted training JSONL (`>= 1,000` rows) pairing multimodal acoustic/vision/ecological evidence (incl. image context where supported) with calibrated classification + scientific explanation | Fine-tuned checkpoint (`autoscientist.download`) + win-rate & training diagnostics | Trains ECHOES' multimodal **Evidence Reasoning, Ecological Plausibility & XAI Report Generator** (e.g., Gemma 3 4B / VLM or LLM SFT+DPO) | Compare baseline prompt/local classifier explanations vs AutoScientist-trained model on the exact same untouched real-world test set | Minimum 1,000 rows; trains text/multimodal VLM backbones, not raw audio spectrograms (complemented by local PyTorch audio/vision models) |
| **Visualize Data** (`get_evaluation` + Adaption App) | **Partial / App UI + Eval Metrics** (`docs.adaptionlabs.ai/runbooks/adaptive-data-app-walkthrough/`) | Source vs. adapted dataset records | Quality comparison scores (`score_before`, `score_after`, `improvement_percent`) + App UI inspection + local `matplotlib`/`seaborn` plots | Audits dataset balance, duplicate removal, and pre/post-adaptation quality improvements | Documented before/after quality metrics and class coverage audit | Programmatic plotting is not a primary SDK chart endpoint; pair Adaption evaluation metrics with local reproducible visualizations |
| **Controlled Self-Improvement** | **Conditional / Offline-Safe** | Human-reviewed `AMBIGUOUS` / `POTENTIALLY_UNFAMILIAR` feedback logs | Curated feedback dataset -> periodic `datasets.augment` / AutoScientist re-tune (never unguarded online self-labelling) | Enables human-in-the-loop improvement as experts review unfamiliar clusters | Regression check on locked real-world test set before promoting any updated checkpoint | Must prevent confirmation bias or unverified auto-labelling of `POTENTIALLY_UNFAMILIAR` observations |

## 3. Proposed Metadata Schema for Adaption AI Ingestion (`JSONL` / `CSV`)

Each row prepared from verified training observations (Phase 5) will use explicit Adaption column roles (`prompt`, `context`, optional `image`, `completion`):

```json
{
  "observation_id": "echoes_train_000142",
  "split": "train",
  "prompt": "Evaluate this Western Ghats wildlife observation and assign one category (KNOWN, POTENTIALLY_UNFAMILIAR, NOISE, AMBIGUOUS) with ecological plausibility reasoning and investigation priority.",
  "context": "Audio model top-3: White-cheeked Barbet (p=0.84), Coppersmith Barbet (p=0.09), Noise (p=0.03); SNR=14.2 dB; Overlap score=0.12. Vision model top-3: Psilopogon viridis (p=0.79). Metadata: Nilgiris, Lat=11.41, Lon=76.70, Elevation=1850m, Month=March.",
  "image_path": "optional/relative/path/for/vlm_context_if_enabled.jpg",
  "completion": "{\"decision\": \"KNOWN\", \"species\": \"Psilopogon viridis (White-cheeked Barbet)\", \"confidence_calibrated\": 0.87, \"ecological_plausibility\": \"HIGH (endemic/resident Western Ghats & Nilgiris 0-2100m)\", \"investigation_priority\": \"LOW\", \"rationale\": \"Acoustic and visual predictions agree on Psilopogon viridis within expected Nilgiris elevation and season.\"}",
  "provenance": "real_train_paired"
}
```

## 4. Realistic Phase 3B Multimodal Evidence-Reasoning Scenarios

Using the newly acquired supplementary datasets (`ESC-50`, `Zenodo 16881041` Western Ghats soundscapes, and `LILA Caltech Camera Traps`), ECHOES can construct grounded, non-fabricated evidence-reasoning and scientific-triage tasks (for Phase 5+ after local baseline models produce real predictions):

1. **Bird Call Mixed with Rainfall / Natural Noise** (`BirdCLEF` + `ESC-50 NATURAL_ENVIRONMENTAL`): High-noise acoustic clip where SNR drops; tests whether calibrated uncertainty + ecological priors prevent overconfident misclassifications and trigger `AMBIGUOUS` when SNR is too low.
2. **Multiple Overlapping Species** (`Zenodo 16881041` temporal overlap intervals): Multiple birds vocalising concurrently (`has_temporal_overlap=True`); tests multi-label acoustic evidence interpretation and distinguishing genuine multi-species chorus from single-species confusion.
3. **Low-Quality / Night-IR / Partially Obstructed Camera-Trap Observation** (`Caltech Camera Traps LOW_LIGHT_OR_IR` / `PARTIAL_OR_DIFFICULT`): Blurred, grayscale-IR, or edge-cropped frame; tests conservative visual uncertainty calibration and relying on acoustic/ecological evidence when vision confidence is degraded.
4. **Empty Camera-Trigger Event** (`Caltech Camera Traps EMPTY_FRAME`): Wind/shadow false trigger with no animal; tests rejecting empty frames (`NOISE`) rather than hallucinating a bird species.
5. **Conflicting Visual and Acoustic Predictions**: Audio evidence strongly indicates Species A while visual evidence indicates Species B or an unrelated animal; tests conflict-resolution reasoning, ecological plausibility tie-breaking, and routing unresolved conflicts to `AMBIGUOUS`.
6. **Missing Visual Evidence (Audio-Only Field Observation)**: Autonomous ARU recording with no paired camera-trap photo; tests graceful single-modality inference using acoustic logits + GPS/elevation priors without requiring fabricated visual inputs.
7. **Potential Unfamiliar Biological Signal** (`holdout_unfamiliar_species_ids` + `Zenodo` non-target Western Ghats species): Out-of-distribution biological vocalisation/observation with high novelty score; tests routing to `POTENTIALLY_UNFAMILIAR`, clustering similar candidates, and enforcing the strict guardrail **never to claim a new species automatically**.

*How these contribute to Adaption AI:* In Phase 5, verified `train`-split model predictions from these real scenarios will populate `Adaptive Data` (`datasets.adapt` for quality/reasoning traces, `datasets.augment` for balanced rare/conflict coverage, `datasets.invent` only for synthetic conflict/triage edge-case reasoning, and `AutoScientist` SFT/DPO for grounded scientific explanations), evaluated strictly against local baselines on the untouched real-world test split.

## 5. Strict Phase 2–3B Guardrails
- No fabricated model predictions or synthetic records generated during Phase 3B.
- No uploads, API calls, or credit consumption (`ADAPTION_API_KEY` remains unset in `.env`).
- Locked `datasets/splits/test` will remain untouched so baseline vs. Adaption-enhanced comparisons are strictly fair.
