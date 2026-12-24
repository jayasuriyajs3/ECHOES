# Phase 10D — AutoScientist Trained Adapter Retrieval & Deployment Feasibility Report

**Retrieved:** `2026-12-24T08:58:08Z`  
**Training Run ID:** `fcd9a25e-8d04-4d6e-aa16-79d85514d509`  
**Source Dataset ID:** `b8e77853-e39d-4f4f-8c38-4056b9a72620` (`echoes_autoscientist`, 1,709 rows)  
**Adaption AI Hosted Inference Connected:** `False` (Deterministic fallback preserved)

---

## 1. Verified AutoScientist Training Run Metadata

Retrieved read-only via official `adaption==0.21.0` SDK (`client.autoscientist.list` + `client.autoscientist.get`):

| Field | Verified Value |
|---|---|
| Run ID | `fcd9a25e-8d04-4d6e-aa16-79d85514d509` |
| Expected Model Name | `adaption_gemma_3_4b_pt_echoes_autoscientist_fcd9a25e` |
| Base Model | `google/gemma-3-4b-pt` (`togethercomputer/gemma-3-4b-pt`) |
| Training Status | `succeeded` (`download_available: true`, `error: null`) |
| Created / Completed (UTC) | `2026-12-24T07:31:20Z` -> `2026-12-24T07:53:16Z` |
| Iterations Completed | `1.0 / 3.0` (`target_win_rate: 0.70`) |
| Best Win Rate | **`0.9535` (95.35%)** |
| Training Method | `instruction` (SFT with LoRA) |
| LoRA Config | `peft_type=LORA`, `r=32`, `lora_alpha=64`, `lora_dropout=0.0`, target modules `q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj` |
| Optimization Recipe | `n_epochs=3`, `learning_rate=5e-5`, `lr_scheduler_type=cosine`, `warmup_ratio=0.05`, `max_grad_norm=1.0`, `train_on_inputs=false` |
| Trainer Loss Trajectory | Step 1 `loss=1.8076` -> Step 66 (epoch 3.0) `loss=0.0943`, final `eval_loss=0.0770` (`nan_loss_batches=0`) |

---

## 2. Downloaded LoRA Artifact Inspection

Streamed via `client.autoscientist.with_streaming_response.download("fcd9a25e-8d04-4d6e-aa16-79d85514d509")` without additional training credits:

- **Archive Path:** `models/trained/adaption/adapter.tar.gz`
- **Actual Container Format:** Zstandard tar archive (`tar.zst`, magic bytes `28 b5 2f fd`)
- **Archive Size:** `226,202,747` bytes (**215.724 MB**), SHA-256 `e85a4d074665e53d2b227e96987ab4ee85553806f29205a5ce8e35af09f61d13`
- **Extracted Directory (`models/trained/adaption/extracted/`):** `9` verified files (~259.6 MB extracted):
  1. `adapter_model.safetensors` — `238,484,000` bytes (227.44 MB) LoRA weights (`bfloat16`)
  2. `adapter_config.json` — `860` bytes (PEFT config referencing `togethercomputer/gemma-3-4b-pt`, `r=32`, `lora_alpha=64`)
  3. `config.json` — `1,974` bytes (`Gemma3ForCausalLM`, `gemma3_text`, 34 layers, `hidden_size=2560`, `vocab_size=262208`, `transformers_version=5.13.0`)
  4. `tokenizer.json` — `33,384,567` bytes (31.84 MB)
  5. `tokenizer_config.json` — `745` bytes (`GemmaTokenizer`, `Gemma3Processor`, `model_max_length=16384`)
  6. `special_tokens_map.json` — `231` bytes
  7. `chat_template.jinja` — `747` bytes
  8. `trainer_state.json` — `15,765` bytes (66 steps, 3 epochs)
  9. `README.md` — `5,104` bytes (`library_name: peft`, Framework `PEFT 0.15.1`)
- **Git Exclusion Check:** Confirmed ignored (`git check-ignore` exit code `0`) via `.gitignore` (`models/trained/**`).
- **Required Runtime Dependencies (Not Yet Installed in `.venv` for Inference):** `transformers>=5.0` (trained with `5.13.0` for `gemma3_text`), `peft>=0.15.1`, `safetensors`, `accelerate`, plus `bitsandbytes` for 4-bit quantized loading (current `.venv` has `torch==2.11.0+cu128`, `huggingface_hub==2.8.0`, `zstandard==0.26.0`).

---

## 3. Hosted Inference Investigation

Checked read-only via SDK (`client.models.list()` and `client.stacks.list()`):

- `client.models.list()` returns `9` general platform models (`gemma-4-26b-a4b-it`, `gemma-4-31b-it`, `glm-5.3-flash`, `glm-5.2`, `qwen3.5-397b`, `qwen4-35b-a3b`, `nemotron-SEA-LION-v4.8-120b-a12b`, `qwen-SEA-LION-v5-397b-a17b-plus`, `deepseek-v4.1-flash-1017`). Neither `adaption_gemma_3_4b_pt_echoes_autoscientist_fcd9a25e` nor `google/gemma-3-4b-pt` is listed.
- `client.stacks.list()` returns `0` stacks (`data: []`) — no hosted inference stack is deployed.
- **Conclusion:** Live hosted Adaption inference is **not active** (`adaption_ai_connected: false`), and the FastAPI backend continues using `deterministic_evidence_engine_v1`.

---

## 4. Deployment Feasibility Assessment

| Deployment Option | Feasibility | Technical Notes & Constraints |
|---|---|---|
| **Render Free Backend (`512 MB RAM`, CPU)** | **Not Feasible** | Base `Gemma-3-4B` requires ~`8 GB` in BF16 or ~`2.5 GB` in 4-bit, exceeding Render Free RAM by 5–16x alongside EfficientNet-B0 image/audio CNNs. Never load LLM inside the FastAPI backend container. |
| **1. Adaption AI Hosted Inference (Managed Stack)** | **Requires Stack Setup / Credits** | Clean zero-GPU API path via `stacks`, but no active stack exists and paid serving credits / stack compatibility for fine-tuned AutoScientist LoRA must be configured deliberately before enabling. |
| **2. Local RTX 4050 (6 GB VRAM) w/ 4-bit NF4 Quantization** | **Feasible (Local Evaluation & Demo)** | `google/gemma-3-4b-pt` quantized to 4-bit (`bitsandbytes` ~`2.2–2.6 GB`) + `227 MB` LoRA adapter + compact 1–2K-token ECHOES JSON context fits inside `6 GB VRAM`, suitable for isolated holdout (`342`-row) evaluation and local GPU demo once dependencies + HF base weights are pulled. |
| **3. Separate Cloud GPU Inference Service** | **Recommended Production Architecture** | Serve merged/PEFT `Gemma-3-4B + LoRA` on a dedicated GPU host (HF Inference Endpoint / Modal / vLLM container) and attach its HTTPS endpoint cleanly through `ECHOES_EXPLANATION_PROVIDER=adaption_ai` while retaining automatic deterministic fallback. |

---

## 5. Recommended Next Integration Strategy
1. Keep the FastAPI backend lightweight on CPU (`EfficientNet-B0` image + audio CNNs + deterministic explanation fallback) so Render / HF Spaces cloud deployments remain fast and reliable.
2. Perform **offline comparative evaluation** locally on the RTX 4050 (`4-bit NF4` + `PEFT` `adapter_model.safetensors`) against the isolated `342`-row holdout ([echoes_instructions_dev_holdout.jsonl](file:///d:/ooty%20hacks/datasets/adaption/input/echoes_instructions_dev_holdout.jsonl)) comparing Base `google/gemma-3-4b-pt` vs AutoScientist LoRA `fcd9a25e` using our Phase 10A/10B schema validators before deciding on live cloud GPU deployment.
