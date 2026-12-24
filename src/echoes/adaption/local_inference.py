"""Local memory-efficient GPU/CPU inference for Adaption AI Gemma 3 4B + LoRA adapter."""

from __future__ import annotations

import json
import os
from pathlib import Path
import struct
import time
from typing import Any, Literal

import psutil

from echoes.adaption.final_curator import SYSTEM_PROMPT

DEFAULT_BASE_MODEL_REPO = "google/gemma-3-4b-pt"
EXPECTED_PROMPT_TEMPLATE = (
    "### System Instruction\n{system}\n\n"
    "### Task Instruction\n{prompt}\n\n"
    "### Observation Evidence Package (JSON)\n{context}"
)


def inspect_adapter_bundle(adapter_dir: Path) -> dict[str, Any]:
    """Inspect local PEFT LoRA adapter metadata, architecture, and safetensors keys."""
    adapter_cfg_path = adapter_dir / "adapter_config.json"
    cfg_path = adapter_dir / "config.json"
    tok_cfg_path = adapter_dir / "tokenizer_config.json"
    weights_path = adapter_dir / "adapter_model.safetensors"
    trainer_state_path = adapter_dir / "trainer_state.json"

    if not adapter_cfg_path.is_file() or not weights_path.is_file():
        raise FileNotFoundError(f"Incomplete LoRA adapter bundle at {adapter_dir}")

    adapter_cfg = json.loads(adapter_cfg_path.read_text(encoding="utf-8"))
    model_cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.is_file() else {}
    tok_cfg = json.loads(tok_cfg_path.read_text(encoding="utf-8")) if tok_cfg_path.is_file() else {}

    with weights_path.open("rb") as fh:
        hdr_len = struct.unpack("<Q", fh.read(8))[0]
        hdr = json.loads(fh.read(hdr_len))
    tensor_keys = [k for k in hdr.keys() if k != "__metadata__"]

    uses_causal_prefix = any(k.startswith("base_model.model.model.layers.") for k in tensor_keys)
    raw_base_ref = str(adapter_cfg.get("base_model_name_or_path") or "")
    resolved_hf_base = (
        DEFAULT_BASE_MODEL_REPO
        if raw_base_ref in {"togethercomputer/gemma-3-4b-pt", "", DEFAULT_BASE_MODEL_REPO}
        else raw_base_ref
    )

    trainer_summary: dict[str, Any] = {}
    if trainer_state_path.is_file():
        ts = json.loads(trainer_state_path.read_text(encoding="utf-8"))
        hist = ts.get("log_history") or []
        train_losses = [h["loss"] for h in hist if "loss" in h]
        eval_losses = [h["eval_loss"] for h in hist if "eval_loss" in h]
        trainer_summary = {
            "global_step": ts.get("global_step"),
            "epoch": ts.get("epoch"),
            "initial_loss": train_losses[0] if train_losses else None,
            "final_loss": train_losses[-1] if train_losses else None,
            "final_eval_loss": eval_losses[-1] if eval_losses else None,
        }

    return {
        "adapter_dir": str(adapter_dir),
        "raw_base_model_ref": raw_base_ref,
        "compatible_hf_base_model": resolved_hf_base,
        "architecture": (model_cfg.get("architectures") or ["Gemma3ForCausalLM"])[0],
        "model_type": model_cfg.get("model_type", "gemma3_text"),
        "num_hidden_layers": model_cfg.get("num_hidden_layers"),
        "hidden_size": model_cfg.get("hidden_size"),
        "vocab_size": model_cfg.get("vocab_size"),
        "tokenizer_class": tok_cfg.get("tokenizer_class"),
        "lora_r": adapter_cfg.get("r"),
        "lora_alpha": adapter_cfg.get("lora_alpha"),
        "target_modules": adapter_cfg.get("target_modules", []),
        "lora_tensor_count": len(tensor_keys),
        "requires_text_only_causal_lm_class": uses_causal_prefix,
        "trainer_summary": trainer_summary,
    }


def format_echoes_instruction_prompt(task_prompt: str, context_json_or_str: str | dict[str, Any]) -> str:
    """Format input identically to AutoScientist training data (`echoes_autoscientist.jsonl`)."""
    ctx_str = (
        context_json_or_str
        if isinstance(context_json_or_str, str)
        else json.dumps(context_json_or_str, separators=(",", ":"))
    )
    return EXPECTED_PROMPT_TEMPLATE.format(
        system=SYSTEM_PROMPT,
        prompt=task_prompt.strip(),
        context=ctx_str.strip(),
    )


def ensure_causal_text_checkpoint(src_dir: Path, adapter_dir: Path, out_dir: Path) -> Path:
    """Create text-only Gemma3ForCausalLM safetensors checkpoint stripping language_model prefix & vision tower."""
    if (out_dir / "model.safetensors").is_file() and (out_dir / "config.json").is_file():
        return out_dir

    from safetensors import safe_open
    from safetensors.torch import save_file
    import shutil

    out_dir.mkdir(parents=True, exist_ok=True)
    index_path = src_dir / "model.safetensors.index.json"
    shard_files = (
        sorted({str(v) for v in json.loads(index_path.read_text(encoding="utf-8"))["weight_map"].values()})
        if index_path.is_file()
        else sorted(p.name for p in src_dir.glob("*.safetensors"))
    )

    text_tensors: dict[str, Any] = {}
    for sname in shard_files:
        with safe_open(str(src_dir / sname), framework="pt", device="cpu") as sf:
            for k in sf.keys():
                if k.startswith("language_model."):
                    new_k = k[len("language_model.") :]
                    text_tensors[new_k] = sf.get_tensor(k)
                elif not k.startswith(("vision_tower.", "multi_modal_projector.")):
                    text_tensors[k] = sf.get_tensor(k)

    save_file(text_tensors, str(out_dir / "model.safetensors"), metadata={"format": "pt"})
    cfg_src = adapter_dir / "config.json" if (adapter_dir / "config.json").is_file() else src_dir / "config.json"
    shutil.copy2(cfg_src, out_dir / "config.json")
    for tok_name in ("generation_config.json", "tokenizer.json", "tokenizer.model", "tokenizer_config.json", "special_tokens_map.json"):
        p = src_dir / tok_name
        if p.is_file():
            shutil.copy2(p, out_dir / tok_name)
    return out_dir


class AdaptionLocalLLM:
    """4-bit NF4 Gemma 3 4B loader supporting both base and active PEFT LoRA modes on 6 GB VRAM."""

    def __init__(
        self,
        adapter_dir: Path,
        *,
        base_model_id: str | None = None,
        hf_token: str | None = None,
        use_4bit: bool = True,
        max_new_tokens: int = 384,
    ) -> None:
        self.adapter_dir = Path(adapter_dir)
        self.bundle_info = inspect_adapter_bundle(self.adapter_dir)
        self.base_model_id = base_model_id or self.bundle_info["compatible_hf_base_model"]
        default_local_mirror = Path(__file__).resolve().parents[3] / ".hf_cache_llm" / "gemma-3-4b-pt"
        default_causal_dir = Path(__file__).resolve().parents[3] / ".hf_cache_llm" / "gemma-3-4b-pt-causal"
        self._raw_local_mirror = default_local_mirror
        self._causal_local_dir = default_causal_dir
        self._load_source = str(default_causal_dir) if (default_causal_dir / "model.safetensors").is_file() else self.base_model_id
        self.hf_token = hf_token or os.getenv("HF_TOKEN") or os.getenv("HF_READ_TOKEN") or None
        self.use_4bit = use_4bit
        self.max_new_tokens = max_new_tokens
        self._tokenizer: Any = None
        self._model: Any = None
        self.load_time_sec: float = 0.0
        self.adapter_weights_verified: bool = False
        self.active_lora_nonzero_params: int = 0
        self.quantization_mode: str = "unknown"

    def load(self) -> dict[str, Any]:
        """Load tokenizer, 4-bit Gemma3ForCausalLM base, and attach LoRA adapter once."""
        if self._model is not None:
            return self.status()

        import torch
        from peft import PeftModel
        from transformers import AutoTokenizer, BitsAndBytesConfig, Gemma3ForCausalLM

        t0 = time.perf_counter()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        # Prefer adapter bundle tokenizer so special tokens & chat_template match training exactly
        tok_source = str(self.adapter_dir) if (self.adapter_dir / "tokenizer.json").is_file() else self.base_model_id
        self._tokenizer = AutoTokenizer.from_pretrained(tok_source, token=self.hf_token)
        if self._tokenizer.pad_token is None and self._tokenizer.eos_token is not None:
            self._tokenizer.pad_token = self._tokenizer.eos_token

        load_kwargs: dict[str, Any] = {
            "token": self.hf_token,
            "low_cpu_mem_usage": True,
            "use_kernels": False,
        }
        if torch.cuda.is_available() and self.use_4bit:
            bnb_cfg = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=False,
            )
            load_kwargs["quantization_config"] = bnb_cfg
            load_kwargs["device_map"] = "auto"
            self.quantization_mode = "bitsandbytes_nf4_4bit_fp16_nodq"
        elif torch.cuda.is_available():
            load_kwargs["torch_dtype"] = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            load_kwargs["device_map"] = "auto"
            self.quantization_mode = "cuda_bf16_fp16"
        else:
            load_kwargs["torch_dtype"] = torch.float32
            load_kwargs["device_map"] = {"": "cpu"}
            self.quantization_mode = "cpu_fp32"

        # Gemma3ForCausalLM matches base_model.model.model.layers.* LoRA keys cleanly on text-only 4B
        if (
            self._load_source == self.base_model_id
            and (self._raw_local_mirror / "model-00002-of-00002.safetensors").is_file()
        ):
            self._load_source = str(
                ensure_causal_text_checkpoint(self._raw_local_mirror, self.adapter_dir, self._causal_local_dir)
            )
        base_model = Gemma3ForCausalLM.from_pretrained(self._load_source, **load_kwargs)
        self._model = PeftModel.from_pretrained(
            base_model,
            str(self.adapter_dir),
            is_trainable=False,
        )
        self._model.eval()

        # Verify LoRA B parameters exist and carry non-zero trained deltas
        lora_b_nonzero = 0
        lora_b_total = 0
        for name, param in self._model.named_parameters():
            if "lora_B" in name:
                lora_b_total += 1
                if float(param.detach().abs().max().item()) > 0.0:
                    lora_b_nonzero += 1
        self.active_lora_nonzero_params = lora_b_nonzero
        self.adapter_weights_verified = lora_b_total > 0 and lora_b_nonzero > 0
        self.load_time_sec = round(time.perf_counter() - t0, 2)
        return self.status()

    def _build_input_ids(
        self,
        task_prompt: str,
        context_json_or_str: str | dict[str, Any],
        *,
        mode: Literal["finetuned", "base"] = "finetuned",
    ) -> Any:
        formatted = format_echoes_instruction_prompt(task_prompt, context_json_or_str)
        if mode == "base":
            # Pretrained (-pt) base model was not instruction-tuned with [INST] chat delimiters
            raw_prompt = f"{formatted}\n\nReturn the strict JSON object:"
            return self._tokenizer(raw_prompt, return_tensors="pt")
        messages = [{"role": "user", "content": formatted}]
        if getattr(self._tokenizer, "chat_template", None):
            rendered = self._tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            return self._tokenizer(rendered, return_tensors="pt", add_special_tokens=False)
        return self._tokenizer(formatted, return_tensors="pt")

    def generate(
        self,
        task_prompt: str,
        context_json_or_str: str | dict[str, Any],
        *,
        mode: Literal["finetuned", "base"] = "finetuned",
        max_new_tokens: int | None = None,
    ) -> dict[str, Any]:
        """Run deterministic greedy generation in either 'finetuned' (LoRA active) or 'base' mode."""
        import torch

        if self._model is None:
            self.load()

        tok_inputs = self._build_input_ids(task_prompt, context_json_or_str, mode=mode)
        target_dev = next(self._model.parameters()).device
        tok_inputs = {k: v.to(target_dev) for k, v in tok_inputs.items()}
        input_tokens = int(tok_inputs["input_ids"].shape[1])

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        t0 = time.perf_counter()
        try:
            with torch.inference_mode():
                if mode == "base":
                    with self._model.disable_adapter():
                        out_ids = self._model.generate(
                            **tok_inputs,
                            max_new_tokens=max_new_tokens or self.max_new_tokens,
                            do_sample=False,
                            pad_token_id=self._tokenizer.pad_token_id,
                            eos_token_id=self._tokenizer.eos_token_id,
                        )
                else:
                    out_ids = self._model.generate(
                        **tok_inputs,
                        max_new_tokens=max_new_tokens or self.max_new_tokens,
                        do_sample=False,
                        pad_token_id=self._tokenizer.pad_token_id,
                        eos_token_id=self._tokenizer.eos_token_id,
                    )
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            gen_ids = out_ids[0, input_tokens:]
            raw_text = self._tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
            vram_peak_mb = (
                round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2)
                if torch.cuda.is_available()
                else 0.0
            )
            return {
                "ok": True,
                "mode": mode,
                "raw_text": raw_text,
                "latency_ms": latency_ms,
                "input_tokens": input_tokens,
                "output_tokens": int(gen_ids.shape[0]),
                "peak_vram_mb": vram_peak_mb,
                "sys_rss_mb": round(psutil.Process().memory_info().rss / (1024 * 1024), 2),
                "error": None,
            }
        except torch.cuda.OutOfMemoryError as exc:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            return {
                "ok": False,
                "mode": mode,
                "raw_text": "",
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "input_tokens": input_tokens,
                "output_tokens": 0,
                "peak_vram_mb": 0.0,
                "sys_rss_mb": round(psutil.Process().memory_info().rss / (1024 * 1024), 2),
                "error": f"CUDA OOM: {exc}",
            }

    def status(self) -> dict[str, Any]:
        import torch

        vram_alloc = (
            round(torch.cuda.memory_allocated() / (1024 * 1024), 2)
            if torch.cuda.is_available()
            else 0.0
        )
        vram_peak = (
            round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2)
            if torch.cuda.is_available()
            else 0.0
        )
        return {
            "loaded": self._model is not None,
            "base_model_id": self.base_model_id,
            "adapter_dir": str(self.adapter_dir),
            "quantization_mode": self.quantization_mode,
            "adapter_weights_verified": self.adapter_weights_verified,
            "active_lora_nonzero_b_tensors": self.active_lora_nonzero_params,
            "load_time_sec": self.load_time_sec,
            "vram_allocated_mb": vram_alloc,
            "vram_peak_mb": vram_peak,
            "sys_rss_mb": round(psutil.Process().memory_info().rss / (1024 * 1024), 2),
        }
