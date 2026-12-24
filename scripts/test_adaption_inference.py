"""Smoke test script for local 4-bit Gemma 3 4B + Adaption AI LoRA inference."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env", override=False)
os.environ.setdefault("HF_HOME", str(PROJECT_ROOT / ".hf_cache_llm"))

SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from echoes.adaption.guardrails import validate_llm_output
from echoes.adaption.local_inference import AdaptionLocalLLM, inspect_adapter_bundle


def main() -> int:
    parser = argparse.ArgumentParser(description="Smoke-test local Adaption LoRA Gemma inference.")
    parser.add_argument("--adapter-dir", type=Path, default=PROJECT_ROOT / "models/trained/adaption/extracted")
    parser.add_argument("--holdout", type=Path, default=PROJECT_ROOT / "datasets/adaption/input/echoes_instructions_dev_holdout.jsonl")
    parser.add_argument("--compare-base", action="store_true", help="Also run base Gemma without adapter.")
    parser.add_argument("--max-new-tokens", type=int, default=384)
    args = parser.parse_args()

    bundle = inspect_adapter_bundle(args.adapter_dir)
    print("ADAPTER_BUNDLE:", json.dumps(bundle, indent=2))

    first_line = next(ln for ln in args.holdout.read_text(encoding="utf-8").splitlines() if ln.strip())
    sample = json.loads(first_line)
    ctx_obj = json.loads(sample["context"])
    ref_comp = json.loads(sample["completion"])

    llm = AdaptionLocalLLM(args.adapter_dir, max_new_tokens=args.max_new_tokens)
    load_status = llm.load()
    print("LOAD_STATUS:", json.dumps(load_status, indent=2))

    if args.compare_base:
        base_out = llm.generate(sample["prompt"], sample["context"], mode="base")
        base_val = validate_llm_output(base_out["raw_text"], ctx_obj, strict_triage_match=False)
        print("BASE_GEN:", json.dumps({**base_out, "guardrails": base_val.__dict__}, indent=2, default=str))

    ft_out = llm.generate(sample["prompt"], sample["context"], mode="finetuned")
    ft_val = validate_llm_output(ft_out["raw_text"], ctx_obj, strict_triage_match=False)
    print(
        "FINETUNED_GEN:",
        json.dumps(
            {
                "reference_assessment": ref_comp.get("assessment"),
                "reference_species": ref_comp.get("candidate_species"),
                **ft_out,
                "guardrails": {
                    "raw_json_valid": ft_val.raw_json_valid,
                    "cleaned_json_valid": ft_val.cleaned_json_valid,
                    "schema_valid": ft_val.schema_valid,
                    "passed_guardrails": ft_val.passed_guardrails,
                    "rejection_reasons": ft_val.rejection_reasons,
                    "canonical_assessment": ft_val.canonical_assessment,
                    "canonical_species": ft_val.canonical_species,
                    "canonical_priority": ft_val.canonical_priority,
                },
            },
            indent=2,
        ),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
