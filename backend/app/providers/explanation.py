"""Pluggable explanation providers (deterministic, adaption_local, adaption_ai) with scientific guardrails."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import httpx

from backend.app.config import BackendSettings
from backend.app.services.presentation import format_recommendation
from echoes.adaption.guardrails import (
    SPECIES_COMMON_NAMES,
    format_guarded_explanation_prose,
    validate_llm_output,
)
from echoes.investigation.engine import DeterministicEvidenceExplainer, ExplanationProvider
from echoes.investigation.schemas import (
    EcologicalSummary,
    FusionDecision,
    ModalityPrediction,
    OpenSetDecision,
    PriorityLevel,
)

LOGGER = logging.getLogger("echoes.backend.explanation")

HOSTED_MODEL_RUN_ID = "fcd9a25e-8d04-4d6e-aa16-79d85514d509"
DEFAULT_LLM_PROMPT = (
    "Perform a conservative scientific verification of the provided biodiversity observation evidence. "
    "Balance calibrated model confidence and signal quality against local GBIF ecological support, then output "
    "strict JSON with keys: assessment, candidate_species, evidence_summary, uncertainty_reason, "
    "recommended_action, and investigation_priority."
)


def build_sanitized_evidence_context(
    fusion: FusionDecision,
    image_pred: ModalityPrediction | None,
    audio_pred: ModalityPrediction | None,
    ecology: EcologicalSummary | None,
) -> dict[str, Any]:
    """Serialize minimum structured scientific evidence ONLY (never images, audio, or private coords)."""
    present: list[str] = []
    missing: list[str] = []
    for m, p in [("image", image_pred), ("audio", audio_pred)]:
        if p is not None and p.status == "OK":
            present.append(m)
        else:
            missing.append(m)

    active_pred = audio_pred if (audio_pred and audio_pred.status == "OK") else image_pred
    if (
        image_pred
        and audio_pred
        and image_pred.status == "OK"
        and audio_pred.status == "OK"
        and (image_pred.calibrated_confidence or 0.0) >= (audio_pred.calibrated_confidence or 0.0)
    ):
        active_pred = image_pred

    top3_fmt: list[dict[str, Any]] = []
    if active_pred is not None:
        for cand in active_pred.top3_predictions[:3]:
            cname = cand.common_name or SPECIES_COMMON_NAMES.get(cand.species_code, cand.species_code)
            top3_fmt.append(
                {
                    "species": f"{cname} ({cand.species_code})",
                    "calibrated_prob": round(float(cand.calibrated_prob), 4),
                    "raw_prob": round(float(cand.raw_prob), 4),
                }
            )

    ctx: dict[str, Any] = {
        "observed_modality": "+".join(present) if present else "none",
        "missing_modalities": missing,
        "evidence_agreement": fusion.evidence_agreement,
        "model_evidence": {
            "top_3_candidates": top3_fmt,
            "calibrated_confidence": round(float(fusion.confidence), 4),
            "raw_confidence": round(float(active_pred.raw_confidence or fusion.confidence), 4) if active_pred else round(float(fusion.confidence), 4),
            "calibrated_margin_top1_vs_top2": round(float(fusion.uncertainty_margin), 4),
            "calibrated_entropy": round(float(fusion.uncertainty_entropy), 4),
        },
        "ecological_plausibility": (
            {
                "evaluated_candidate": ecology.species_code,
                "interpretation": ecology.interpretation,
                "geographic_support": ecology.geographic_support,
                "seasonal_support": ecology.seasonal_support,
                "elevation_compatibility": ecology.elevation_compatibility,
                "habitat_support": ecology.habitat_support,
                "reference_sample_size": ecology.reference_sample_size,
            }
            if ecology is not None
            else {"interpretation": "NOT_EVALUATED"}
        ),
        "missing_evidence_indicators": {
            "missing_counterpart_modality": missing[0] if len(missing) == 1 else None,
        },
    }
    if audio_pred is not None and audio_pred.audio_segment_stats is not None:
        seg = audio_pred.audio_segment_stats
        ctx["audio_segment_analysis"] = {
            "num_usable_segments": seg.usable_non_silent_segments,
            "segment_agreement_ratio": seg.segment_agreement_ratio,
            "has_segment_disagreement": seg.has_segment_disagreement,
        }
    return ctx


class GuardedLLMExplainer:
    """Base mixin enforcing ECHOES scientific guardrails + automatic deterministic fallback."""

    configured_mode: str = "deterministic"

    def __init__(self, fallback: DeterministicEvidenceExplainer | None = None) -> None:
        self.fallback = fallback or DeterministicEvidenceExplainer()
        self.provider_name: str = f"{self.fallback.provider_name}_fallback"
        self.is_connected: bool = False
        self.usage_stats: dict[str, int] = {
            "llm_accepted": 0,
            "guardrail_rejected": 0,
            "runtime_fallback": 0,
        }

    def _invoke_llm_raw(self, context_obj: dict[str, Any]) -> str | None:
        raise NotImplementedError

    def explain_with_provenance(
        self,
        fusion: FusionDecision,
        priority: PriorityLevel,
        recommended_action: str,
        image_pred: ModalityPrediction | None,
        audio_pred: ModalityPrediction | None,
        image_open_set: OpenSetDecision | None,
        audio_open_set: OpenSetDecision | None,
        ecology: EcologicalSummary | None,
    ) -> tuple[str, str]:
        """Generate explanation and return (prose_text, verified_provider_source)."""
        fallback_text = self.fallback.explain(
            fusion, priority, recommended_action, image_pred, audio_pred, image_open_set, audio_open_set, ecology
        )
        if not self.is_connected:
            self.usage_stats["runtime_fallback"] += 1
            return fallback_text, "deterministic_fallback"

        ctx_obj = build_sanitized_evidence_context(fusion, image_pred, audio_pred, ecology)
        try:
            raw_text = self._invoke_llm_raw(ctx_obj)
        except Exception as exc:
            LOGGER.warning("LLM explainer '%s' failed (%s); falling back to deterministic.", self.configured_mode, exc)
            self.usage_stats["runtime_fallback"] += 1
            return fallback_text, "deterministic_fallback"

        if not raw_text:
            self.usage_stats["runtime_fallback"] += 1
            return fallback_text, "deterministic_fallback"

        val = validate_llm_output(
            raw_text,
            ctx_obj,
            expected_assessment=fusion.assessment,
            expected_species=fusion.candidate_species,
            expected_priority=priority,
            strict_triage_match=True,
        )
        if not val.passed_guardrails or val.parsed_json is None:
            LOGGER.warning(
                "LLM output rejected by ECHOES guardrails (%s); falling back cleanly.",
                ", ".join(val.rejection_reasons),
            )
            self.usage_stats["guardrail_rejected"] += 1
            return fallback_text, "deterministic_fallback"

        prose = format_guarded_explanation_prose(
            val.parsed_json,
            recommended_action_prose=format_recommendation(recommended_action),
            assessment=fusion.assessment,
        )
        self.usage_stats["llm_accepted"] += 1
        return prose, self.provider_name

    def explain(
        self,
        fusion: FusionDecision,
        priority: PriorityLevel,
        recommended_action: str,
        image_pred: ModalityPrediction | None,
        audio_pred: ModalityPrediction | None,
        image_open_set: OpenSetDecision | None,
        audio_open_set: OpenSetDecision | None,
        ecology: EcologicalSummary | None,
    ) -> str:
        text, _ = self.explain_with_provenance(
            fusion, priority, recommended_action, image_pred, audio_pred, image_open_set, audio_open_set, ecology
        )
        return text


class AdaptionAIConfigurableExplainer(GuardedLLMExplainer):
    """Remote Adaption AI / compatible hosted LLM endpoint provider with deterministic fallback."""

    configured_mode = "adaption_ai"

    def __init__(
        self,
        base_url: str | None,
        api_key: str | None,
        model_id: str | None,
        *,
        enabled: bool = True,
        fallback: DeterministicEvidenceExplainer | None = None,
        timeout_sec: float = 15.0,
    ) -> None:
        super().__init__(fallback=fallback)
        self.base_url = base_url.rstrip("/") if base_url else None
        self.api_key = api_key
        self.model_id = model_id
        self.timeout_sec = timeout_sec
        self.is_connected = bool(enabled and self.base_url and self.api_key)
        self.provider_name = (
            "adaption_ai_inference"
            if self.is_connected
            else "deterministic_fallback"
        )

    def _invoke_llm_raw(self, context_obj: dict[str, Any]) -> str | None:
        payload = {
            "model": self.model_id,
            "prompt": DEFAULT_LLM_PROMPT,
            "context": context_obj,
        }
        # Never log Authorization header or credentials
        resp = httpx.post(
            self.base_url,  # type: ignore[arg-type]
            headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
            json=payload,
            timeout=self.timeout_sec,
        )
        resp.raise_for_status()
        data = resp.json()
        for key in ("completion", "explanation", "text", "output"):
            val = data.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
        return None


class AdaptionLocalExplainer(GuardedLLMExplainer):
    """Local GPU/4-bit PEFT Gemma 3 4B LoRA provider (offline/local workstation only; disabled on Render)."""

    configured_mode = "adaption_local"

    def __init__(
        self,
        adapter_dir: Path,
        *,
        enabled: bool = False,
        fallback: DeterministicEvidenceExplainer | None = None,
    ) -> None:
        super().__init__(fallback=fallback)
        self.adapter_dir = adapter_dir
        self._llm: Any = None
        has_deps = False
        if enabled and adapter_dir.is_dir() and (adapter_dir / "adapter_model.safetensors").is_file():
            try:
                import peft  # noqa: F401
                import transformers  # noqa: F401

                has_deps = True
            except ImportError:
                has_deps = False
        self.is_connected = bool(enabled and has_deps)
        self.provider_name = "adaption_ai_gemma_lora" if self.is_connected else "deterministic_fallback"

    def _invoke_llm_raw(self, context_obj: dict[str, Any]) -> str | None:
        if self._llm is None:
            from echoes.adaption.local_inference import AdaptionLocalLLM

            self._llm = AdaptionLocalLLM(self.adapter_dir)
            self._llm.load()
        res = self._llm.generate(
            DEFAULT_LLM_PROMPT,
            json.dumps(context_obj, separators=(",", ":")),
            mode="finetuned",
        )
        if not res.get("ok"):
            return None
        return str(res.get("raw_text") or "")


def build_explanation_provider(settings: BackendSettings) -> ExplanationProvider:
    """Select explanation provider from environment while preserving safe deterministic fallback."""
    fallback = DeterministicEvidenceExplainer()
    mode = settings.explanation_provider

    if mode == "adaption_ai":
        if not settings.adaption_enabled or not (settings.adaption_api_base_url and settings.adaption_api_key):
            LOGGER.info(
                "ECHOES_EXPLANATION_PROVIDER=adaption_ai unavailable/unconfigured; using deterministic fallback."
            )
            return AdaptionAIConfigurableExplainer(
                base_url=settings.adaption_api_base_url,
                api_key=settings.adaption_api_key,
                model_id=settings.adaption_model_id,
                enabled=False,
                fallback=fallback,
                timeout_sec=settings.adaption_timeout_seconds,
            )
        return AdaptionAIConfigurableExplainer(
            base_url=settings.adaption_api_base_url,
            api_key=settings.adaption_api_key,
            model_id=settings.adaption_model_id,
            enabled=True,
            fallback=fallback,
            timeout_sec=settings.adaption_timeout_seconds,
        )

    if mode == "adaption_local":
        adapter_path = Path(settings.adaption_adapter_path)
        if not adapter_path.is_absolute():
            adapter_path = (settings.project_root / adapter_path).resolve()
        return AdaptionLocalExplainer(
            adapter_path,
            enabled=settings.adaption_enabled,
            fallback=fallback,
        )

    return fallback
