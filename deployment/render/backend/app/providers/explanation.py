"""Configurable explanation provider with deterministic fallback & Adaption AI hook."""

from __future__ import annotations

import logging
from typing import Any

import httpx

from backend.app.config import BackendSettings
from echoes.investigation.engine import DeterministicEvidenceExplainer, ExplanationProvider
from echoes.investigation.schemas import (
    EcologicalSummary,
    FusionDecision,
    ModalityPrediction,
    OpenSetDecision,
    PriorityLevel,
)

LOGGER = logging.getLogger("echoes.backend.explanation")


class AdaptionAIConfigurableExplainer:
    """Optional Adaption AI inference explanation provider with automatic deterministic fallback."""

    def __init__(
        self,
        base_url: str | None,
        api_key: str | None,
        model_id: str | None,
        fallback: DeterministicEvidenceExplainer | None = None,
        timeout_sec: float = 10.0,
    ) -> None:
        self.base_url = base_url.rstrip("/") if base_url else None
        self.api_key = api_key
        self.model_id = model_id
        self.fallback = fallback or DeterministicEvidenceExplainer()
        self.timeout_sec = timeout_sec
        self.is_configured = bool(self.base_url and self.api_key)
        self.provider_name = (
            "adaption_ai_inference"
            if self.is_configured
            else f"{self.fallback.provider_name}_fallback"
        )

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
        fallback_text = self.fallback.explain(
            fusion, priority, recommended_action, image_pred, audio_pred, image_open_set, audio_open_set, ecology
        )
        if not self.is_configured:
            return fallback_text

        # Call user-configured inference endpoint only when explicitly provided via environment
        try:
            payload: dict[str, Any] = {
                "model": self.model_id,
                "prompt": "Provide conservative scientific evidence explanation without new-species claims.",
                "context": {
                    "assessment": fusion.assessment,
                    "candidate_species": fusion.candidate_species,
                    "confidence": fusion.confidence,
                    "evidence_agreement": fusion.evidence_agreement,
                    "priority": priority,
                    "recommended_action": recommended_action,
                    "image": image_pred.model_dump(exclude={"embedding", "raw_logits"}) if image_pred else None,
                    "audio": audio_pred.model_dump(exclude={"embedding", "raw_logits"}) if audio_pred else None,
                    "ecology": ecology.model_dump() if ecology else None,
                },
            }
            resp = httpx.post(
                self.base_url,  # Explicit env-provided full endpoint URL
                headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
                json=payload,
                timeout=self.timeout_sec,
            )
            resp.raise_for_status()
            data = resp.json()
            text = data.get("explanation") or data.get("text") or data.get("output")
            if isinstance(text, str) and text.strip():
                return text.strip()
        except Exception as exc:
            LOGGER.warning("Adaption AI endpoint unavailable (%s); using deterministic fallback.", exc)
        return fallback_text


def build_explanation_provider(settings: BackendSettings) -> ExplanationProvider:
    """Select explanation provider from environment while preserving safe deterministic fallback."""
    fallback = DeterministicEvidenceExplainer()
    if settings.explanation_provider == "adaption_ai":
        if not (settings.adaption_api_base_url and settings.adaption_api_key):
            LOGGER.info(
                "ECHOES_EXPLANATION_PROVIDER=adaption_ai requested without credentials/endpoint; using deterministic fallback."
            )
            return fallback
        return AdaptionAIConfigurableExplainer(
            base_url=settings.adaption_api_base_url,
            api_key=settings.adaption_api_key,
            model_id=settings.adaption_model_id,
            fallback=fallback,
        )
    return fallback
