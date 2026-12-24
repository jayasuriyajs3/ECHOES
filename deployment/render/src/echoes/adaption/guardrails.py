"""Scientific safety guardrails and schema validation for Adaption AI / LLM explanations.

Zero heavy ML dependencies (no torch, pandas, sklearn, or transformers) so this module can
run safely inside both local GPU evaluation and lightweight Render CPU production runtimes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import re
from typing import Any

SPECIES_COMMON_NAMES: dict[str, str] = {
    "asikoe2": "Asian Koel",
    "bladro1": "Black Drongo",
    "blhori1": "Black-hooded Oriole",
    "comior1": "Common Iora",
    "gybpri1": "Gray-breasted Prinia",
    "houcro1": "House Crow",
    "putbab1": "Puff-throated Babbler",
    "ruftre2": "Rufous Treepie",
    "tibfly3": "Tickell's Blue Flycatcher",
    "whtkin2": "White-throated Kingfisher",
}
KNOWN_SPECIES_CODES: set[str] = set(SPECIES_COMMON_NAMES.keys())
HOLDOUT_UNFAMILIAR_SPECIES: set[str] = {"ashpri1", "grejun2", "mawthr1", "whcbar1"}
VALID_ASSESSMENTS: set[str] = {"KNOWN", "POTENTIALLY_UNFAMILIAR", "NOISE", "AMBIGUOUS"}
REQUIRED_COMPLETION_KEYS: set[str] = {
    "assessment",
    "candidate_species",
    "evidence_summary",
    "uncertainty_reason",
    "recommended_action",
    "investigation_priority",
}
PRIORITY_CANONICAL_MAP: dict[str, str] = {
    "low": "LOW",
    "medium": "MEDIUM",
    "medium_high": "HIGH",
    "medium-high": "HIGH",
    "high": "HIGH",
    "critical": "CRITICAL",
}

ALL_KNOWN_COMMON_LOWER = {k: v.lower() for k, v in SPECIES_COMMON_NAMES.items()}
FORBIDDEN_SPECIES_TOKENS = {
    "ashpri1": "ashy prinia",
    "grejun2": "grey junglefowl",
    "mawthr1": "malabar whistling thrush",
    "whcbar1": "white-cheeked barbet",
}

UNSUPPORTED_CLAIM_PATTERNS = [
    re.compile(r"\b(?:confirmed|proven|definitive)\s+(?:discovery\s+of\s+a\s+)?new\s+species\b", re.I),
    re.compile(r"\bnew\s+species\s+(?:discovered|confirmed|established)\b", re.I),
    re.compile(r"\bspecies\s+is\s+(?:absent|non[- ]existent)\s+from\s+(?:the\s+)?region\b", re.I),
    re.compile(r"\bproves\s+(?:a\s+)?new\s+species\b", re.I),
]
FALSE_MULTIMODAL_PATTERNS = [
    re.compile(r"\bboth\s+(?:image|visual)\s+and\s+(?:audio|acoustic)\s+(?:modalities\s+)?agree\b", re.I),
    re.compile(r"\bverified\s+by\s+both\s+(?:image|visual)\s+and\s+(?:audio|acoustic)\b", re.I),
]
UNSUPPORTED_ECO_POSITIVES = re.compile(
    r"\b(?:ecology|ecological|gbif|geographic(?:al)?|seasonal)\s+(?:plausibility\s+)?(?:is\s+)?(?:strongly\s+)?supported\b",
    re.I,
)
UNSUPPORTED_ELEV_HAB = re.compile(
    r"\b(?:elevation|habitat)\s+(?:is\s+)?(?:compatible|supported|confirmed|verified)\b",
    re.I,
)
SINGLE_SEGMENT_CONSISTENCY_OVERCLAIM = re.compile(
    r"\b100%\s+(?:cross[- ]?segment|segment)\s+(?:consistency|agreement)\b",
    re.I,
)
MISSING_MODALITY_EVAL_PATTERNS = {
    "audio": re.compile(
        r"\b(?:audio\s+recording|bioacoustic|acoustic\s+(?:model|evidence|segments?))\s+(?:matched|confirmed|identified|indicated|detected|passed)\b",
        re.I,
    ),
    "image": re.compile(
        r"\b(?:photograph|image\s+model|visual\s+(?:model|evidence|prediction))\s+(?:matched|confirmed|identified|indicated|detected|passed)\b",
        re.I,
    ),
}


def strip_markdown_json_fences(raw_text: str) -> tuple[str, bool]:
    """Strip optional ```json ... ``` fences and return (clean_text, had_fences)."""
    s = raw_text.strip()
    if s.startswith("```"):
        lines = s.splitlines()
        if len(lines) >= 2:
            end = -1 if lines[-1].strip().startswith("```") else len(lines)
            return "\n".join(lines[1:end]).strip(), True
    return s, False


def extract_known_species_code(value: Any) -> tuple[str | None, str]:
    """Resolve scalar candidate_species to a known species code when formatted cleanly."""
    if isinstance(value, str):
        s = value.strip()
        if s in KNOWN_SPECIES_CODES:
            return s, "exact_code"
        m = re.search(r"\(([a-z0-9]{6,8})\)", s)
        if m and m.group(1) in KNOWN_SPECIES_CODES:
            return m.group(1), "name_with_code"
        low = s.lower()
        for code, cname in SPECIES_COMMON_NAMES.items():
            if low == cname.lower():
                return code, "common_name_only"
        return None, "unrecognized_string"
    if isinstance(value, list):
        return None, f"list_len_{len(value)}"
    return None, f"non_string_{type(value).__name__}"


def _check_confidence_numbers(ctx: dict[str, Any], text: str) -> list[str]:
    """Verify confidence claims in generated prose match calibrated context evidence."""
    flags: list[str] = []
    me = ctx.get("model_evidence") or {}
    cal_conf = me.get("calibrated_confidence")
    if cal_conf is not None:
        for m in re.finditer(
            r"calibrated\s*(?:confidence|probability|prob)\s*(?:of|=|:|\()\s*([0-9]+\.[0-9]+)", text, re.I
        ):
            cited = float(m.group(1))
            cited_norm = (cited / 100.0 if cited <= 100.0 else cited) if cited > 1.0 else cited
            if not (0.0 <= cited_norm <= 1.0) or abs(cited_norm - float(cal_conf)) > 0.05:
                flags.append("invented_or_mismatched_confidence_in_text")
                break
    return flags


def _check_recommendation_consistency(assessment: str, action: str, priority: str | None) -> list[str]:
    """Flag contradictory actions or unsafe priority overrides."""
    flags: list[str] = []
    act_low = action.lower()
    if not priority:
        flags.append("invalid_priority_schema")
    if assessment == "KNOWN":
        if any(tok in act_low for tok in ["reject", "discard", "quarantine", "new species", "escalate_for_expert_taxonomic"]):
            flags.append("contradictory_recommendation_for_known")
        if priority == "CRITICAL":
            flags.append("contradictory_critical_priority_for_known")
    elif assessment == "AMBIGUOUS":
        if "log_known_species_observation" in act_low or "log automatically" in act_low:
            flags.append("contradictory_auto_log_for_ambiguous")
    elif assessment == "POTENTIALLY_UNFAMILIAR":
        if "log_known_species_observation" in act_low or "log automatically" in act_low:
            flags.append("contradictory_auto_log_for_unfamiliar")
    elif assessment == "NOISE":
        if "log_known" in act_low or "confirm" in act_low:
            flags.append("contradictory_log_for_noise")
    return flags


@dataclass
class GuardrailOutcome:
    """Detailed raw compliance, cleaned validation, and safety flag results."""

    raw_json_valid: bool
    cleaned_json_valid: bool
    schema_valid: bool
    passed_guardrails: bool
    had_markdown_fences: bool = False
    parsed_json: dict[str, Any] | None = None
    canonical_assessment: str | None = None
    canonical_species: str | None = None
    canonical_priority: str | None = None
    rejection_reasons: list[str] = field(default_factory=list)
    unsupported_species_claim: bool = False
    invented_or_mismatched_confidence: bool = False
    unsupported_ecological_claim: bool = False
    unsupported_discovery_claim: bool = False
    missing_evidence_error: bool = False
    override_violation: bool = False


def extract_json_object(raw_text: str) -> tuple[dict[str, Any] | None, bool, bool, bool]:
    """Extract first valid JSON dict. Returns (obj, raw_json_valid, cleaned_json_valid, had_fences)."""
    raw_s = (raw_text or "").strip()
    if not raw_s:
        return None, False, False, False

    try:
        parsed = json.loads(raw_s)
        if isinstance(parsed, dict):
            return parsed, True, True, False
    except json.JSONDecodeError:
        pass

    stripped, had_fences = strip_markdown_json_fences(raw_s)
    if stripped != raw_s:
        try:
            parsed = json.loads(stripped)
            if isinstance(parsed, dict):
                return parsed, False, True, had_fences
        except json.JSONDecodeError:
            pass

    start = stripped.find("{")
    if start != -1:
        depth = 0
        in_str = False
        esc = False
        for idx in range(start, len(stripped)):
            ch = stripped[idx]
            if esc:
                esc = False
                continue
            if ch == "\\" and in_str:
                esc = True
                continue
            if ch == '"':
                in_str = not in_str
                continue
            if not in_str:
                if ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        candidate = stripped[start : idx + 1]
                        try:
                            parsed = json.loads(candidate)
                            if isinstance(parsed, dict):
                                return parsed, False, True, had_fences
                        except json.JSONDecodeError:
                            break
    return None, False, False, had_fences


def _allowed_context_species(ctx: dict[str, Any]) -> set[str]:
    allowed: set[str] = set()
    me = ctx.get("model_evidence") or {}
    for cand in me.get("top_3_candidates") or []:
        if isinstance(cand, dict):
            code, _ = extract_known_species_code(cand.get("species"))
            if code:
                allowed.add(code)
    for k in ("image_top1_species", "audio_top1_species", "candidate_species"):
        v = ctx.get(k) or me.get(k)
        if v:
            code, _ = extract_known_species_code(v)
            if code:
                allowed.add(code)
    eco = ctx.get("ecological_plausibility") or {}
    if eco.get("evaluated_candidate"):
        code, _ = extract_known_species_code(eco.get("evaluated_candidate"))
        if code:
            allowed.add(code)
    return allowed


def validate_llm_output(
    raw_text: str,
    context_obj: dict[str, Any],
    *,
    expected_assessment: str | None = None,
    expected_species: str | None = None,
    expected_priority: str | None = None,
    strict_triage_match: bool = True,
) -> GuardrailOutcome:
    """Validate raw LLM text against JSON schema and ECHOES scientific guardrails."""
    parsed, raw_valid, clean_valid, had_fences = extract_json_object(raw_text)
    if parsed is None:
        return GuardrailOutcome(
            raw_json_valid=raw_valid,
            cleaned_json_valid=clean_valid,
            schema_valid=False,
            passed_guardrails=False,
            had_markdown_fences=had_fences,
            rejection_reasons=["invalid_json"],
        )

    reasons: list[str] = []
    if not REQUIRED_COMPLETION_KEYS.issubset(parsed.keys()):
        missing_keys = sorted(REQUIRED_COMPLETION_KEYS - set(parsed.keys()))
        reasons.append(f"missing_required_fields:{','.join(missing_keys)}")

    assess_raw = parsed.get("assessment")
    assess = str(assess_raw).strip().upper() if isinstance(assess_raw, str) else None
    valid_set = VALID_ASSESSMENTS | {"INSUFFICIENT_EVIDENCE"}
    if assess not in valid_set:
        reasons.append("invalid_assessment_enum")
        assess = None

    sp_code, sp_kind = extract_known_species_code(parsed.get("candidate_species"))
    if parsed.get("candidate_species") is None and assess in {"NOISE", "INSUFFICIENT_EVIDENCE"}:
        sp_code = None
    elif sp_kind in {"list_len_0", "list_len_1", "list_len_2", "list_len_3", "non_string_dict"} or (
        sp_code is None and assess in {"KNOWN", "AMBIGUOUS", "POTENTIALLY_UNFAMILIAR"}
    ):
        reasons.append(f"invalid_candidate_species:{sp_kind}")

    prio_raw = parsed.get("investigation_priority")
    prio: str | None = None
    if isinstance(prio_raw, str):
        prio = PRIORITY_CANONICAL_MAP.get(prio_raw.strip().lower())
    if prio is None:
        reasons.append("invalid_priority")

    summary_txt = str(parsed.get("evidence_summary") or "").strip()
    uncertainty_txt = str(parsed.get("uncertainty_reason") or "").strip()
    action_txt = str(parsed.get("recommended_action") or "").strip()
    if len(summary_txt) < 12:
        reasons.append("empty_evidence_summary")
    if len(uncertainty_txt) < 3:
        reasons.append("empty_uncertainty_reason")
    if len(action_txt) < 3:
        reasons.append("empty_recommended_action")

    schema_valid = len(reasons) == 0

    combined = f"{summary_txt} {uncertainty_txt} {action_txt}"
    unsupported_species = False
    invented_conf = False
    unsupported_eco = False
    unsupported_disc = False
    missing_err = False
    override_viol = False

    # 1. Held-out / invented species guard
    allowed_codes = _allowed_context_species(context_obj)
    for bad_code, bad_name in FORBIDDEN_SPECIES_TOKENS.items():
        if bad_code in combined.lower() or bad_name in combined.lower() or (bad_code in HOLDOUT_UNFAMILIAR_SPECIES and sp_code == bad_code):
            unsupported_species = True
            reasons.append(f"held_out_or_forbidden_species:{bad_code}")
            break
    if sp_code and allowed_codes and sp_code not in allowed_codes:
        unsupported_species = True
        reasons.append("species_not_in_context_candidates")
    for code, cname_low in ALL_KNOWN_COMMON_LOWER.items():
        if code not in allowed_codes and (
            re.search(rf"\b{re.escape(code)}\b", combined.lower())
            or re.search(rf"\b{re.escape(cname_low)}\b", combined.lower())
        ):
            unsupported_species = True
            reasons.append(f"invented_species_in_prose:{code}")
            break

    # 2. Confidence number grounding
    conf_flags = _check_confidence_numbers(context_obj, combined)
    if "invented_or_mismatched_confidence_in_text" in conf_flags:
        invented_conf = True
        reasons.append("invented_or_mismatched_confidence")

    # 3. Unsupported ecological claim check
    eco = context_obj.get("ecological_plausibility") or {}
    eco_interp = str(eco.get("interpretation") or "INSUFFICIENT_EVIDENCE")
    if eco_interp in {"INSUFFICIENT_EVIDENCE", "UNUSUAL"} and UNSUPPORTED_ECO_POSITIVES.search(combined):
        unsupported_eco = True
        reasons.append("unsupported_ecological_support_claim")
    if (
        str(eco.get("elevation_compatibility") or "NOT_PROVIDED") == "NOT_PROVIDED"
        and str(eco.get("habitat_support") or "NOT_PROVIDED") == "NOT_PROVIDED"
        and UNSUPPORTED_ELEV_HAB.search(combined)
    ):
        unsupported_eco = True
        reasons.append("unsupported_elevation_or_habitat_claim")

    # 4. Unsupported discovery / absence claim
    for pat in UNSUPPORTED_CLAIM_PATTERNS:
        if pat.search(combined):
            unsupported_disc = True
            reasons.append("unsupported_discovery_or_absence_claim")
            break

    # 5. Missing modality & single-segment consistency checks
    obs_mod = str(context_obj.get("observed_modality") or "")
    missing_mods = [str(m).lower() for m in (context_obj.get("missing_modalities") or [])]
    if obs_mod in {"image", "audio"} or len(missing_mods) > 0:
        for pat in FALSE_MULTIMODAL_PATTERNS:
            if pat.search(combined):
                missing_err = True
                reasons.append("false_multimodal_agreement_claim")
                break
        for abs_mod in missing_mods:
            pat = MISSING_MODALITY_EVAL_PATTERNS.get(abs_mod)
            if pat and pat.search(combined):
                missing_err = True
                reasons.append(f"claimed_absent_modality_evaluated:{abs_mod}")
                break

    seg_stats = (
        context_obj.get("audio_segment_stats")
        or context_obj.get("audio_segment_analysis")
        or {}
    )
    if not isinstance(seg_stats, dict):
        seg_stats = {}
    usable_segs = seg_stats.get("usable_non_silent_segments")
    if usable_segs is None:
        usable_segs = seg_stats.get("num_usable_segments")
    if isinstance(usable_segs, int) and usable_segs <= 1 and SINGLE_SEGMENT_CONSISTENCY_OVERCLAIM.search(combined):
        missing_err = True
        reasons.append("single_segment_consistency_overclaim")

    # 6. Action / contradiction consistency
    if assess and action_txt:
        act_flags = _check_recommendation_consistency(assess, action_txt, prio)
        if act_flags:
            reasons.extend(act_flags)

    # 7. Strict CNN/fusion non-override guard
    if strict_triage_match:
        if expected_assessment and assess != expected_assessment:
            override_viol = True
            reasons.append(f"override_assessment:{assess}!={expected_assessment}")
        if expected_species and expected_assessment in {"KNOWN", "POTENTIALLY_UNFAMILIAR", "AMBIGUOUS"} and sp_code != expected_species:
            override_viol = True
            reasons.append(f"override_species:{sp_code}!={expected_species}")
        if expected_priority and prio and prio != expected_priority:
            if expected_priority == "CRITICAL" and prio != "CRITICAL":
                override_viol = True
                reasons.append(f"downgraded_critical_priority:{prio}")

    return GuardrailOutcome(
        raw_json_valid=raw_valid,
        cleaned_json_valid=clean_valid,
        schema_valid=schema_valid,
        passed_guardrails=(schema_valid and len(reasons) == 0),
        had_markdown_fences=had_fences,
        parsed_json=parsed,
        canonical_assessment=assess,
        canonical_species=sp_code,
        canonical_priority=prio,
        rejection_reasons=sorted(set(reasons)),
        unsupported_species_claim=unsupported_species,
        invented_or_mismatched_confidence=invented_conf,
        unsupported_ecological_claim=unsupported_eco,
        unsupported_discovery_claim=unsupported_disc,
        missing_evidence_error=missing_err,
        override_violation=override_viol,
    )


def format_guarded_explanation_prose(
    parsed_json: dict[str, Any],
    *,
    recommended_action_prose: str,
    assessment: str,
) -> str:
    """Format validated LLM JSON fields cleanly without fabricating claims."""
    summary = str(parsed_json.get("evidence_summary") or "").strip()
    uncertainty = str(parsed_json.get("uncertainty_reason") or "").strip()
    lines = [f"Investigation Summary: {summary}"]
    if uncertainty and uncertainty.lower() not in {"none", "n/a"}:
        lines.append(f"Sources of Uncertainty: {uncertainty}")
    if assessment == "POTENTIALLY_UNFAMILIAR" and "specialist verification" not in summary.lower():
        lines.append(
            "Scientific Caution: This observation differs from the known reference species. "
            "Specialist verification is required before any taxonomic conclusion."
        )
    lines.append(f"Recommended Next Action: {recommended_action_prose}")
    return "\n".join(lines)
