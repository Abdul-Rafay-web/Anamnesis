"""Zero-PHI clinical SOAP note generator powered by Groq (`openai/gpt-oss-120b`).

All inputs passed to Groq are strictly PHI-redacted (`text_redacted` only, opaque MRN
omitted) so zero patient-identifying names, phones, or DOBs ever leave the clinic boundary.
Falls back deterministically when no API key is configured (e.g., offline CI test runs).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import httpx
import structlog

from anamnesis.config import GroqSettings

logger = structlog.get_logger(__name__)

# Representative outpatient Medicare / commercial fee schedule per billed unit (USD)
CPT_UNIT_RATE_USD: dict[str, tuple[str, float]] = {
    "97110": ("Therapeutic Exercise", 34.00),
    "97112": ("Neuromuscular Re-education", 38.00),
    "97116": ("Gait Training", 35.00),
    "97140": ("Manual Therapy", 32.00),
    "97530": ("Therapeutic Activities", 42.00),
    "97535": ("Self-Care / Home Management", 36.00),
    "92507": ("Speech & Language Therapy", 92.00),
    "92526": ("Swallowing & Oral Function Therapy", 98.00),
}


@dataclass(frozen=True, slots=True)
class SoapNoteDraft:
    """Structured clinical SOAP note ready for clinician review and sign-off."""

    chief_complaint: str
    subjective: str
    objective: str
    assessment: str
    plan: str
    generated_by_ai: bool


def estimate_billing_line_dollars(
    lines: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], float]:
    """Attach clinical procedure names and estimated allowed amounts to billing lines."""
    enriched: list[dict[str, Any]] = []
    grand_total = 0.0
    for ln in lines:
        code = str(ln.get("cpt_code", ""))
        units = int(ln.get("units", 0))
        label, rate = CPT_UNIT_RATE_USD.get(code, ("Skilled Therapy Procedure", 35.00))
        line_total = round(rate * units, 2)
        grand_total = round(grand_total + line_total, 2)
        enriched.append(
            {
                **ln,
                "procedure_name": label,
                "unit_rate_usd": rate,
                "estimated_amount_usd": line_total,
            }
        )
    return enriched, grand_total


def _build_deterministic_fallback(
    *,
    discipline: str,
    redacted_turns: list[dict[str, str]],
    diagnoses: list[dict[str, Any]],
    denied_findings: list[str],
    billing_lines: list[dict[str, Any]],
) -> SoapNoteDraft:
    disc_name = {
        "pt": "Physical Therapy",
        "ot": "Occupational Therapy",
        "slp": "Speech-Language Pathology",
    }.get(discipline.lower(), "Outpatient Rehabilitation")

    patient_quotes = [t["text"] for t in redacted_turns if t.get("role") == "patient"]
    primary_dx = next((d for d in diagnoses if d.get("is_primary")), None) or (
        diagnoses[0] if diagnoses else None
    )
    chief = (
        f"{primary_dx['label']} ({primary_dx['code']})"
        if primary_dx
        else f"Outpatient {disc_name} encounter"
    )

    subj_parts: list[str] = []
    if patient_quotes:
        subj_parts.append(f'Patient reported: "{" ".join(patient_quotes[:3])}".')
    else:
        subj_parts.append(f"Patient presented for scheduled {disc_name.lower()} visit.")
    if denied_findings:
        unique_denied = sorted(set(denied_findings))
        subj_parts.append(f"Pertinent negatives: patient denied {', '.join(unique_denied)}.")

    if billing_lines:
        interventions = ", ".join(
            f"{ln['procedure_name']} ({ln['cpt_code']}, {ln['minutes']} min)"
            for ln in billing_lines
        )
        objective = (
            f"Skilled one-on-one {disc_name.lower()} interventions delivered: {interventions}. "
            "Patient tolerated treatment well without adverse response."
        )
    else:
        objective = (
            f"Clinical interview and {disc_name.lower()} evaluation completed. "
            "No timed therapeutic procedures were logged during this encounter."
        )

    if diagnoses:
        dx_summary = "; ".join(f"{d['code']} ({d['label']})" for d in diagnoses)
        assessment = (
            f"Clinical presentation is consistent with {dx_summary}. "
            f"Skilled {disc_name.lower()} remains medically necessary to reduce pain, restore "
            "functional mobility, and improve tolerance for daily activities."
        )
    else:
        assessment = (
            f"Patient evaluated for ongoing {disc_name.lower()} needs. "
            "Confirm diagnosis selections prior to final claim submission."
        )

    plan = (
        f"Continue skilled {disc_name.lower()} 2x/week focusing on progressive strengthening, "
        "mobility restoration, and functional task training. Review home exercise program and "
        "reassess symptom severity and functional milestones at next visit."
    )

    return SoapNoteDraft(
        chief_complaint=chief,
        subjective=" ".join(subj_parts),
        objective=objective,
        assessment=assessment,
        plan=plan,
        generated_by_ai=False,
    )


async def generate_clinical_soap_note(
    *,
    groq_settings: GroqSettings,
    discipline: str,
    payer_name: str,
    timed_rule: str,
    redacted_turns: list[dict[str, str]],
    diagnoses: list[dict[str, Any]],
    denied_findings: list[str],
    billing_lines: list[dict[str, Any]],
    total_minutes: int,
) -> SoapNoteDraft:
    """Generate a thorough, grounded clinical SOAP note using Groq (with clean fallback)."""
    api_key = groq_settings.api_key.get_secret_value().strip()
    if not api_key:
        return _build_deterministic_fallback(
            discipline=discipline,
            redacted_turns=redacted_turns,
            diagnoses=diagnoses,
            denied_findings=denied_findings,
            billing_lines=billing_lines,
        )

    disc_label = {
        "pt": "Physical Therapy",
        "ot": "Occupational Therapy",
        "slp": "Speech-Language Pathology",
    }.get(discipline.lower(), "Outpatient Rehabilitation")

    transcript_lines = [
        f"- {t['role'].title()}: {t['text']}" for t in redacted_turns if t.get("text")
    ]
    dx_lines = [
        f"- {d['code']}: {d['label']} ({'Primary' if d.get('is_primary') else d.get('status')})"
        for d in diagnoses
    ]
    svc_lines = [
        f"- {ln['cpt_code']} {ln['procedure_name']}: {ln['minutes']} min ({ln['units']} unit(s))"
        for ln in billing_lines
    ]

    user_prompt = (
        f"Discipline: {disc_label}\n"
        f"Insurance Plan: {payer_name} ({timed_rule})\n"
        f"Total Timed Therapy Minutes: {total_minutes} min\n\n"
        "Redacted Visit Dialogue:\n"
        + ("\n".join(transcript_lines) if transcript_lines else "- (No dialogue recorded)")
        + "\n\nDetected & Confirmed Diagnoses:\n"
        + ("\n".join(dx_lines) if dx_lines else "- (None confirmed yet)")
        + "\n\nExplicitly Denied Symptoms (Pertinent Negatives — NEVER list as active):\n"
        + (", ".join(sorted(set(denied_findings))) if denied_findings else "None noted")
        + "\n\nTimed Therapy Activities Delivered:\n"
        + ("\n".join(svc_lines) if svc_lines else "- (Consultation / intake only)")
    )

    system_prompt = (
        f"You are a senior board-certified {disc_label} documentation specialist. "
        "Draft a crisp, payer-ready, audit-defensible clinical SOAP note strictly grounded in "
        "the provided visit transcript, diagnoses, pertinent negatives, and therapy activities. "
        "NEVER fabricate findings, measurements, or diagnoses not present in the input. "
        "Explicitly note denied symptoms as pertinent negatives in Subjective. "
        "Write in natural, clear clinical prose (no markdown bullet clutter, no placeholders). "
        "Return ONLY a valid JSON object with exact string keys: "
        '"chief_complaint", "subjective", "objective", "assessment", "plan".'
    )

    try:
        async with httpx.AsyncClient(timeout=groq_settings.timeout_s) as client:
            resp = await client.post(
                groq_settings.base_url,
                headers={"Authorization": f"Bearer {api_key}"},
                json={
                    "model": groq_settings.model,
                    "response_format": {"type": "json_object"},
                    "temperature": 0.2,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                },
            )
            resp.raise_for_status()
            raw_content = resp.json()["choices"][0]["message"]["content"]
            parsed = json.loads(raw_content)
            return SoapNoteDraft(
                chief_complaint=str(parsed.get("chief_complaint", "")).strip()
                or f"{disc_label} Visit",
                subjective=str(parsed.get("subjective", "")).strip(),
                objective=str(parsed.get("objective", "")).strip(),
                assessment=str(parsed.get("assessment", "")).strip(),
                plan=str(parsed.get("plan", "")).strip(),
                generated_by_ai=True,
            )
    except Exception as exc:
        logger.warning("review.soap_note.fallback", exc_type=type(exc).__name__)
        return _build_deterministic_fallback(
            discipline=discipline,
            redacted_turns=redacted_turns,
            diagnoses=diagnoses,
            denied_findings=denied_findings,
            billing_lines=billing_lines,
        )

