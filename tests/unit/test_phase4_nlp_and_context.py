"""Unit tests for Phase 4 HMAC PHI redaction, NER, Safeguard #6 Q&A, and 200-item F1."""

from __future__ import annotations

from eval.context_eval import (
    DEFAULT_CHALLENGE_PATH,
    evaluate_challenge_suite,
    write_challenge_jsonl,
)

from anamnesis.domain.enums import CtxStatus
from anamnesis.domain.ids import new_id
from anamnesis.nlp.ner import FastClinicalNERExtractor
from anamnesis.nlp.pipeline import run_phase4_turn_sync
from anamnesis.nlp.redact import SessionPhiRedactor
from anamnesis.security.crypto import generate_dek
from anamnesis.streaming.consumer import HydratedSegment
from anamnesis.streaming.session_state import SessionStateSnapshot


def test_hmac_session_consistent_redactor_preserves_placeholders_with_zero_raw_phi() -> None:
    redactor = SessionPhiRedactor()
    session_id = new_id()
    dek = generate_dek()

    t1 = redactor.redact_sync(
        "Hello Ahmad Khan, please confirm CNIC 35202-1234567-1 and phone +92 300 1234567.",
        session_id=session_id,
        session_dek=dek,
    )
    t2 = redactor.redact_sync(
        "Mr. Fatima Malik arrived; earlier Mr. Ahmad Khan reported right knee pain.",
        session_id=session_id,
        session_dek=dek,
    )

    assert "<PERSON_1>" in t1.redacted_text
    assert "<CNIC_1>" in t1.redacted_text
    assert "<PHONE_1>" in t1.redacted_text
    # "Ahmad Khan" in Turn 2 MUST get the exact same <PERSON_1>, while Fatima gets <PERSON_2>!
    assert (
        "Mr. <PERSON_2> arrived; earlier Mr. <PERSON_1> reported right knee pain."
        == t2.redacted_text
    )

    # Verify zero raw names/CNICs exist in the stored mapper keys or values!
    stored = redactor.memory_mapper.snapshot_digests(str(session_id))
    serialized_map = str(stored).lower()
    assert "ahmad" not in serialized_map
    assert "fatima" not in serialized_map
    assert "35202" not in serialized_map


def test_clause_qualifier_isolation_prevents_laterality_bleed() -> None:
    ner = FastClinicalNERExtractor()
    spans = ner.extract_qualified("No pain in my left hip, just aching in my right knee.")
    assert len(spans) == 2
    assert spans[0].body_site == "hip" and spans[0].laterality == "left"
    assert spans[1].body_site == "knee" and spans[1].laterality == "right"


def test_safeguard6_compound_contrastive_answer_and_speaker_rewind() -> None:
    session_id = new_id()
    dek = generate_dek()
    redactor = SessionPhiRedactor()
    ner = FastClinicalNERExtractor()

    state = SessionStateSnapshot(session_id=str(session_id))
    q_seg = HydratedSegment(
        segment_id=new_id(),
        session_id=session_id,
        seq=1,
        speaker=0,
        role="clinician",
        start_ms=0,
        end_ms=900,
        text_redacted="Any numbness or swelling in your knee?",
    )
    out1 = run_phase4_turn_sync(
        segment=q_seg,
        state=state,
        session_dek=dek,
        redactor=redactor,
        ner=ner,
        fence_token=1,
        quiet_mode=False,
    )
    # Both entities held pending in QUERIED state
    assert len(out1.updated_state.pending_questions) == 1

    a_seg = HydratedSegment(
        segment_id=new_id(),
        session_id=session_id,
        seq=2,
        speaker=1,
        role="patient",
        start_ms=1100,
        end_ms=2400,
        text_redacted="No numbness, bas right ghutna mein sujan hai.",
    )
    out2 = run_phase4_turn_sync(
        segment=a_seg,
        state=out1.updated_state,
        session_dek=dek,
        redactor=redactor,
        ner=ner,
        fence_token=1,
        quiet_mode=False,
    )
    all_ents = [*out2.turn_entities, *out2.resolved_pending_entities]
    by_canon = {e.canonical: e for e in all_ents}
    assert by_canon["numbness"].ctx_status == CtxStatus.NEGATED
    assert by_canon["numbness"].eligible is False
    assert by_canon["swelling"].ctx_status == CtxStatus.AFFIRMED
    assert by_canon["swelling"].laterality == "right"
    assert by_canon["swelling"].eligible is True


def test_200_item_stratified_challenge_benchmark_exceeds_92_percent_macro_f1() -> None:
    count = write_challenge_jsonl(DEFAULT_CHALLENGE_PATH)
    assert count == 200

    report = evaluate_challenge_suite(DEFAULT_CHALLENGE_PATH)
    assert report.total_cases == 200
    assert report.macro_f1 >= 0.92, (
        f"Macro-F1 {report.macro_f1} below 0.92 gate! Failures: {report.failures[:5]}"
    )
    assert report.p95_turn_ms < 35.0
