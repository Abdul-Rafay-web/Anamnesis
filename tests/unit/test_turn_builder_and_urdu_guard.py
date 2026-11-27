"""Unit tests for Roman-Urdu homophone guard, TurnBuilder deduplication, and role guesser."""

from __future__ import annotations

import pytest

from anamnesis.config import DeepgramSettings
from anamnesis.domain.enums import SpeakerRole
from anamnesis.domain.errors import ValidationError
from anamnesis.gateway.bilingual_guard import GuardedWord, guard_bilingual_turn
from anamnesis.gateway.deepgram_client import build_deepgram_query_params, validate_keyterms
from anamnesis.gateway.turn_builder import TurnBuilder


def test_bilingual_guard_normalizes_urdu_cues_without_corrupting_english() -> None:
    # Low-confidence ASR split "Nah he," + "sujaan" -> "Nahi," + "sujan"
    res = guard_bilingual_turn(
        [
            GuardedWord("nah", "Nah", 0.65),
            GuardedWord("he", "he,", 0.68),
            GuardedWord("sirf", "sirf", 0.91),
            GuardedWord("right", "right", 0.99),
            GuardedWord("knee", "knee", 0.99),
            GuardedWord("sujaan", "sujaan.", 0.88),
        ]
    )
    assert res.text == "Nahi, sirf right knee sujan."
    assert set(res.urdu_cues) == {"nahi", "sirf", "sujan"}

    # Genuine high-confidence English words ("knee", "hard", "ache") remain untouched
    eng = guard_bilingual_turn(
        [
            GuardedWord("my", "My", 0.99),
            GuardedWord("right", "right", 0.99),
            GuardedWord("knee", "knee", 0.99),
            GuardedWord("aches", "aches", 0.99),
            GuardedWord("hard", "hard.", 0.98),
        ]
    )
    assert eng.text == "My right knee aches hard."
    assert eng.urdu_cues == ()


def test_turn_builder_deduplicates_replayed_words_and_guesses_clinician_role() -> None:
    tb = TurnBuilder()

    # 1. Interim message emitted immediately and NOT committed
    interim, finals, prompt = tb.handle_deepgram_message(
        {
            "type": "Results",
            "is_final": False,
            "speech_final": False,
            "channel": {
                "alternatives": [
                    {
                        "transcript": "How has your",
                        "words": [
                            {
                                "word": "How",
                                "punctuated_word": "How",
                                "start": 0.1,
                                "end": 0.3,
                                "speaker": 0,
                            }
                        ],
                    }
                ]
            },
        }
    )
    assert interim is not None and interim.text == "How has your"
    assert finals == []
    assert tb.last_committed_word_end_ms == 0

    # 2. Clinician question closes on speech_final=True
    _, finals, prompt = tb.handle_deepgram_message(
        {
            "type": "Results",
            "is_final": True,
            "speech_final": True,
            "channel": {
                "alternatives": [
                    {
                        "transcript": "Any numbness in your knee?",
                        "words": [
                            {
                                "word": "Any",
                                "punctuated_word": "Any",
                                "start": 0.1,
                                "end": 0.3,
                                "speaker": 0,
                            },
                            {
                                "word": "numbness",
                                "punctuated_word": "numbness?",
                                "start": 0.35,
                                "end": 0.8,
                                "speaker": 0,
                            },
                        ],
                    }
                ]
            },
        }
    )
    assert len(finals) == 1
    assert finals[0].role == SpeakerRole.CLINICIAN
    assert tb.last_committed_word_end_ms == 800
    assert prompt is None  # Only 1 speaker heard so far

    # 3. Simulate reconnect at offset 400 ms replaying overlapping word (end=0.4 -> abs 800ms)
    #    plus new patient reply (0.5..1.2s -> abs 900..1600ms)
    _, finals2, prompt2 = tb.handle_deepgram_message(
        {
            "type": "Results",
            "is_final": True,
            "speech_final": True,
            "channel": {
                "alternatives": [
                    {
                        "transcript": "numbness? Nahi my knee aches.",
                        "words": [
                            {
                                "word": "numbness",
                                "punctuated_word": "numbness?",
                                "start": 0.0,
                                "end": 0.4,
                                "speaker": 0,
                            },
                            {
                                "word": "nahee",
                                "punctuated_word": "Nahee,",
                                "start": 0.5,
                                "end": 0.75,
                                "speaker": 1,
                            },
                            {
                                "word": "my",
                                "punctuated_word": "my",
                                "start": 0.8,
                                "end": 0.95,
                                "speaker": 1,
                            },
                            {
                                "word": "knee",
                                "punctuated_word": "knee",
                                "start": 1.0,
                                "end": 1.2,
                                "speaker": 1,
                            },
                        ],
                    }
                ]
            },
        },
        connection_offset_ms=400,
    )
    assert len(finals2) == 1
    # "numbness?" (abs end 800ms) was cleanly deduplicated!
    assert finals2[0].text == "Nahi, my knee"
    assert finals2[0].start_ms == 900
    assert finals2[0].end_ms == 1_600
    assert finals2[0].role == SpeakerRole.PATIENT
    assert prompt2 is not None
    assert prompt2.guessed_clinician_speaker == 0


def test_deepgram_keyterm_validation_and_query_params() -> None:
    with pytest.raises(ValidationError, match="weight syntax"):
        validate_keyterms(["therex:2.0"])
    with pytest.raises(ValidationError, match="at most 100"):
        validate_keyterms([f"term{i}" for i in range(101)])

    params = build_deepgram_query_params(DeepgramSettings(), ["therex", "dard"])
    assert ("model", "nova-3-medical") in params
    assert ("mip_opt_out", "true") in params
    assert ("keyterm", "therex") in params
    assert ("keyterm", "dard") in params
