"""200-item stratified clinical & bilingual dialogue context benchmark builder + evaluator.

Generates `eval/challenge_context.jsonl` (8 buckets x 25 realistic clinical dialogues = 200)
and evaluates the Phase 4 fast-path NLP engine across all assertion classes (`affirmed`,
`negated`, `uncertain`, `hypothetical`, `historical`) + qualifier & eligibility accuracy.

CLI usage:
    uv run python -m eval.context_eval --write-jsonl
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from anamnesis.domain.ids import uuid7_from_ms
from anamnesis.nlp.context_rules import ResolvedEntity
from anamnesis.nlp.ner import FastClinicalNERExtractor
from anamnesis.nlp.pipeline import run_phase4_turn_sync
from anamnesis.nlp.redact import SessionPhiRedactor
from anamnesis.streaming.consumer import HydratedSegment
from anamnesis.streaming.session_state import SessionStateSnapshot

DEFAULT_CHALLENGE_PATH = Path(__file__).resolve().parent / "challenge_context.jsonl"

EVAL_CLASSES: tuple[str, ...] = (
    "affirmed",
    "negated",
    "uncertain",
    "hypothetical",
    "historical",
)


@dataclass(frozen=True, slots=True)
class ClassMetrics:
    precision: float
    recall: float
    f1: float
    support: int


@dataclass(frozen=True, slots=True)
class ContextEvalReport:
    total_cases: int
    exact_case_matches: int
    case_accuracy: float
    macro_f1: float
    per_class: dict[str, ClassMetrics]
    bucket_accuracy: dict[str, float]
    p95_turn_ms: float
    failures: list[dict[str, Any]]


def build_stratified_200_cases() -> list[dict[str, Any]]:
    """Build 200 stratified English + Roman-Urdu dialogue test cases (25 per bucket)."""
    cases: list[dict[str, Any]] = []

    # -------------------------------------------------------------------------
    # Bucket 1: direct_affirmed (25 cases — everyday complaints + Roman-Urdu)
    # -------------------------------------------------------------------------
    direct_templates: list[tuple[str, str, str | None, str]] = [
        ("My right knee aches going down stairs.", "pain", "knee", "right"),
        ("My left knee hurts going up stairs.", "pain", "knee", "left"),
        (
            "I can't lift my arm past here on the right shoulder.",
            "limited range of motion",
            "shoulder",
            "right",
        ),
        ("Having sharp pain in my lower back all morning.", "pain", "lower_back", "unspecified"),
        ("Meri kamar mein bohot dard hai.", "pain", "lower_back", "unspecified"),
        ("Dahine ghutne mein sujan hai.", "swelling", "knee", "right"),
        ("Bayein kandhe mein dard ho raha hai.", "pain", "shoulder", "left"),
        ("Subah se sar ghoom raha hai aur chakkar aa rahe hain.", "dizziness", None, "unspecified"),
        ("Both knees feel stiff when I stand up.", "stiffness", "knee", "bilateral"),
        ("Dono ghutne mein akad mehsoos hoti hai.", "stiffness", "knee", "bilateral"),
        ("Noticeable swelling around my left ankle.", "swelling", "ankle", "left"),
        ("Pins and needles in my right hand.", "paresthesia", "hand", "right"),
        ("My right wrist has numbness when typing.", "numbness", "wrist", "right"),
        ("Constant soreness in my neck after driving.", "pain", "neck", "unspecified"),
        ("Gardan mein khinchao aur pain hai.", "muscle strain", "neck", "unspecified"),
        ("Left hip gives sharp pain during walking.", "pain", "hip", "left"),
        ("Right knee keeps giving way on uneven ground.", "joint instability", "knee", "right"),
        ("Trouble swallowing thin liquids since last week.", "dysphagia", "throat", "unspecified"),
        ("Nigalnay mein mushkil ho rahi hai.", "dysphagia", "throat", "unspecified"),
        ("Generalized weakness in both legs.", "weakness", "leg", "bilateral"),
        ("Taang mein kamzori mehsoos hoti hai.", "weakness", "leg", "unspecified"),
        ("Burning in my left foot at night.", "burning sensation", "foot", "left"),
        ("Ulte takhna mein jalan aur sujan hai.", "burning sensation", "ankle", "left"),
        ("Muscle spasms in my lower back.", "muscle spasm", "lower_back", "unspecified"),
        ("Seedhe bazu mein sunn pan hai.", "numbness", "arm", "right"),
    ]
    for i, (txt, canon, site, lat) in enumerate(direct_templates, start=1):
        cases.append(
            {
                "id": f"direct_affirmed_{i:02d}",
                "bucket": "direct_affirmed",
                "turns": [
                    {"speaker": 1, "role": "patient", "start_ms": 0, "end_ms": 1500, "text": txt}
                ],
                "expected": [
                    {
                        "canonical": canon,
                        "body_site": site,
                        "laterality": lat,
                        "ctx_status": "affirmed",
                        "experiencer": "patient",
                        "eligible": True,
                    }
                ],
            }
        )

    # -------------------------------------------------------------------------
    # Bucket 2: within_turn_negation (25 cases — English + Urdu SOV negation)
    # -------------------------------------------------------------------------
    neg_templates: list[tuple[str, str, str | None]] = [
        ("Patient denies chest pain today.", "chest pain", "chest"),
        ("No numbness in my right leg.", "numbness", "leg"),
        ("Never had dizziness when standing.", "dizziness", None),
        ("There is no swelling around the right knee.", "swelling", "knee"),
        ("Ghutna mein sujan nahi hai.", "swelling", "knee"),
        ("Mujhe chakkar bilkul nahi aate.", "dizziness", None),
        ("Kamar mein dard nahi hai.", "pain", "lower_back"),
        ("Without any tingling in the hand.", "tingling", "hand"),
        ("Negative for fever this week.", "fever", None),
        ("Free of neck stiffness today.", "stiffness", "neck"),
        ("No weakness in my left arm.", "weakness", "arm"),
        ("Bazu mein sunn bilkul nahi hai.", "numbness", "arm"),
        ("No trouble swallowing solids.", "dysphagia", "throat"),
        ("Denies shortness of breath on exertion.", "dyspnea", "chest"),
        ("Gardan mein dard nahi raha.", "pain", "neck"),
        ("Not having any spasms in my back.", "muscle spasm", "lower_back"),
        ("Zero pain in my left hip now.", "pain", "hip"),
        ("No burning in my foot.", "burning sensation", "foot"),
        ("Kandha mein sujan nahi.", "swelling", "shoulder"),
        ("No limping on flat surfaces.", "gait abnormality", None),
        ("Denied vertigo during the exam.", "dizziness", None),
        ("Takhna mein jalan nahi hai.", "burning sensation", "ankle"),
        ("No soreness in my wrist.", "pain", "wrist"),
        ("Nothing like shooting pain in my leg.", "radicular pain", "leg"),
        ("Kalai mein akad nahi hai.", "stiffness", "wrist"),
    ]
    for i, (txt, canon, site) in enumerate(neg_templates, start=1):
        cases.append(
            {
                "id": f"within_turn_negation_{i:02d}",
                "bucket": "within_turn_negation",
                "turns": [
                    {"speaker": 1, "role": "patient", "start_ms": 0, "end_ms": 1500, "text": txt}
                ],
                "expected": [
                    {
                        "canonical": canon,
                        "body_site": site,
                        "ctx_status": "negated",
                        "experiencer": "patient",
                        "eligible": False,
                    }
                ],
            }
        )

    # -------------------------------------------------------------------------
    # Bucket 3: cross_turn_pending_negated (25 cases — Q -> English/Urdu denial)
    # -------------------------------------------------------------------------
    q_neg_pairs: list[tuple[str, str, str, str | None]] = [
        ("Any numbness down your right leg?", "No, nothing like that.", "numbness", "leg"),
        ("Any tingling in your hand?", "Nope.", "tingling", "hand"),
        ("Do you have dizziness when standing?", "Nahi.", "dizziness", None),
        ("Is there any swelling in your left knee?", "Nahi, bilkul nahi.", "swelling", "knee"),
        ("Have you noticed weakness in your arm?", "Not really.", "weakness", "arm"),
        ("Any chest pain while walking?", "Never.", "chest pain", "chest"),
        ("Kya aapko chakkar aate hain?", "Nahin.", "dizziness", None),
        ("Any trouble swallowing water?", "No.", "dysphagia", "throat"),
        ("Do you feel stiffness in your neck?", "Not at all.", "stiffness", "neck"),
        ("Kya ghutna mein sujan hai?", "Nahi.", "swelling", "knee"),
        ("Are you having spasms in your lower back?", "Nah.", "muscle spasm", "lower_back"),
        ("Any burning in your wrist?", "None.", "burning sensation", "wrist"),
        ("Does your hip hurt at rest?", "No.", "pain", "hip"),
        ("Have you had fever recently?", "Nope, zero.", "fever", None),
        ("Any shortness of breath on stairs?", "Nahi.", "dyspnea", "chest"),
        ("Kya bazu sunn hota hai?", "Bilkul nahi.", "numbness", "arm"),
        ("Do you get shooting pain in the leg?", "Nothing like that.", "radicular pain", "leg"),
        ("Any ankle instability?", "No.", "sprain", "ankle")
        if False
        else ("Any soreness in your ankle?", "No.", "pain", "ankle"),
        ("Is your shoulder stiff in the morning?", "Not really.", "stiffness", "shoulder"),
        ("Kya nigalnay mein mushkil hoti hai?", "Nahi.", "dysphagia", "throat"),
        ("Any slurred speech noticed?", "No.", "dysarthria", None),
        ("Do you feel off balance?", "Nope.", "balance impairment", None),
        ("Have you noticed wrist numbness?", "Nahin.", "numbness", "wrist"),
        ("Any sharp pain in your elbow?", "No.", "pain", "elbow"),
        ("Kya kamar mein khinchao hai?", "Nahi.", "muscle strain", "lower_back"),
    ]
    for i, (q_txt, a_txt, canon, site) in enumerate(q_neg_pairs, start=1):
        cases.append(
            {
                "id": f"cross_turn_pending_negated_{i:02d}",
                "bucket": "cross_turn_pending_negated",
                "turns": [
                    {
                        "speaker": 0,
                        "role": "clinician",
                        "start_ms": 0,
                        "end_ms": 1000,
                        "text": q_txt,
                    },
                    {
                        "speaker": 1,
                        "role": "patient",
                        "start_ms": 1200,
                        "end_ms": 2000,
                        "text": a_txt,
                    },
                ],
                "expected": [
                    {
                        "canonical": canon,
                        "body_site": site,
                        "ctx_status": "negated",
                        "experiencer": "patient",
                        "eligible": False,
                    }
                ],
            }
        )

    # -------------------------------------------------------------------------
    # Bucket 4: cross_turn_pending_affirmed (25 cases — Q -> English/Urdu yes)
    # -------------------------------------------------------------------------
    q_aff_pairs: list[tuple[str, str, str, str | None, str]] = [
        ("Any stiffness in your right knee?", "Yes, every morning.", "stiffness", "knee", "right"),
        (
            "Do you have pain in your left shoulder?",
            "Yeah, quite a bit.",
            "pain",
            "shoulder",
            "left",
        ),
        ("Kya dahine ghutne mein dard hai?", "Haan ji.", "pain", "knee", "right"),
        ("Any numbness in your left hand?", "Sometimes.", "numbness", "hand", "left"),
        ("Is there swelling in your right ankle?", "A little.", "swelling", "ankle", "right"),
        (
            "Kya aapko chakkar aate hain?",
            "Haan, subah uthte waqt.",
            "dizziness",
            None,
            "unspecified",
        ),
        ("Do you feel weakness in both legs?", "Definitely.", "weakness", "leg", "bilateral"),
        (
            "Have you had low back pain this week?",
            "Yep, constantly.",
            "low back pain",
            "lower_back",
            "unspecified",
        ),
        ("Kya gardan mein akad hai?", "Ji haan, thora.", "stiffness", "neck", "unspecified"),
        ("Any tingling in your right wrist?", "Yes.", "tingling", "wrist", "right"),
        (
            "Does your left knee buckle on stairs?",
            "Yeah, sometimes.",
            "joint instability",
            "knee",
            "left",
        ),
        ("Are you having trouble swallowing?", "Yes, a bit.", "dysphagia", "throat", "unspecified"),
        ("Kya bayein kandhe mein sujan hai?", "Haan.", "swelling", "shoulder", "left"),
        (
            "Do you get spasms in your lower back?",
            "Sure do, mostly at night.",
            "muscle spasm",
            "lower_back",
            "unspecified",
        ),
        (
            "Any burning in your right foot?",
            "Yes, every evening.",
            "burning sensation",
            "foot",
            "right",
        ),
        ("Kya kamar mein dard rehta hai?", "Bilkul.", "pain", "lower_back", "unspecified"),
        ("Have you noticed trouble walking?", "Yes.", "gait abnormality", None, "unspecified"),
        ("Is there soreness in your left elbow?", "Yep.", "pain", "elbow", "left"),
        ("Any pins and needles in your arm?", "A little.", "paresthesia", "arm", "unspecified"),
        (
            "Kya takhna mein jalan hoti hai?",
            "Haan ji.",
            "burning sensation",
            "ankle",
            "unspecified",
        ),
        ("Do you have dizziness in the shower?", "Sometimes.", "dizziness", None, "unspecified"),
        ("Any sharp pain in your right hip?", "Yes, always when sitting.", "pain", "hip", "right"),
        ("Kya haath sunn hota hai?", "Thora.", "numbness", None, "unspecified"),
        ("Are you feeling generalized weakness?", "Yes.", "weakness", None, "unspecified"),
        ("Any neck pain when looking up?", "Yeah.", "pain", "neck", "unspecified"),
    ]
    for i, (q_txt, a_txt, canon, site, lat) in enumerate(q_aff_pairs, start=1):
        cases.append(
            {
                "id": f"cross_turn_pending_affirmed_{i:02d}",
                "bucket": "cross_turn_pending_affirmed",
                "turns": [
                    {
                        "speaker": 0,
                        "role": "clinician",
                        "start_ms": 0,
                        "end_ms": 1000,
                        "text": q_txt,
                    },
                    {
                        "speaker": 1,
                        "role": "patient",
                        "start_ms": 1200,
                        "end_ms": 2200,
                        "text": a_txt,
                    },
                ],
                "expected": [
                    {
                        "canonical": canon,
                        "body_site": site,
                        "laterality": lat,
                        "ctx_status": "affirmed",
                        "experiencer": "patient",
                        "eligible": True,
                    }
                ],
            }
        )

    # -------------------------------------------------------------------------
    # Bucket 5: compound_contrastive_answer (25 cases — Safeguard #6!)
    # -------------------------------------------------------------------------
    compound_cases: list[
        tuple[str, str, tuple[str, str | None, str], tuple[str, str | None, str]]
    ] = [
        (
            "Any numbness in your leg?",
            "No numbness, just aching in my right knee.",
            ("numbness", "leg", "negated"),
            ("pain", "knee", "affirmed"),
        ),
        (
            "Any tingling in your arm?",
            "No, nothing like that, but my left shoulder hurts.",
            ("tingling", "arm", "negated"),
            ("pain", "shoulder", "affirmed"),
        ),
        (
            "Kya taang sunn hoti hai?",
            "Nahi, bas dahine ghutne mein dard hai.",
            ("numbness", "leg", "negated"),
            ("pain", "knee", "affirmed"),
        ),
        (
            "Any swelling or stiffness in your knee?",
            "No swelling, just stiffness in my right knee.",
            ("swelling", "knee", "negated"),
            ("stiffness", "knee", "affirmed"),
        ),
        (
            "Do you have fever?",
            "No fever, lekin kamar mein dard hai.",
            ("fever", None, "negated"),
            ("pain", "lower_back", "affirmed"),
        ),
        (
            "Any chest pain?",
            "Nope, except stiffness in my neck.",
            ("chest pain", "chest", "negated"),
            ("stiffness", "neck", "affirmed"),
        ),
        (
            "Kya chakkar aate hain?",
            "Nahi, sirf gardan mein khinchao hai.",
            ("dizziness", None, "negated"),
            ("muscle strain", "neck", "affirmed"),
        ),
        (
            "Any weakness in your hand?",
            "No weakness, though my right wrist aches.",
            ("weakness", "hand", "negated"),
            ("pain", "wrist", "affirmed"),
        ),
        (
            "Kya sujan hai?",
            "Nahin, magar bayein takhna mein jalan hai.",
            ("swelling", None, "negated"),
            ("burning sensation", "ankle", "affirmed"),
        ),
        (
            "Any dizziness today?",
            "No, just low back pain.",
            ("dizziness", None, "negated"),
            ("low back pain", "lower_back", "affirmed"),
        ),
        (
            "Do you have trouble swallowing?",
            "No, however my neck hurts.",
            ("dysphagia", "throat", "negated"),
            ("pain", "neck", "affirmed"),
        ),
        (
            "Any burning in your foot?",
            "No burning, bas right ankle sujan.",
            ("burning sensation", "foot", "negated"),
            ("swelling", "ankle", "affirmed"),
        ),
        (
            "Kya bazu mein kamzori hai?",
            "Nahi, lekin seedhe kandhe mein dard hai.",
            ("weakness", "arm", "negated"),
            ("pain", "shoulder", "affirmed"),
        ),
        (
            "Any spasms in your neck?",
            "Nope, just soreness in my lower back.",
            ("muscle spasm", "neck", "negated"),
            ("pain", "lower_back", "affirmed"),
        ),
        (
            "Any numbness in your foot?",
            "No, sirf left knee akad.",
            ("numbness", "foot", "negated"),
            ("stiffness", "knee", "affirmed"),
        ),
        (
            "Do you feel shortness of breath?",
            "No, but my right hip hurts.",
            ("dyspnea", "chest", "negated"),
            ("pain", "hip", "affirmed"),
        ),
        (
            "Any slurred speech?",
            "No, though I have dizziness.",
            ("dysarthria", None, "negated"),
            ("dizziness", None, "affirmed"),
        ),
        (
            "Kya bukhar ya fever hai?",
            "Nahi, bas ghutna mein sujan hai.",
            ("fever", None, "negated"),
            ("swelling", "knee", "affirmed"),
        ),
        (
            "Any tingling in your wrist?",
            "Not at all, except sharp pain in my elbow.",
            ("tingling", "wrist", "negated"),
            ("pain", "elbow", "affirmed"),
        ),
        (
            "Any knee locking up?",
            "No locking up, just swelling in my left knee.",
            ("joint locking", "knee", "negated"),
            ("swelling", "knee", "affirmed"),
        ),
        (
            "Kya jalan hoti hai?",
            "Nahi, magar kamar mein akad hai.",
            ("burning sensation", None, "negated"),
            ("stiffness", "lower_back", "affirmed"),
        ),
        (
            "Any balance issues or losing balance?",
            "No, just weakness in my right leg.",
            ("balance impairment", None, "negated"),
            ("weakness", "leg", "affirmed"),
        ),
        (
            "Any hip stiffness?",
            "Nope, lekin right ghutna dard.",
            ("stiffness", "hip", "negated"),
            ("pain", "knee", "affirmed"),
        ),
        (
            "Do you have pins and needles?",
            "No, just aching in my left shoulder.",
            ("paresthesia", None, "negated"),
            ("pain", "shoulder", "affirmed"),
        ),
        (
            "Kya nigalnay mein mushkil hai?",
            "Nahi, sirf gardan mein dard hai.",
            ("dysphagia", "throat", "negated"),
            ("pain", "neck", "affirmed"),
        ),
    ]
    for i, (q_txt, a_txt, neg_item, aff_item) in enumerate(compound_cases, start=1):
        cases.append(
            {
                "id": f"compound_contrastive_{i:02d}",
                "bucket": "compound_contrastive_answer",
                "turns": [
                    {
                        "speaker": 0,
                        "role": "clinician",
                        "start_ms": 0,
                        "end_ms": 1000,
                        "text": q_txt,
                    },
                    {
                        "speaker": 1,
                        "role": "patient",
                        "start_ms": 1200,
                        "end_ms": 2600,
                        "text": a_txt,
                    },
                ],
                "expected": [
                    {
                        "canonical": neg_item[0],
                        "body_site": neg_item[1],
                        "ctx_status": neg_item[2],
                        "experiencer": "patient",
                        "eligible": False,
                    },
                    {
                        "canonical": aff_item[0],
                        "body_site": aff_item[1],
                        "ctx_status": aff_item[2],
                        "experiencer": "patient",
                        "eligible": True,
                    },
                ],
            }
        )

    # -------------------------------------------------------------------------
    # Bucket 6: family_and_historical (25 cases — non-eligible Z-code findings)
    # -------------------------------------------------------------------------
    fam_hist_cases: list[tuple[list[dict[str, Any]], str, str, str]] = [
        (
            [
                {
                    "speaker": 0,
                    "role": "clinician",
                    "start_ms": 0,
                    "end_ms": 1000,
                    "text": "Does anyone in your family have arthritis?",
                },
                {
                    "speaker": 1,
                    "role": "patient",
                    "start_ms": 1200,
                    "end_ms": 2000,
                    "text": "My mother does.",
                },
            ],
            "arthritis",
            "affirmed",
            "family",
        ),
        (
            [
                {
                    "speaker": 0,
                    "role": "clinician",
                    "start_ms": 0,
                    "end_ms": 1000,
                    "text": "Does diabetes run in your family?",
                },
                {
                    "speaker": 1,
                    "role": "patient",
                    "start_ms": 1200,
                    "end_ms": 2000,
                    "text": "Yes, my father has it.",
                },
            ],
            "type 2 diabetes mellitus",
            "affirmed",
            "family",
        ),
        (
            [
                {
                    "speaker": 1,
                    "role": "patient",
                    "start_ms": 0,
                    "end_ms": 1500,
                    "text": "My mother has rheumatoid arthritis.",
                }
            ],
            "rheumatoid arthritis",
            "affirmed",
            "family",
        ),
        (
            [
                {
                    "speaker": 1,
                    "role": "patient",
                    "start_ms": 0,
                    "end_ms": 1500,
                    "text": "Meri ammi ko arthritis hai.",
                }
            ],
            "arthritis",
            "affirmed",
            "family",
        ),
        (
            [
                {
                    "speaker": 1,
                    "role": "patient",
                    "start_ms": 0,
                    "end_ms": 1500,
                    "text": "Abbu ko diabetes aur hypertension hai.",
                }
            ],
            "type 2 diabetes mellitus",
            "affirmed",
            "family",
        ),
        (
            [
                {
                    "speaker": 1,
                    "role": "patient",
                    "start_ms": 0,
                    "end_ms": 1500,
                    "text": "My dad had a stroke.",
                }
            ],
            "cerebrovascular accident",
            "affirmed",
            "family",
        ),
        (
            [
                {
                    "speaker": 1,
                    "role": "patient",
                    "start_ms": 0,
                    "end_ms": 1500,
                    "text": "Family history of osteoarthritis.",
                }
            ],
            "osteoarthritis",
            "affirmed",
            "family",
        ),
        (
            [
                {
                    "speaker": 1,
                    "role": "patient",
                    "start_ms": 0,
                    "end_ms": 1500,
                    "text": "My sister has carpal tunnel syndrome.",
                }
            ],
            "carpal tunnel syndrome",
            "affirmed",
            "family",
        ),
        (
            [
                {
                    "speaker": 1,
                    "role": "patient",
                    "start_ms": 0,
                    "end_ms": 1500,
                    "text": "My brother has sciatica.",
                }
            ],
            "sciatica",
            "affirmed",
            "family",
        ),
        (
            [
                {
                    "speaker": 1,
                    "role": "patient",
                    "start_ms": 0,
                    "end_ms": 1500,
                    "text": "Walid ko high blood pressure hai.",
                }
            ],
            "hypertension",
            "affirmed",
            "family",
        ),
        (
            [
                {
                    "speaker": 1,
                    "role": "patient",
                    "start_ms": 0,
                    "end_ms": 1500,
                    "text": "I had ACL surgery 5 years ago.",
                }
            ],
            "acl reconstruction",
            "historical",
            "patient",
        ),
        (
            [
                {
                    "speaker": 1,
                    "role": "patient",
                    "start_ms": 0,
                    "end_ms": 1500,
                    "text": "History of ankle sprain in college.",
                }
            ],
            "ankle sprain",
            "historical",
            "patient",
        ),
        (
            [
                {
                    "speaker": 1,
                    "role": "patient",
                    "start_ms": 0,
                    "end_ms": 1500,
                    "text": "I had plantar fasciitis two years ago.",
                }
            ],
            "plantar fasciitis",
            "historical",
            "patient",
        ),
        (
            [
                {
                    "speaker": 1,
                    "role": "patient",
                    "start_ms": 0,
                    "end_ms": 1500,
                    "text": "Previously treated for frozen shoulder.",
                }
            ],
            "adhesive capsulitis",
            "historical",
            "patient",
        ),
        (
            [
                {
                    "speaker": 1,
                    "role": "patient",
                    "start_ms": 0,
                    "end_ms": 1500,
                    "text": "Had a meniscus tear back in 2019.",
                }
            ],
            "meniscus tear",
            "historical",
            "patient",
        ),
        (
            [
                {
                    "speaker": 1,
                    "role": "patient",
                    "start_ms": 0,
                    "end_ms": 1500,
                    "text": "History of vertigo in the past.",
                }
            ],
            "dizziness",
            "historical",
            "patient",
        ),
        (
            [
                {
                    "speaker": 1,
                    "role": "patient",
                    "start_ms": 0,
                    "end_ms": 1500,
                    "text": "Used to get sciatica years ago.",
                }
            ],
            "sciatica",
            "historical",
            "patient",
        ),
        (
            [
                {
                    "speaker": 1,
                    "role": "patient",
                    "start_ms": 0,
                    "end_ms": 1500,
                    "text": "Kandha mein purana bursitis tha.",
                }
            ],
            "bursitis",
            "historical",
            "patient",
        ),
        (
            [
                {
                    "speaker": 1,
                    "role": "patient",
                    "start_ms": 0,
                    "end_ms": 1500,
                    "text": "Pehle tha kamar mein khinchao.",
                }
            ],
            "muscle strain",
            "historical",
            "patient",
        ),
        (
            [
                {
                    "speaker": 1,
                    "role": "patient",
                    "start_ms": 0,
                    "end_ms": 1500,
                    "text": "Had wrist tendinitis 6 months ago.",
                }
            ],
            "tendinitis",
            "historical",
            "patient",
        ),
        (
            [
                {
                    "speaker": 1,
                    "role": "patient",
                    "start_ms": 0,
                    "end_ms": 1500,
                    "text": "Childhood history of sprain.",
                }
            ],
            "sprain",
            "historical",
            "patient",
        ),
        (
            [
                {
                    "speaker": 1,
                    "role": "patient",
                    "start_ms": 0,
                    "end_ms": 1500,
                    "text": "My grandmother has neuropathy.",
                }
            ],
            "neuropathy",
            "affirmed",
            "family",
        ),
        (
            [
                {
                    "speaker": 1,
                    "role": "patient",
                    "start_ms": 0,
                    "end_ms": 1500,
                    "text": "History of rotator cuff tear in 2020.",
                }
            ],
            "rotator cuff tear",
            "historical",
            "patient",
        ),
        (
            [
                {
                    "speaker": 1,
                    "role": "patient",
                    "start_ms": 0,
                    "end_ms": 1500,
                    "text": "My grandfather had aphasia.",
                }
            ],
            "aphasia",
            "affirmed",
            "family",
        ),
        (
            [
                {
                    "speaker": 1,
                    "role": "patient",
                    "start_ms": 0,
                    "end_ms": 1500,
                    "text": "Had cervicalgia 3 years ago.",
                }
            ],
            "neck pain",
            "historical",
            "patient",
        ),
    ]
    for i, (turns, canon, status_str, exp_str) in enumerate(fam_hist_cases, start=1):
        cases.append(
            {
                "id": f"family_and_historical_{i:02d}",
                "bucket": "family_and_historical",
                "turns": turns,
                "expected": [
                    {
                        "canonical": canon,
                        "ctx_status": status_str,
                        "experiencer": exp_str,
                        "eligible": False,
                    }
                ],
            }
        )

    # -------------------------------------------------------------------------
    # Bucket 7: hypothetical_and_uncertain (25 cases — if/watch-for/timeout)
    # -------------------------------------------------------------------------
    hyp_unc_cases: list[tuple[list[dict[str, Any]], str, str]] = [
        (
            [
                {
                    "speaker": 0,
                    "role": "clinician",
                    "start_ms": 0,
                    "end_ms": 1500,
                    "text": "Call us if swelling increases tonight.",
                }
            ],
            "swelling",
            "hypothetical",
        ),
        (
            [
                {
                    "speaker": 0,
                    "role": "clinician",
                    "start_ms": 0,
                    "end_ms": 1500,
                    "text": "Stop the exercise if you feel dizziness.",
                }
            ],
            "dizziness",
            "hypothetical",
        ),
        (
            [
                {
                    "speaker": 0,
                    "role": "clinician",
                    "start_ms": 0,
                    "end_ms": 1500,
                    "text": "Watch out for numbness in your foot.",
                }
            ],
            "numbness",
            "hypothetical",
        ),
        (
            [
                {
                    "speaker": 0,
                    "role": "clinician",
                    "start_ms": 0,
                    "end_ms": 1500,
                    "text": "Return if chest pain develops.",
                }
            ],
            "chest pain",
            "hypothetical",
        ),
        (
            [
                {
                    "speaker": 1,
                    "role": "patient",
                    "start_ms": 0,
                    "end_ms": 1500,
                    "text": "Agar ghutna mein dard barh jaye toh bataunga.",
                }
            ],
            "pain",
            "hypothetical",
        ),
        (
            [
                {
                    "speaker": 0,
                    "role": "clinician",
                    "start_ms": 0,
                    "end_ms": 1500,
                    "text": "Should you develop fever, pause therapy.",
                }
            ],
            "fever",
            "hypothetical",
        ),
        (
            [
                {
                    "speaker": 0,
                    "role": "clinician",
                    "start_ms": 0,
                    "end_ms": 1500,
                    "text": "In case tingling spreads down the arm, let me know.",
                }
            ],
            "tingling",
            "hypothetical",
        ),
        (
            [
                {
                    "speaker": 1,
                    "role": "patient",
                    "start_ms": 0,
                    "end_ms": 1500,
                    "text": "It would hurt if I sprinted.",
                }
            ],
            "pain",
            "hypothetical",
        ),
        (
            [
                {
                    "speaker": 0,
                    "role": "clinician",
                    "start_ms": 0,
                    "end_ms": 1500,
                    "text": "Agar chakkar aaye toh baith jana.",
                }
            ],
            "dizziness",
            "hypothetical",
        ),
        (
            [
                {
                    "speaker": 0,
                    "role": "clinician",
                    "start_ms": 0,
                    "end_ms": 1500,
                    "text": "Watch for shortness of breath.",
                }
            ],
            "dyspnea",
            "hypothetical",
        ),
        (
            [
                {
                    "speaker": 1,
                    "role": "patient",
                    "start_ms": 0,
                    "end_ms": 1500,
                    "text": "Maybe a little bursitis in my hip.",
                }
            ],
            "bursitis",
            "uncertain",
        ),
        (
            [
                {
                    "speaker": 1,
                    "role": "patient",
                    "start_ms": 0,
                    "end_ms": 1500,
                    "text": "Not sure about numbness in my toes.",
                }
            ],
            "numbness",
            "uncertain",
        ),
        (
            [
                {
                    "speaker": 1,
                    "role": "patient",
                    "start_ms": 0,
                    "end_ms": 1500,
                    "text": "Shayad kandhe mein khinchao hai.",
                }
            ],
            "muscle strain",
            "uncertain",
        ),
        (
            [
                {
                    "speaker": 1,
                    "role": "patient",
                    "start_ms": 0,
                    "end_ms": 1500,
                    "text": "Pata nahi sujan hai ya nahi.",
                }
            ],
            "swelling",
            "uncertain",
        ),
        (
            [
                {
                    "speaker": 1,
                    "role": "patient",
                    "start_ms": 0,
                    "end_ms": 1500,
                    "text": "Could be sciatica in my back.",
                }
            ],
            "sciatica",
            "uncertain",
        ),
        (
            [
                {
                    "speaker": 1,
                    "role": "patient",
                    "start_ms": 0,
                    "end_ms": 1500,
                    "text": "Might be tendinitis in my wrist.",
                }
            ],
            "tendinitis",
            "uncertain",
        ),
        (
            [
                {
                    "speaker": 1,
                    "role": "patient",
                    "start_ms": 0,
                    "end_ms": 1500,
                    "text": "Hard to tell about stiffness.",
                }
            ],
            "stiffness",
            "uncertain",
        ),
        (
            [
                {
                    "speaker": 1,
                    "role": "patient",
                    "start_ms": 0,
                    "end_ms": 1500,
                    "text": "Possibly mild vertigo.",
                }
            ],
            "dizziness",
            "uncertain",
        ),
        # Pending question expiring after > 20,000 ms silence!
        (
            [
                {
                    "speaker": 0,
                    "role": "clinician",
                    "start_ms": 0,
                    "end_ms": 1000,
                    "text": "Any tingling in your foot?",
                },
                {
                    "speaker": 1,
                    "role": "patient",
                    "start_ms": 22500,
                    "end_ms": 23500,
                    "text": "Sorry, what did you ask?",
                },
            ],
            "tingling",
            "uncertain",
        ),
        # Pending question remaining unclear across 2 patient turns -> UNCERTAIN!
        (
            [
                {
                    "speaker": 0,
                    "role": "clinician",
                    "start_ms": 0,
                    "end_ms": 1000,
                    "text": "Any weakness in your hand?",
                },
                {
                    "speaker": 1,
                    "role": "patient",
                    "start_ms": 1200,
                    "end_ms": 2000,
                    "text": "Well let me think.",
                },
                {
                    "speaker": 1,
                    "role": "patient",
                    "start_ms": 2500,
                    "end_ms": 3500,
                    "text": "I mostly work at a desk.",
                },
            ],
            "weakness",
            "uncertain",
        ),
        (
            [
                {
                    "speaker": 1,
                    "role": "patient",
                    "start_ms": 0,
                    "end_ms": 1500,
                    "text": "Suspected meniscus tear.",
                }
            ],
            "meniscus tear",
            "uncertain",
        ),
        (
            [
                {
                    "speaker": 1,
                    "role": "patient",
                    "start_ms": 0,
                    "end_ms": 1500,
                    "text": "Unsure about ankle swelling.",
                }
            ],
            "swelling",
            "uncertain",
        ),
        (
            [
                {
                    "speaker": 0,
                    "role": "clinician",
                    "start_ms": 0,
                    "end_ms": 1500,
                    "text": "Call the clinic if weakness appears.",
                }
            ],
            "weakness",
            "hypothetical",
        ),
        (
            [
                {
                    "speaker": 1,
                    "role": "patient",
                    "start_ms": 0,
                    "end_ms": 1500,
                    "text": "Shayad halka fever hai.",
                }
            ],
            "fever",
            "uncertain",
        ),
        (
            [
                {
                    "speaker": 1,
                    "role": "patient",
                    "start_ms": 0,
                    "end_ms": 1500,
                    "text": "Wonder if carpal tunnel is starting.",
                }
            ],
            "carpal tunnel syndrome",
            "uncertain",
        ),
    ]
    for i, (turns, canon, status_str) in enumerate(hyp_unc_cases, start=1):
        cases.append(
            {
                "id": f"hypothetical_and_uncertain_{i:02d}",
                "bucket": "hypothetical_and_uncertain",
                "turns": turns,
                "expected": [
                    {
                        "canonical": canon,
                        "ctx_status": status_str,
                        "experiencer": "patient",
                        "eligible": False,
                    }
                ],
            }
        )

    # -------------------------------------------------------------------------
    # Bucket 8: self_correction_and_late_negation (25 cases — 2-turn repair)
    # -------------------------------------------------------------------------
    repair_cases: list[tuple[str, str, str, str | None, str, str, bool]] = [
        (
            "My right knee aches going down stairs.",
            "Sorry, I mean my left knee.",
            "pain",
            "knee",
            "left",
            "affirmed",
            True,
        ),
        (
            "My left shoulder has sharp pain.",
            "Actually, my right shoulder.",
            "pain",
            "shoulder",
            "right",
            "affirmed",
            True,
        ),
        (
            "Swelling in my right ankle.",
            "Wait, no, the other ankle.",
            "swelling",
            "ankle",
            "left",
            "affirmed",
            True,
        ),
        (
            "Numbness in my left wrist.",
            "My bad, the other one.",
            "numbness",
            "wrist",
            "right",
            "affirmed",
            True,
        ),
        (
            "Seedhe ghutne mein dard hai.",
            "Sorry, mera matlab ulte ghutne mein.",
            "pain",
            "knee",
            "left",
            "affirmed",
            True,
        ),
        (
            "Bayein kandhe mein sujan hai.",
            "Galti se kaha, dahine kandhe mein.",
            "swelling",
            "shoulder",
            "right",
            "affirmed",
            True,
        ),
        (
            "Stiffness in my right hip.",
            "I meant not the right, the left hip.",
            "stiffness",
            "hip",
            "left",
            "affirmed",
            True,
        ),
        (
            "Burning in my left foot.",
            "Correction, my right foot.",
            "burning sensation",
            "foot",
            "right",
            "affirmed",
            True,
        ),
        (
            "Weakness in my right leg.",
            "Sorry, the other leg.",
            "weakness",
            "leg",
            "left",
            "affirmed",
            True,
        ),
        (
            "Tingling in my right hand.",
            "Wait, I mean left hand.",
            "tingling",
            "hand",
            "left",
            "affirmed",
            True,
        ),
        (
            "Dahine takhna mein jalan hai.",
            "Mera matlab baya takhna.",
            "burning sensation",
            "ankle",
            "left",
            "affirmed",
            True,
        ),
        (
            "Sharp pain in my left elbow.",
            "Actually the other side.",
            "pain",
            "elbow",
            "right",
            "affirmed",
            True,
        ),
        (
            "My right arm has pins and needles.",
            "Sorry, I meant left arm.",
            "paresthesia",
            "arm",
            "left",
            "affirmed",
            True,
        ),
        # Late negations (within single turn OR 2nd turn retraction)
        (
            "I had knee pain last month.",
            "Actually it went away and doesn't hurt anymore.",
            "pain",
            "knee",
            "unspecified",
            "negated",
            False,
        ),
        (
            "There was swelling in my ankle.",
            "Actually it is completely gone now.",
            "swelling",
            "ankle",
            "unspecified",
            "negated",
            False,
        ),
        (
            "Kamar mein dard tha.",
            "Ab nahi hai, khatam ho gaya.",
            "pain",
            "lower_back",
            "unspecified",
            "negated",
            False,
        ),
        (
            "My neck had stiffness.",
            "Actually it went away.",
            "stiffness",
            "neck",
            "unspecified",
            "negated",
            False,
        ),
        (
            "Right wrist had burning.",
            "Doesn't hurt anymore, gone now.",
            "burning sensation",
            "wrist",
            "right",
            "negated",
            False,
        ),
        (
            "Ghutna mein sujan thi.",
            "Actually ab nahi hai.",
            "swelling",
            "knee",
            "unspecified",
            "negated",
            False,
        ),
        (
            "My left hip had soreness.",
            "Sorry, I mean my right hip.",
            "pain",
            "hip",
            "right",
            "affirmed",
            True,
        ),
        (
            "Left knee keeps locking up.",
            "Wait, the other knee.",
            "joint locking",
            "knee",
            "right",
            "affirmed",
            True,
        ),
        (
            "My right shoulder has stiffness.",
            "Actually, left shoulder.",
            "stiffness",
            "shoulder",
            "left",
            "affirmed",
            True,
        ),
        (
            "Ulte bazu mein sunn hai.",
            "Sorry, seedhe bazu mein.",
            "numbness",
            "arm",
            "right",
            "affirmed",
            True,
        ),
        (
            "Soreness in my right ankle.",
            "I mean my left ankle.",
            "pain",
            "ankle",
            "left",
            "affirmed",
            True,
        ),
        (
            "Sharp pain in my shoulder.",
            "No longer hurts, went away.",
            "pain",
            "shoulder",
            "unspecified",
            "negated",
            False,
        ),
    ]
    for i, (t1, t2, canon, site, lat, status_str, elig) in enumerate(repair_cases, start=1):
        cases.append(
            {
                "id": f"self_correction_{i:02d}",
                "bucket": "self_correction_and_late_negation",
                "turns": [
                    {"speaker": 1, "role": "patient", "start_ms": 0, "end_ms": 1200, "text": t1},
                    {"speaker": 1, "role": "patient", "start_ms": 1400, "end_ms": 2600, "text": t2},
                ],
                "expected": [
                    {
                        "canonical": canon,
                        "body_site": site,
                        "laterality": lat,
                        "ctx_status": status_str,
                        "experiencer": "patient",
                        "eligible": elig,
                    }
                ],
            }
        )

    assert len(cases) == 200, f"Expected exactly 200 cases, built {len(cases)}"
    return cases


def write_challenge_jsonl(path: Path = DEFAULT_CHALLENGE_PATH) -> int:
    cases = build_stratified_200_cases()
    lines = [json.dumps(c, ensure_ascii=False) for c in cases]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return len(cases)


def _final_entities_from_state(state: SessionStateSnapshot) -> list[ResolvedEntity]:
    """Collect final resolved (non-QUERIED, non-SERVICE) findings across all turns."""
    out: list[ResolvedEntity] = []
    for seg in state.recent_segments:
        for raw_ent in seg.entities:
            ent = ResolvedEntity.from_dict(raw_ent)
            if ent.label in {"PROBLEM", "SYMPTOM"} and ent.ctx_status.value != "queried":
                out.append(ent)
    return out


def _entity_matches_expectation(pred: ResolvedEntity, exp: dict[str, Any]) -> bool:
    if pred.canonical != exp["canonical"]:
        return False
    if pred.ctx_status.value != exp["ctx_status"]:
        return False
    if pred.experiencer != exp["experiencer"]:
        return False
    if pred.eligible != bool(exp["eligible"]):
        return False
    if "body_site" in exp and exp["body_site"] is not None and pred.body_site != exp["body_site"]:
        return False
    return not ("laterality" in exp and pred.laterality != exp["laterality"])


def evaluate_challenge_suite(path: Path = DEFAULT_CHALLENGE_PATH) -> ContextEvalReport:
    """Evaluate all 200 items from `challenge_context.jsonl` and compute macro-F1 + latency."""
    if not path.exists():
        write_challenge_jsonl(path)

    cases = [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    ner = FastClinicalNERExtractor()
    redactor = SessionPhiRedactor()
    session_dek = b"\x22" * 32

    tp: Counter[str] = Counter()
    fp: Counter[str] = Counter()
    fn: Counter[str] = Counter()
    support: Counter[str] = Counter()

    bucket_totals: Counter[str] = Counter()
    bucket_hits: Counter[str] = Counter()
    latencies_ms: list[float] = []
    failures: list[dict[str, Any]] = []
    exact_matches = 0

    for idx, case in enumerate(cases, start=1):
        session_id = uuid7_from_ms(1_700_000_000_000 + idx)
        state = SessionStateSnapshot(session_id=str(session_id))

        for t_idx, turn in enumerate(case["turns"], start=1):
            seg = HydratedSegment(
                segment_id=uuid7_from_ms(1_700_000_000_000 + idx * 10 + t_idx),
                session_id=session_id,
                seq=t_idx,
                speaker=int(turn["speaker"]),
                role=str(turn["role"]),
                start_ms=int(turn["start_ms"]),
                end_ms=int(turn["end_ms"]),
                text_redacted=str(turn["text"]),
            )
            t0 = time.perf_counter()
            res = run_phase4_turn_sync(
                segment=seg,
                state=state,
                session_dek=session_dek,
                redactor=redactor,
                ner=ner,
                fence_token=1,
                quiet_mode=False,
            )
            latencies_ms.append((time.perf_counter() - t0) * 1_000.0)
            state = res.updated_state

        preds = _final_entities_from_state(state)
        expected_list: list[dict[str, Any]] = case["expected"]
        used_preds: set[int] = set()
        case_ok = True

        for exp in expected_list:
            exp_cls = str(exp["ctx_status"])
            support[exp_cls] += 1
            match_idx = next(
                (
                    p_i
                    for p_i, p in enumerate(preds)
                    if p_i not in used_preds and _entity_matches_expectation(p, exp)
                ),
                None,
            )
            if match_idx is not None:
                used_preds.add(match_idx)
                tp[exp_cls] += 1
            else:
                fn[exp_cls] += 1
                case_ok = False

        for p_i, p in enumerate(preds):
            if p_i not in used_preds:
                fp[p.ctx_status.value] += 1
                case_ok = False

        bucket = str(case["bucket"])
        bucket_totals[bucket] += 1
        if case_ok:
            exact_matches += 1
            bucket_hits[bucket] += 1
        else:
            failures.append(
                {
                    "id": case["id"],
                    "bucket": bucket,
                    "expected": expected_list,
                    "predicted": [p.to_dict() for p in preds],
                }
            )

    per_class: dict[str, ClassMetrics] = {}
    for cls_name in EVAL_CLASSES:
        c_tp = tp[cls_name]
        c_fp = fp[cls_name]
        c_fn = fn[cls_name]
        prec = c_tp / (c_tp + c_fp) if (c_tp + c_fp) > 0 else 1.0
        rec = c_tp / (c_tp + c_fn) if (c_tp + c_fn) > 0 else 1.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        per_class[cls_name] = ClassMetrics(
            precision=round(prec, 4),
            recall=round(rec, 4),
            f1=round(f1, 4),
            support=support[cls_name],
        )

    macro_f1 = round(sum(m.f1 for m in per_class.values()) / len(EVAL_CLASSES), 4)
    bucket_acc = {b: round(bucket_hits[b] / bucket_totals[b], 4) for b in sorted(bucket_totals)}
    latencies_ms.sort()
    p95_idx = min(len(latencies_ms) - 1, int(len(latencies_ms) * 0.95))
    p95_ms = round(latencies_ms[p95_idx], 3) if latencies_ms else 0.0

    return ContextEvalReport(
        total_cases=len(cases),
        exact_case_matches=exact_matches,
        case_accuracy=round(exact_matches / len(cases), 4),
        macro_f1=macro_f1,
        per_class=per_class,
        bucket_accuracy=bucket_acc,
        p95_turn_ms=p95_ms,
        failures=failures,
    )


def _cli() -> None:
    parser = argparse.ArgumentParser(description="Run Anamnesis Phase 4 Context Benchmark.")
    parser.add_argument(
        "--write-jsonl",
        action="store_true",
        help="Regenerate eval/challenge_context.jsonl before evaluating.",
    )
    args = parser.parse_args()
    if args.write_jsonl or not DEFAULT_CHALLENGE_PATH.exists():
        count = write_challenge_jsonl(DEFAULT_CHALLENGE_PATH)
        print(f"Wrote {count} stratified dialogue items to {DEFAULT_CHALLENGE_PATH}")

    rep = evaluate_challenge_suite(DEFAULT_CHALLENGE_PATH)
    print(
        f"Context Benchmark | cases={rep.exact_case_matches}/{rep.total_cases} "
        f"({rep.case_accuracy * 100:.1f}%) | macro_f1={rep.macro_f1:.4f} "
        f"| p95_turn_ms={rep.p95_turn_ms:.3f}ms"
    )
    for cls_name, m in rep.per_class.items():
        print(
            f"  class={cls_name:<13} P={m.precision:.3f} R={m.recall:.3f} "
            f"F1={m.f1:.3f} (n={m.support})"
        )
    for bucket, acc in rep.bucket_accuracy.items():
        print(f"  bucket={bucket:<34} acc={acc * 100:.1f}%")


if __name__ == "__main__":
    _cli()
