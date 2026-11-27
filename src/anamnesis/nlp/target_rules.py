"""Curated clinical, conversational, PT/OT/SLP service, and Roman-Urdu target lexicons."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

EntityLabel = Literal["PROBLEM", "SYMPTOM", "BODY_SITE", "LATERALITY", "SERVICE"]
LateralityValue = Literal["right", "left", "bilateral", "unspecified"]


@dataclass(frozen=True, slots=True)
class TargetPattern:
    """Phrase rule mapping surface phrases to structured clinical concepts & qualifiers."""

    phrase: str
    label: EntityLabel
    canonical: str
    default_body_site: str | None = None
    default_laterality: LateralityValue = "unspecified"
    source: Literal["model", "rule"] = "rule"


# 1. Statistical/Lexicon Biomedical Conditions & Diseases (source="model" baseline)
BIOMEDICAL_PROBLEM_PATTERNS: tuple[TargetPattern, ...] = (
    TargetPattern("osteoarthritis", "PROBLEM", "osteoarthritis", source="model"),
    TargetPattern("rheumatoid arthritis", "PROBLEM", "rheumatoid arthritis", source="model"),
    TargetPattern("arthritis", "PROBLEM", "arthritis", source="model"),
    TargetPattern("rotator cuff tear", "PROBLEM", "rotator cuff tear", "shoulder", source="model"),
    TargetPattern("rotator cuff", "PROBLEM", "rotator cuff syndrome", "shoulder", source="model"),
    TargetPattern("meniscus tear", "PROBLEM", "meniscus tear", "knee", source="model"),
    TargetPattern("acl tear", "PROBLEM", "anterior cruciate ligament tear", "knee", source="model"),
    TargetPattern("acl surgery", "PROBLEM", "acl reconstruction", "knee", source="model"),
    TargetPattern(
        "carpal tunnel syndrome", "PROBLEM", "carpal tunnel syndrome", "wrist", source="model"
    ),
    TargetPattern("carpal tunnel", "PROBLEM", "carpal tunnel syndrome", "wrist", source="model"),
    TargetPattern("plantar fasciitis", "PROBLEM", "plantar fasciitis", "foot", source="model"),
    TargetPattern("sciatica", "PROBLEM", "sciatica", "lower_back", source="model"),
    TargetPattern("radiculopathy", "PROBLEM", "radiculopathy", source="model"),
    TargetPattern("cervicalgia", "PROBLEM", "neck pain", "neck", source="model"),
    TargetPattern("dysphagia", "PROBLEM", "dysphagia", "throat", source="model"),
    TargetPattern("aphasia", "PROBLEM", "aphasia", source="model"),
    TargetPattern("dysarthria", "PROBLEM", "dysarthria", source="model"),
    TargetPattern("vertigo", "SYMPTOM", "dizziness", source="model"),
    TargetPattern("dizziness", "SYMPTOM", "dizziness", source="model"),
    TargetPattern("lightheadedness", "SYMPTOM", "dizziness", source="model"),
    TargetPattern("diabetes", "PROBLEM", "type 2 diabetes mellitus", source="model"),
    TargetPattern("hypertension", "PROBLEM", "hypertension", source="model"),
    TargetPattern("high blood pressure", "PROBLEM", "hypertension", source="model"),
    TargetPattern("neuropathy", "PROBLEM", "neuropathy", source="model"),
    TargetPattern("ankle sprain", "PROBLEM", "ankle sprain", "ankle", source="model"),
    TargetPattern("sprain", "PROBLEM", "sprain", source="model"),
    TargetPattern("tendonitis", "PROBLEM", "tendinitis", source="model"),
    TargetPattern("tendinitis", "PROBLEM", "tendinitis", source="model"),
    TargetPattern("bursitis", "PROBLEM", "bursitis", source="model"),
    TargetPattern("frozen shoulder", "PROBLEM", "adhesive capsulitis", "shoulder", source="model"),
    TargetPattern("stroke", "PROBLEM", "cerebrovascular accident", source="model"),
)

# 2. Everyday Spoken Symptom & Bilingual Roman-Urdu Rules (TargetMatcher conversational layer)
CONVERSATIONAL_SYMPTOM_PATTERNS: tuple[TargetPattern, ...] = (
    # Multi-word everyday complaints (no medical jargon required!)
    TargetPattern("aches going down stairs", "SYMPTOM", "pain", "knee"),
    TargetPattern("hurts going down stairs", "SYMPTOM", "pain", "knee"),
    TargetPattern("hurts going up stairs", "SYMPTOM", "pain", "knee"),
    TargetPattern("can't lift my arm past here", "SYMPTOM", "limited range of motion", "shoulder"),
    TargetPattern("cannot lift my arm", "SYMPTOM", "limited range of motion", "shoulder"),
    TargetPattern("pins and needles", "SYMPTOM", "paresthesia"),
    TargetPattern("giving way", "SYMPTOM", "joint instability", "knee"),
    TargetPattern("buckling", "SYMPTOM", "joint instability", "knee"),
    TargetPattern("locking up", "SYMPTOM", "joint locking"),
    TargetPattern("trouble swallowing", "SYMPTOM", "dysphagia", "throat"),
    TargetPattern("difficulty swallowing", "SYMPTOM", "dysphagia", "throat"),
    TargetPattern("choking on liquids", "SYMPTOM", "dysphagia", "throat"),
    TargetPattern("nigalnay mein mushkil", "SYMPTOM", "dysphagia", "throat"),
    TargetPattern("word finding difficulty", "SYMPTOM", "aphasia"),
    TargetPattern("slurred speech", "SYMPTOM", "dysarthria"),
    TargetPattern("trouble walking", "SYMPTOM", "gait abnormality"),
    TargetPattern("gait instability", "SYMPTOM", "gait abnormality"),
    TargetPattern("losing balance", "SYMPTOM", "balance impairment"),
    TargetPattern("off balance", "SYMPTOM", "balance impairment"),
    TargetPattern("shortness of breath", "SYMPTOM", "dyspnea", "chest"),
    TargetPattern("chest pain", "SYMPTOM", "chest pain", "chest"),
    TargetPattern("low back pain", "SYMPTOM", "low back pain", "lower_back"),
    TargetPattern("lower back pain", "SYMPTOM", "low back pain", "lower_back"),
    TargetPattern("shooting pain", "SYMPTOM", "radicular pain"),
    TargetPattern("sharp pain", "SYMPTOM", "pain"),
    TargetPattern("throbbing", "SYMPTOM", "pain"),
    # Core single-word English symptoms
    TargetPattern("numbness", "SYMPTOM", "numbness"),
    TargetPattern("numb", "SYMPTOM", "numbness"),
    TargetPattern("tingling", "SYMPTOM", "tingling"),
    TargetPattern("swelling", "SYMPTOM", "swelling"),
    TargetPattern("swollen", "SYMPTOM", "swelling"),
    TargetPattern("stiffness", "SYMPTOM", "stiffness"),
    TargetPattern("stiff", "SYMPTOM", "stiffness"),
    TargetPattern("weakness", "SYMPTOM", "weakness"),
    TargetPattern("aching", "SYMPTOM", "pain"),
    TargetPattern("aches", "SYMPTOM", "pain"),
    TargetPattern("ache", "SYMPTOM", "pain"),
    TargetPattern("hurts", "SYMPTOM", "pain"),
    TargetPattern("hurting", "SYMPTOM", "pain"),
    TargetPattern("soreness", "SYMPTOM", "pain"),
    TargetPattern("pain", "SYMPTOM", "pain"),
    TargetPattern("limping", "SYMPTOM", "gait abnormality"),
    TargetPattern("spasm", "SYMPTOM", "muscle spasm"),
    TargetPattern("spasms", "SYMPTOM", "muscle spasm"),
    TargetPattern("burning", "SYMPTOM", "burning sensation"),
    TargetPattern("fever", "SYMPTOM", "fever"),
    # Roman-Urdu clinical symptom cues
    TargetPattern("dard", "SYMPTOM", "pain"),
    TargetPattern("sujan", "SYMPTOM", "swelling"),
    TargetPattern("chakkar", "SYMPTOM", "dizziness"),
    TargetPattern("sunn", "SYMPTOM", "numbness"),
    TargetPattern("kamzori", "SYMPTOM", "weakness"),
    TargetPattern("akad", "SYMPTOM", "stiffness"),
    TargetPattern("khinchao", "SYMPTOM", "muscle strain"),
    TargetPattern("jalan", "SYMPTOM", "burning sensation"),
)

# 3. Outpatient PT / OT / SLP Therapy Service & Exercise Rules
SERVICE_ACTIVITY_PATTERNS: tuple[TargetPattern, ...] = (
    TargetPattern("therapeutic exercise", "SERVICE", "therapeutic_exercise"),
    TargetPattern("therex", "SERVICE", "therapeutic_exercise"),
    TargetPattern("quad sets", "SERVICE", "therapeutic_exercise", "knee"),
    TargetPattern("straight leg raises", "SERVICE", "therapeutic_exercise", "leg"),
    TargetPattern("straight leg raise", "SERVICE", "therapeutic_exercise", "leg"),
    TargetPattern("clamshells", "SERVICE", "therapeutic_exercise", "hip"),
    TargetPattern("heel slides", "SERVICE", "therapeutic_exercise", "knee"),
    TargetPattern("hamstring stretches", "SERVICE", "therapeutic_exercise", "leg"),
    TargetPattern("manual therapy", "SERVICE", "manual_therapy"),
    TargetPattern("joint mobilization", "SERVICE", "manual_therapy"),
    TargetPattern("soft tissue work", "SERVICE", "manual_therapy"),
    TargetPattern("myofascial release", "SERVICE", "manual_therapy"),
    TargetPattern("gait training", "SERVICE", "gait_training"),
    TargetPattern("stair training", "SERVICE", "gait_training"),
    TargetPattern("neuromuscular re-education", "SERVICE", "neuromuscular_reeducation"),
    TargetPattern("neuromuscular reeducation", "SERVICE", "neuromuscular_reeducation"),
    TargetPattern("balance training", "SERVICE", "neuromuscular_reeducation"),
    TargetPattern("adl training", "SERVICE", "self_care_training"),
    TargetPattern("self-care training", "SERVICE", "self_care_training"),
    TargetPattern("swallowing exercises", "SERVICE", "swallowing_therapy"),
)

# 4. Anatomical Body Sites (English + Roman-Urdu)
BODY_SITE_PATTERNS: tuple[TargetPattern, ...] = (
    TargetPattern("lower back", "BODY_SITE", "lower_back"),
    TargetPattern("low back", "BODY_SITE", "lower_back"),
    TargetPattern("lumbar", "BODY_SITE", "lower_back"),
    TargetPattern("kamar", "BODY_SITE", "lower_back"),
    TargetPattern("knee", "BODY_SITE", "knee"),
    TargetPattern("knees", "BODY_SITE", "knee"),
    TargetPattern("ghutna", "BODY_SITE", "knee"),
    TargetPattern("ghutne", "BODY_SITE", "knee"),
    TargetPattern("ghutnay", "BODY_SITE", "knee"),
    TargetPattern("shoulder", "BODY_SITE", "shoulder"),
    TargetPattern("kandha", "BODY_SITE", "shoulder"),
    TargetPattern("kandhe", "BODY_SITE", "shoulder"),
    TargetPattern("neck", "BODY_SITE", "neck"),
    TargetPattern("cervical", "BODY_SITE", "neck"),
    TargetPattern("gardan", "BODY_SITE", "neck"),
    TargetPattern("ankle", "BODY_SITE", "ankle"),
    TargetPattern("takhna", "BODY_SITE", "ankle"),
    TargetPattern("wrist", "BODY_SITE", "wrist"),
    TargetPattern("kalai", "BODY_SITE", "wrist"),
    TargetPattern("hip", "BODY_SITE", "hip"),
    TargetPattern("elbow", "BODY_SITE", "elbow"),
    TargetPattern("leg", "BODY_SITE", "leg"),
    TargetPattern("taang", "BODY_SITE", "leg"),
    TargetPattern("arm", "BODY_SITE", "arm"),
    TargetPattern("bazu", "BODY_SITE", "arm"),
    TargetPattern("hand", "BODY_SITE", "hand"),
    TargetPattern("foot", "BODY_SITE", "foot"),
    TargetPattern("chest", "BODY_SITE", "chest"),
    TargetPattern("throat", "BODY_SITE", "throat"),
)

# 5. Laterality Qualifiers (English + Roman-Urdu: dahina/seedha = right, baya/ulta = left)
LATERALITY_PATTERNS: tuple[TargetPattern, ...] = (
    TargetPattern("bilateral", "LATERALITY", "bilateral", default_laterality="bilateral"),
    TargetPattern("both sides", "LATERALITY", "bilateral", default_laterality="bilateral"),
    TargetPattern("both", "LATERALITY", "bilateral", default_laterality="bilateral"),
    TargetPattern("dono", "LATERALITY", "bilateral", default_laterality="bilateral"),
    TargetPattern("right", "LATERALITY", "right", default_laterality="right"),
    TargetPattern("dahina", "LATERALITY", "right", default_laterality="right"),
    TargetPattern("dahine", "LATERALITY", "right", default_laterality="right"),
    TargetPattern("seedha", "LATERALITY", "right", default_laterality="right"),
    TargetPattern("seedhe", "LATERALITY", "right", default_laterality="right"),
    TargetPattern("left", "LATERALITY", "left", default_laterality="left"),
    TargetPattern("baya", "LATERALITY", "left", default_laterality="left"),
    TargetPattern("bayein", "LATERALITY", "left", default_laterality="left"),
    TargetPattern("ulta", "LATERALITY", "left", default_laterality="left"),
    TargetPattern("ulte", "LATERALITY", "left", default_laterality="left"),
)

ALL_TARGET_PATTERNS: tuple[TargetPattern, ...] = (
    *BIOMEDICAL_PROBLEM_PATTERNS,
    *CONVERSATIONAL_SYMPTOM_PATTERNS,
    *SERVICE_ACTIVITY_PATTERNS,
    *BODY_SITE_PATTERNS,
    *LATERALITY_PATTERNS,
)
