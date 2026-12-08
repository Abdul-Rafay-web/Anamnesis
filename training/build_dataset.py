"""Build a zero-leakage clinical utterance-to-code dataset with hard negatives.

Sources ONLY public-domain CMS/CDC ICD-10-CM codes (`scripts/load_icd10.py`) and
Anamnesis's copyright-clean CPT labels (`scripts/load_cpt_labels.py`).

Generates:
  - training/data/catalog.jsonl  (full 560-code retrieval corpus)
  - training/data/train.jsonl    (contrastive triplets + hard negatives)
  - training/data/val.jsonl      (validation split for checkpoint selection)
  - training/data/test.jsonl     (strictly held-out test split, 0% query overlap)
"""

from __future__ import annotations

import json
import random
import re
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.load_cpt_labels import CLEAN_THERAPY_CPT_CATALOG  # noqa: E402
from scripts.load_icd10 import derive_parent_code, parse_icd10_reference  # noqa: E402

_WORD_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "as",
        "at",
        "by",
        "due",
        "for",
        "from",
        "in",
        "not",
        "of",
        "on",
        "or",
        "other",
        "specified",
        "the",
        "to",
        "unspecified",
        "with",
        "without",
    }
)


@dataclass(frozen=True, slots=True)
class CatalogItem:
    code_id: str
    code_system: str
    code: str
    label: str
    parent_code: str
    laterality: str  # "right", "left", "bilateral", or "none"
    tokens: frozenset[str]
    synonyms: tuple[str, ...]


# Hand-curated layperson, clinician-shorthand, and bilingual Roman-Urdu clinical
# expressions for high-frequency outpatient conditions & therapy procedures.
# Split into TRAIN/VAL phrasings vs HELD-OUT TEST phrasings so test genuinely
# measures out-of-template generalization.
CURATED_UTTERANCES: dict[str, tuple[list[str], list[str]]] = {
    # code: (train_val_phrases, held_out_test_phrases)
    "M25.561": (
        [
            "sharp ache in my right knee whenever I climb stairs",
            "R knee pain worse after sitting for an hour",
            "dahine ghutne mein chalne pe dard hota hai",
            "patient points to medial right knee joint line tenderness",
            "right knee has been throbbing since Tuesday",
            "R knee arthralgia on weight bearing",
            "right ghutna dukhta hai jab uthta hoon",
            "localized soreness over the right knee cap",
            "complaining of right knee discomfort during squats",
            "pain right knee 6 out of 10 with bending",
        ],
        [
            "my right knee really hurts going down the steps",
            "dahina ghutna sujan aur dard kar raha hai",
            "persistent R knee joint pain limiting walking tolerance",
        ],
    ),
    "M25.562": (
        [
            "aching in my left knee when getting up from a chair",
            "L knee pain aggravating on stairs and hills",
            "baye ghutne mein chalte waqt dard hota hai",
            "patient reports left knee joint soreness for two weeks",
            "left knee feels stiff and painful in the morning",
            "L knee arthralgia without locking",
            "baya ghutna dukh raha hai kaafi dino se",
            "tenderness around the left knee joint during flexion",
            "left knee hurts whenever I kneel down",
            "pain left knee rated 5 out of 10",
        ],
        [
            "my left knee starts hurting after walking ten minutes",
            "baye ghutne ka dard seedhiyan charhne pe barhta hai",
            "localized L knee pain on weight bearing",
        ],
    ),
    "M25.511": (
        [
            "right shoulder aches whenever I reach for the top shelf",
            "R shoulder pain with overhead elevation",
            "dahine kandhe mein dard hai raat ko zyada hota hai",
            "sharp pinch in the right shoulder putting on a jacket",
            "patient c/o right glenohumeral joint soreness",
            "R shoulder arthralgia limiting sleep on right side",
            "right kandha uthate waqt dukhta hai",
            "deep ache in the right shoulder joint",
            "pain right shoulder when lifting groceries",
            "right shoulder discomfort 6/10 with abduction",
        ],
        [
            "can barely comb my hair because my right shoulder hurts",
            "dahina kandha hilane mein takleef aur dard hai",
            "persistent R shoulder joint pain during reaching",
        ],
    ),
    "M25.512": (
        [
            "left shoulder hurts when reaching behind my back",
            "L shoulder pain aggravated by overhead reaching",
            "baye kandhe mein lagatar dard chal raha hai",
            "soreness in the left shoulder joint while sleeping",
            "patient reports left shoulder ache for three weeks",
            "L shoulder arthralgia on external rotation",
            "baya kandha upar karne pe dukhta hai",
            "dull ache in my left shoulder after driving",
            "pain left shoulder 5/10 with lifting",
            "left shoulder joint tenderness to palpation",
        ],
        [
            "my left shoulder keeps aching whenever I lift my arm",
            "baye kandhe ka dard raat ko sone nahi deta",
            "persistent L shoulder pain with overhead tasks",
        ],
    ),
    "M54.50": (
        [
            "lower back has been killing me since lifting a box",
            "LBP worse after sitting at a desk all day",
            "kamar ke nichle hisse mein sakht dard hai",
            "dull aching across the lumbar spine in the morning",
            "patient presents with nonspecific low back pain",
            "lumbar ache flaring up when bending forward",
            "kamar dard subah uthne pe zyada hota hai",
            "stiffness and pain across my lower back",
            "c/o chronic LBP 7/10 without leg weakness",
            "tight painful lower back after standing for twenty minutes",
        ],
        [
            "my lower back locks up and hurts every evening",
            "nichli kamar mein jhukne pe tez dard hota hai",
            "mechanical low back pain limiting prolonged sitting",
        ],
    ),
    "M54.2": (
        [
            "stiff neck and can barely turn my head to check mirrors",
            "neck pain radiating slightly toward the upper traps",
            "gardan mein sakht dard aur akran hai",
            "patient c/o cervical pain after long computer hours",
            "aching at the base of my neck every afternoon",
            "cervical spine soreness limiting rotation",
            "gardan ghumane pe khinchao aur dard hota hai",
            "woke up with sharp pain in my neck",
            "posterior neck discomfort 6/10",
            "c/o chronic neck ache with desk work",
        ],
        [
            "my neck feels completely locked up and painful",
            "gardan ka dard kandhon tak mehsoos hota hai",
            "persistent cervicalgia worse with looking down",
        ],
    ),
    "M75.101": (
        [
            "weakness and sharp catch in my right shoulder lifting overhead",
            "R rotator cuff tear suspected with positive empty can test",
            "dahine kandhe ke tendon mein phatne jaisa dard aur kamzori",
            "right shoulder gives out when trying to pour from a kettle",
            "MRI shows full thickness tear of right supraspinatus",
            "R RTC tear with night pain and weak abduction",
            "cannot hold my right arm up against resistance due to cuff tear",
            "right shoulder rotator cuff rupture limiting overhead reach",
            "painful arc and weakness consistent with R rotator cuff tear",
            "suspected right rotator cuff pathology with drop arm sign",
        ],
        [
            "my right arm feels too weak to lift anything overhead, doctor said cuff tear",
            "R rotator cuff rupture confirmed on imaging",
            "right shoulder tendon tear causing severe overhead weakness",
        ],
    ),
    "M75.102": (
        [
            "left shoulder feels weak with a painful catch reaching up",
            "L rotator cuff tear with positive Hawkins and empty can",
            "baye kandhe ke rotator cuff mein tear aur kamzori hai",
            "cannot lift my left arm above shoulder height without pain",
            "left supraspinatus tear seen on ultrasound",
            "L RTC tear causing night pain and weak external rotation",
            "left shoulder rotator cuff rupture limiting dressing",
            "drop arm sign positive for left rotator cuff tear",
            "left cuff tear with painful arc from 70 to 120 degrees",
            "weakness in left shoulder abduction from rotator cuff tear",
        ],
        [
            "my left shoulder cannot hold weight overhead after rotator cuff tear",
            "L rotator cuff rupture on shoulder MRI",
            "left shoulder tendon tear causing loss of overhead strength",
        ],
    ),
    "M17.11": (
        [
            "bone on bone grinding in my right knee every morning",
            "R knee OA with joint space narrowing on xray",
            "dahine ghutne mein joron ka ghisao aur arthritis hai",
            "right knee crepitus and stiffness lasting thirty minutes",
            "primary osteoarthritis of the right knee",
            "degenerative joint disease right knee with osteophytes",
            "right knee arthritis flaring up in cold weather",
            "R knee DJD limiting stair climbing",
            "chronic wear and tear arthritis in the right knee",
            "unilateral right knee osteoarthritis confirmed radiographically",
        ],
        [
            "my right knee crunches and feels stiff from arthritis",
            "R knee primary OA with medial compartment narrowing",
            "degenerative osteoarthritis affecting the right knee",
        ],
    ),
    "M17.12": (
        [
            "grinding and morning stiffness in my left knee from arthritis",
            "L knee OA with medial joint space loss on radiograph",
            "baye ghutne mein arthritis aur joron ki akran hai",
            "left knee crepitus and chronic degenerative wear",
            "primary osteoarthritis of the left knee",
            "degenerative joint disease left knee",
            "left knee arthritis makes standing up painful",
            "L knee DJD with mild varus alignment",
            "bone on bone pain in my left knee",
            "unilateral left knee osteoarthritis",
        ],
        [
            "my left knee grinds and aches from wear and tear arthritis",
            "L knee primary OA confirmed on weight bearing xray",
            "degenerative osteoarthritis involving the left knee",
        ],
    ),
    "M62.81": (
        [
            "whole body feels weak and my legs give out easily",
            "generalized muscle weakness after hospital stay",
            "jism mein bahut kamzori aur patthon mein jaan nahi hai",
            "patient severely deconditioned with diffuse 3/5 strength",
            "feeling too weak to stand up without using both hands",
            "global muscular weakness limiting transfers",
            "kamzori ki wajah se zyada der khara nahi hua jata",
            "overall loss of strength across arms and legs",
            "diffuse deconditioning and generalized weakness",
            "bilateral upper and lower extremity weakness",
        ],
        [
            "I feel completely drained and my muscles have no strength left",
            "generalized deconditioning and systemic muscle weakness",
            "patthon ki aam kamzori ki wajah se chalna mushkil hai",
        ],
    ),
    "R26.89": (
        [
            "walking looks unsteady and I keep swaying to one side",
            "antalgic gait with shortened stance phase and limping",
            "chalne mein tawazun kharab ho raha hai aur langrahat hai",
            "patient demonstrates unsteady gait mechanics",
            "veering off balance when walking down the hallway",
            "abnormal gait pattern with foot drag",
            "chalne ka tareeqa bigar gaya hai aur qadam dagmagate hain",
            "gait instability requiring hand hold on walls",
            "noticeable limp and poor stride symmetry",
            "ataxic unsteady walking pattern observed",
        ],
        [
            "my family says I am limping and wobbling when I walk",
            "observed gait abnormality with poor balance and trunk sway",
            "chalne mein dagmagahat aur balance ki kami hai",
        ],
    ),
    "R26.2": (
        [
            "having real trouble walking even across the living room",
            "difficulty ambulating more than fifty feet without rest",
            "chalne mein bahut mushkil pesh aa rahi hai",
            "patient struggles to walk independently without a cane",
            "unable to walk smoothly from bedroom to kitchen",
            "ambulation difficulty secondary to lower limb fatigue",
            "thora sa chalne mein hi pareshani hoti hai",
            "trouble walking short household distances",
            "impaired walking ability needing assistive device",
            "difficulty in walking noted during functional exam",
        ],
        [
            "I can barely make it down the corridor on my own feet",
            "significant difficulty walking requiring walker support",
            "azadana chalne phirne mein dushwari ho rahi hai",
        ],
    ),
    "R42": (
        [
            "the whole room starts spinning whenever I stand up fast",
            "patient c/o intermittent dizziness and lightheadedness",
            "uthne pe sar ghoomta hai aur chakkar aate hain",
            "feeling woozy and off balance turning in bed",
            "episodes of vertigo and giddiness for three days",
            "lightheaded sensation when walking in crowded stores",
            "mujhe bar bar chakkar aa rahe hain",
            "dizzy spells triggered by quick head turns",
            "c/o spinning sensation without hearing loss",
            "unsteady lightheaded feeling since yesterday",
        ],
        [
            "I get dizzy and feel like the floor is tilting under me",
            "sar chakrata hai jab tez harkat karta hoon",
            "recurrent giddiness and vestibular dizziness",
        ],
    ),
    "R13.10": (
        [
            "food keeps feeling stuck in my throat when I eat",
            "coughing and choking on thin liquids during meals",
            "khana aur pani nigalnay mein mushkil ho rahi hai",
            "patient reports swallowing difficulty with solid food",
            "takes multiple swallows to clear a small sip of water",
            "oropharyngeal dysphagia noted on bedside swallow screen",
            "gale mein niwala atak jata hai",
            "trouble swallowing pills and dry bread",
            "wet gurgly voice after drinking water suggesting dysphagia",
            "difficulty swallowing liquids and solids",
        ],
        [
            "I cough every time I try to drink water and swallowing feels hard",
            "nigalnay mein takleef aur khansi hoti hai",
            "unspecified swallowing impairment noted during SLP exam",
        ],
    ),
    "R47.01": (
        [
            "knows what he wants to say but cannot find the right words",
            "expressive aphasia with frequent word finding pauses",
            "bolte waqt sahi alfaz nahi milte aur baat ruk jati hai",
            "struggling to name everyday objects after the stroke",
            "halting nonfluent speech with impaired word retrieval",
            "difficulty forming complete sentences despite good comprehension",
            "alfaz yaad nahi aate baat karte hue",
            "language impairment affecting naming and sentence production",
            "word finding difficulty noted throughout conversation",
            "post stroke aphasia with paraphasic errors",
        ],
        [
            "I know the word in my head but my tongue just cannot say it",
            "significant expressive language loss and word retrieval deficit",
            "baat samajh aati hai magar alfaz ada nahi hote",
        ],
    ),
    "R47.1": (
        [
            "speech sounds slurred and mumbled like my tongue is heavy",
            "dysarthria with imprecise consonant articulation",
            "zuban larkharati hai aur awaz saaf nahi nikalti",
            "family cannot understand him because his words run together",
            "weak breath support causing quiet slurred speech",
            "motor speech impairment with slowed articulation",
            "bolne mein larkharahat aur ghungrooli awaz hai",
            "slurred indistinct speech noted on oral motor exam",
            "reduced lip and tongue precision causing dysarthria",
            "garbled slow speech following neurological event",
        ],
        [
            "people keep asking me to repeat myself because my words come out slurred",
            "clear motor articulation deficit with slurred speech",
            "awaz mein wazeh larkharahat aur thakan hai",
        ],
    ),
    "G56.01": (
        [
            "tingling and pins and needles in my right thumb and index finger",
            "R carpal tunnel syndrome with positive Phalen test",
            "dahine hath ki ungliyon mein sunnpan aur jhanjhanahat hai",
            "right hand wakes me up numb at night until I shake it out",
            "dropping coffee cups because my right wrist and fingers go numb",
            "R median nerve entrapment at the carpal tunnel",
            "right wrist numbness radiating into first three digits",
            "positive Tinel sign over right carpal tunnel",
            "right hand paresthesia worse while typing or driving",
            "carpal tunnel syndrome affecting the right upper limb",
        ],
        [
            "my right fingers go completely numb at night when I bend my wrist",
            "dahina hath aur ungliyan sunn ho jati hain",
            "confirmed R CTS with median nerve compression",
        ],
    ),
    "G56.02": (
        [
            "pins and needles in my left thumb and middle finger at night",
            "L carpal tunnel syndrome with positive Tinel and Phalen",
            "baye hath ki ungliyon mein sunnpan aur chubhan hoti hai",
            "left hand goes numb while holding the steering wheel",
            "weak pinch grip and numbness in my left wrist and fingers",
            "L median nerve compression at the wrist",
            "left wrist numbness radiating to thumb index and middle fingers",
            "shaking out my left hand at 3am for tingling",
            "left hand paresthesia consistent with CTS",
            "carpal tunnel syndrome involving the left upper limb",
        ],
        [
            "my left fingers tingle and feel numb whenever I type",
            "baya hath raat ko sunn par jata hai",
            "confirmed L CTS with sensory loss in median distribution",
        ],
    ),
    "S93.401A": (
        [
            "rolled my right ankle stepping off the curb yesterday",
            "acute R ankle inversion sprain, initial clinic visit",
            "dahine takhne mein kal moch aa gayi aur sujan hai",
            "swelling and bruising on the outside of my right ankle after twisting it",
            "first visit for right lateral ankle ligament sprain",
            "R ankle sprain initial encounter with ATFL tenderness",
            "twisted my right foot playing basketball last night",
            "tender swollen right ankle following inversion injury",
            "new right ankle ligament injury unable to bear full weight",
            "acute sprain of right ankle ligament, initial evaluation",
        ],
        [
            "I twisted my right ankle badly on the stairs this morning and it swelled up",
            "dahina takhna mur gaya hai aur chalna mushkil hai",
            "initial encounter for acute R ankle ligament sprain",
        ],
    ),
    "S93.402A": (
        [
            "twisted my left ankle jogging on uneven pavement yesterday",
            "acute L ankle inversion sprain, initial visit",
            "baye takhne mein moch aa gayi hai aur sooj gaya hai",
            "bruising and tenderness over the outer left ankle after rolling it",
            "first evaluation for left ankle ligament sprain",
            "L ankle sprain initial encounter with swelling",
            "rolled my left foot stepping into a pothole last night",
            "acute left lateral ankle ligament injury",
            "new left ankle sprain painful on weight bearing",
            "initial encounter for sprain of left ankle ligament",
        ],
        [
            "I rolled my left ankle on the sidewalk today and now it is swollen",
            "baya takhna mur gaya aur dard aur sujan hai",
            "initial clinic visit for acute L ankle ligament sprain",
        ],
    ),
    # Core CPT therapy procedures (clean original labels)
    "97110": (
        [
            "spent fifteen minutes doing quad sets, straight leg raises, and band strengthening",
            "guided the patient through 15 minutes of range of motion and flexibility exercises",
            "15 minute warjish aur stretching exercise karwai",
            "performed therapeutic exercise targeting shoulder rotator cuff endurance",
            "progressive resistance strengthening and active ROM drills for fifteen minutes",
            "clinician supervised therex with resistance tubing and heel slides",
            "worked on strengthening and flexibility exercises for one timed unit",
            "therapeutic exercise program focusing on hip abductor strength",
            "fifteen minutes of active assisted stretching and muscle endurance drills",
            "started 15 min therex routine for knee flexion and quad activation",
        ],
        [
            "we did fifteen minutes of resistance band strengthening and knee ROM drills",
            "15 min therapeutic exercise session for strength and endurance",
            "ghutne ki taqat aur lachak ke liye warjish karwai",
        ],
    ),
    "97112": (
        [
            "fifteen minutes of single leg balance training on the foam pad",
            "proprioception and postural control drills with eyes closed",
            "balance aur posture control ki training karwai",
            "neuromuscular reeducation focusing on scapular motor control",
            "worked on weight shifting and dynamic balance reactions for 15 minutes",
            "kinesthetic awareness and core stabilization neuromuscular drills",
            "fifteen minutes of perturbation balance training on wobble board",
            "retraining motor recruitment and posture control",
            "neuro re-ed exercises for ankle proprioception after sprain",
            "guided dynamic standing balance and movement coordination drills",
        ],
        [
            "we spent fifteen minutes on foam pad balance and proprioception retraining",
            "15 min neuromuscular reeducation for posture and balance control",
            "tawazun aur movement coordination ki training ki",
        ],
    ),
    "97116": (
        [
            "practiced walking mechanics with a rolling walker down the hallway",
            "fifteen minutes of stair climbing training and step symmetry cueing",
            "walker ke sath chalne aur seedhiyan charhne ki training karwai",
            "gait training focusing on heel strike and equal stride length",
            "worked on safe cane ambulation and turning mechanics for 15 minutes",
            "cueing patient to eliminate limp during treadmill gait training",
            "fifteen minutes of assistive device training and obstacle negotiation",
            "gait mechanics retraining with verbal and tactile cueing",
            "practiced curb stepping and safe walking transitions",
            "supervised gait training for weight bearing progression",
        ],
        [
            "we spent fifteen minutes working on walking pattern, heel strike, and stairs",
            "15 min gait training session with walker cueing",
            "chalne ka tareeqa aur qadam theek karne ki mashq karwai",
        ],
    ),
    "97140": (
        [
            "performed fifteen minutes of grade three joint mobilization to the right shoulder",
            "hands on soft tissue release and myofascial mobilization along the lumbar paraspinals",
            "hath se joint mobilization aur patthon ki soft tissue release ki",
            "manual therapy including passive joint glides and trigger point release",
            "fifteen minutes of manual traction and scar tissue mobilization",
            "skilled hands on knee joint mobilization to restore flexion",
            "myofascial release and passive stretching performed manually for 15 min",
            "clinician applied manual lymphatic drainage and joint mobs",
            "fifteen minutes of skilled manual therapy to cervical facet joints",
            "hands on soft tissue mobilization reducing muscle guarding",
        ],
        [
            "I performed fifteen minutes of hands on joint mobilization and myofascial release",
            "15 min manual therapy session targeting restricted joint capsule",
            "manual joint glide aur soft tissue release karwaya",
        ],
    ),
    "97530": (
        [
            "practiced functional lifting, carrying groceries, and sit to stand transfers",
            "fifteen minutes of real world dynamic reaching and bending tasks",
            "rozmarra ke kaam jaise uthna baithna aur saman uthane ki mashq",
            "therapeutic activities simulating kitchen reaching and floor pickup",
            "functional task training including car transfers and squat to lift",
            "fifteen minutes of dynamic functional activity improving daily independence",
            "simulated work tasks requiring overhead bin placement and pivoting",
            "goal directed functional movement practice for ADL performance",
            "practiced safe bed mobility and multiplanar reaching tasks",
            "15 min therapeutic activities for functional bending and lifting",
        ],
        [
            "we practiced fifteen minutes of functional lifting, carrying, and sit to stand tasks",
            "15 min therapeutic activities targeting real life daily tasks",
            "rozana ke kaam aur transfer ki functional mashq karwai",
        ],
    ),
}

# Medical abbreviations & everyday phrasing rewrites applied programmatically
# across the broader 530+ ICD-10-CM catalog to create realistic non-trivial pairs.
_ABBREV_RULES: tuple[tuple[str, str], ...] = (
    ("osteoarthritis", "OA"),
    ("low back pain", "LBP"),
    ("hypertension", "HTN"),
    ("hypertensive", "HTN"),
    ("diabetes mellitus", "DM"),
    ("type 2 diabetes", "T2DM"),
    ("type 1 diabetes", "T1DM"),
    ("shortness of breath", "SOB"),
    ("urinary tract infection", "UTI"),
    ("upper respiratory infection", "URI"),
    ("gastroesophageal reflux disease", "GERD"),
    ("chronic obstructive pulmonary disease", "COPD"),
    ("congestive heart failure", "CHF"),
    ("coronary artery disease", "CAD"),
    ("atrial fibrillation", "AFib"),
    ("deep vein thrombosis", "DVT"),
    ("pulmonary embolism", "PE"),
    ("carpal tunnel syndrome", "CTS"),
    ("rotator cuff", "RTC"),
    ("right", "R"),
    ("left", "L"),
    ("bilateral", "B/L"),
    ("without", "w/o"),
    ("with", "w/"),
    ("unspecified", ""),
    ("not elsewhere classified", ""),
    ("not specified as traumatic", ""),
)

_TRAIN_TEMPLATES: tuple[str, ...] = (
    "patient reports {core}",
    "complaining of {core} for the past few days",
    "presenting today with {core}",
    "c/o {abbrev}",
    "assessment consistent with {core}",
    "working diagnosis: {abbrev}",
    "clinical note mentions {core}",
    "symptoms point toward {core}",
)

_VAL_TEMPLATES: tuple[str, ...] = (
    "visit reason is {core}",
    "documented finding of {abbrev}",
)

_TEST_TEMPLATES: tuple[str, ...] = (
    "patient says they have been dealing with {core} lately",
    "chart impression notes {abbrev} on exam today",
)


def _detect_laterality(text: str) -> str:
    low = text.lower()
    if "bilateral" in low:
        return "bilateral"
    has_r = bool(re.search(r"\bright\b", low))
    has_l = bool(re.search(r"\bleft\b", low))
    if has_r and not has_l:
        return "right"
    if has_l and not has_r:
        return "left"
    return "none"


def _tokenize(text: str) -> frozenset[str]:
    return frozenset(
        t for t in _WORD_RE.findall(text.lower()) if len(t) > 1 and t not in _STOPWORDS
    )


def _clean_core_phrase(label: str) -> str:
    cleaned = re.sub(r",?\s*\bunspecified\b", "", label, flags=re.IGNORECASE)
    cleaned = re.sub(r",?\s*\bnot elsewhere classified\b", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r",?\s*\bnot specified as traumatic\b", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*,\s*,+", ", ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" ,;-")
    return cleaned.lower() if cleaned else label.lower()


def _abbreviate_phrase(label: str) -> str:
    out = label.lower()
    for src, dst in _ABBREV_RULES:
        out = re.sub(rf"\b{re.escape(src)}\b", dst, out, flags=re.IGNORECASE)
    out = re.sub(r"\s*,\s*,+", ", ", out)
    out = re.sub(r"\s+", " ", out).strip(" ,;-")
    return out if len(out) >= 4 else label.lower()


def load_full_catalog() -> list[CatalogItem]:
    items: list[CatalogItem] = []
    seen: set[str] = set()

    for code_obj in parse_icd10_reference():
        cid = f"ICD10CM:{code_obj.code}"
        if cid in seen:
            continue
        seen.add(cid)
        parent = derive_parent_code(code_obj.code) or code_obj.code[:3]
        items.append(
            CatalogItem(
                code_id=cid,
                code_system="ICD10CM",
                code=code_obj.code,
                label=code_obj.label,
                parent_code=parent,
                laterality=_detect_laterality(code_obj.label),
                tokens=_tokenize(code_obj.label),
                synonyms=code_obj.inclusion,
            )
        )

    for cpt in CLEAN_THERAPY_CPT_CATALOG:
        cid = f"CPT:{cpt.code}"
        if cid in seen:
            continue
        seen.add(cid)
        items.append(
            CatalogItem(
                code_id=cid,
                code_system="CPT",
                code=cpt.code,
                label=cpt.label,
                parent_code=cpt.code[:3],
                laterality="none",
                tokens=_tokenize(cpt.label),
                synonyms=cpt.inclusion,
            )
        )

    items.sort(key=lambda x: x.code_id)
    return items


def build_hard_negative_index(catalog: list[CatalogItem]) -> dict[str, list[str]]:
    """Precompute top-12 hardest negative code_ids per catalog entry.

    Priority order:
      1. Opposite laterality in the same 3-char ICD-10 parent (e.g. M25.561 <-> M25.562)
      2. Same 3-char parent / code system sibling
      3. Highest lexical token Jaccard overlap across the catalog
    """
    by_parent: dict[tuple[str, str], list[CatalogItem]] = defaultdict(list)
    for item in catalog:
        by_parent[(item.code_system, item.parent_code)].append(item)

    hard_map: dict[str, list[str]] = {}
    for item in catalog:
        scored: list[tuple[float, str]] = []
        for other in catalog:
            if other.code_id == item.code_id:
                continue
            score = 0.0
            same_sys = other.code_system == item.code_system
            same_parent = same_sys and other.parent_code == item.parent_code
            if same_parent:
                score += 2.0
                if (
                    item.laterality in {"right", "left"}
                    and other.laterality in {"right", "left"}
                    and item.laterality != other.laterality
                ):
                    score += 3.0
            elif same_sys and other.code[:1] == item.code[:1]:
                score += 0.35

            if item.tokens and other.tokens:
                inter = len(item.tokens & other.tokens)
                if inter > 0:
                    union = len(item.tokens | other.tokens)
                    score += 2.5 * (inter / union)

            if score > 0.0:
                scored.append((score, other.code_id))

        scored.sort(key=lambda pair: (-pair[0], pair[1]))
        hard_map[item.code_id] = [cid for _, cid in scored[:12]]
    return hard_map


def canonical_target_text(item: CatalogItem) -> str:
    """Canonical representation of a code in the embedding corpus."""
    return f"{item.code_system} {item.code}: {item.label}"


def build_datasets(out_dir: Path, seed: int = 42) -> dict[str, int]:
    rng = random.Random(seed)  # noqa: S311 - deterministic ML dataset split
    catalog = load_full_catalog()
    by_id = {item.code_id: item for item in catalog}
    hard_map = build_hard_negative_index(catalog)

    train_rows: list[dict[str, object]] = []
    val_rows: list[dict[str, object]] = []
    test_rows: list[dict[str, object]] = []

    seen_queries: set[str] = set()

    def _make_row(query: str, item: CatalogItem, source: str) -> dict[str, object] | None:
        norm = re.sub(r"\s+", " ", query.strip())
        key = norm.lower()
        if not norm or key in seen_queries:
            return None
        seen_queries.add(key)
        neg_ids = hard_map.get(item.code_id, [])[:5]
        return {
            "query": norm,
            "code_id": item.code_id,
            "code_system": item.code_system,
            "code": item.code,
            "positive_text": canonical_target_text(item),
            "hard_negative_ids": neg_ids,
            "hard_negative_texts": [canonical_target_text(by_id[nid]) for nid in neg_ids],
            "source": source,
        }

    # 1. Add curated realistic patient / shorthand / bilingual utterances first
    for item in catalog:
        if item.code in CURATED_UTTERANCES:
            tv_phrases, test_phrases = CURATED_UTTERANCES[item.code]
            shuffled = list(tv_phrases)
            rng.shuffle(shuffled)
            val_cut = max(2, len(shuffled) // 5)
            for q in shuffled[val_cut:]:
                row = _make_row(q, item, "curated_clinical")
                if row:
                    train_rows.append(row)
            for q in shuffled[:val_cut]:
                row = _make_row(q, item, "curated_clinical")
                if row:
                    val_rows.append(row)
            for q in test_phrases:
                row = _make_row(q, item, "curated_clinical")
                if row:
                    test_rows.append(row)

    # 2. Add structured clinical & shorthand utterances across ALL 560+ codes
    for item in catalog:
        core = _clean_core_phrase(item.label)
        abbrev = _abbreviate_phrase(item.label)

        # Synonyms from catalog metadata -> train split
        for syn in item.synonyms:
            for q in (syn, f"patient mentions {syn}", f"noted {syn} during visit"):
                row = _make_row(q, item, "catalog_synonym")
                if row:
                    train_rows.append(row)

        # Train templates (disjoint template family from val & test!)
        for tpl in _TRAIN_TEMPLATES:
            q = tpl.format(core=core, abbrev=abbrev)
            row = _make_row(q, item, "template_train")
            if row:
                train_rows.append(row)

        # Val templates
        for tpl in _VAL_TEMPLATES:
            q = tpl.format(core=core, abbrev=abbrev)
            row = _make_row(q, item, "template_val")
            if row:
                val_rows.append(row)

        # Held-out test templates
        for tpl in _TEST_TEMPLATES:
            q = tpl.format(core=core, abbrev=abbrev)
            row = _make_row(q, item, "template_test")
            if row:
                test_rows.append(row)

    rng.shuffle(train_rows)
    rng.shuffle(val_rows)
    rng.shuffle(test_rows)

    # Hard zero-leakage check across splits
    train_q = {str(r["query"]).lower() for r in train_rows}
    val_q = {str(r["query"]).lower() for r in val_rows}
    test_q = {str(r["query"]).lower() for r in test_rows}
    if not (train_q.isdisjoint(val_q) and train_q.isdisjoint(test_q) and val_q.isdisjoint(test_q)):
        raise RuntimeError("Data leakage detected across train/val/test splits!")

    out_dir.mkdir(parents=True, exist_ok=True)

    def _write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
        with path.open("w", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    catalog_rows: list[dict[str, object]] = [
        {
            "code_id": item.code_id,
            "code_system": item.code_system,
            "code": item.code,
            "label": item.label,
            "parent_code": item.parent_code,
            "laterality": item.laterality,
            "text": canonical_target_text(item),
        }
        for item in catalog
    ]
    _write_jsonl(out_dir / "catalog.jsonl", catalog_rows)
    _write_jsonl(out_dir / "train.jsonl", train_rows)
    _write_jsonl(out_dir / "val.jsonl", val_rows)
    _write_jsonl(out_dir / "test.jsonl", test_rows)

    stats = {
        "catalog_codes": len(catalog_rows),
        "train_examples": len(train_rows),
        "val_examples": len(val_rows),
        "test_examples": len(test_rows),
        "curated_test_examples": sum(1 for r in test_rows if r["source"] == "curated_clinical"),
    }
    (out_dir / "dataset_stats.json").write_text(
        json.dumps(stats, indent=2) + "\n", encoding="utf-8"
    )
    return stats


def main() -> None:
    out_dir = _REPO_ROOT / "training" / "data"
    stats = build_datasets(out_dir)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
