"""Unit tests for public-domain ICD-10-CM loader and AMA-copyright-clean CPT catalog."""

from __future__ import annotations

from pathlib import Path

from scripts.load_cpt_labels import (
    CLEAN_THERAPY_CPT_CATALOG,
    STARTER_KEYTERMS,
    build_clean_cpt_codes,
)
from scripts.load_icd10 import derive_parent_code, parse_icd10_reference

from anamnesis.domain.enums import CodeSystem

_ICD10_PUBLIC_FILE = (
    Path(__file__).resolve().parent.parent.parent
    / "docs"
    / "reference"
    / "icd10cm_public_domain.txt"
)
_LEGACY_REFERENCE_FILE = (
    Path(__file__).resolve().parent.parent.parent
    / "docs"
    / "reference"
    / "medexa-fe-cpt-icd10-codes.txt"
)


def test_icd10_parser_loads_public_domain_codes_without_cpt_leakage() -> None:
    codes = parse_icd10_reference(_ICD10_PUBLIC_FILE)
    assert len(codes) >= 500
    assert all(c.code_system == CodeSystem.ICD10CM for c in codes)
    by_code = {c.code: c for c in codes}
    assert "M25.561" in by_code
    assert by_code["M25.561"].parent_code == "M25"
    assert "97110" not in by_code  # Must NEVER parse CPT lines
    assert derive_parent_code("E11.37X1") == "E11"
    assert derive_parent_code("R42") is None


def test_cpt_catalog_is_ama_copyright_clean_and_valid() -> None:
    # Extract verbatim CPT descriptions from the legacy Medexa export
    legacy_cpt_labels: set[str] = set()
    if _LEGACY_REFERENCE_FILE.exists():
        in_cpt = False
        for line in _LEGACY_REFERENCE_FILE.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if stripped.startswith("CPT "):
                in_cpt = True
                continue
            if stripped.startswith("ICD-10"):
                break
            if in_cpt and "|" in stripped:
                _, desc = stripped.split("|", 1)
                legacy_cpt_labels.add(desc.strip().lower())

    codes = build_clean_cpt_codes()
    assert len(codes) >= 30
    for code in codes:
        assert code.code_system == CodeSystem.CPT
        assert code.label.lower() not in legacy_cpt_labels, (
            f"CPT {code.code} label matched verbatim AMA text from legacy export!"
        )
        if code.is_timed:
            assert code.unit_minutes is not None and code.unit_minutes > 0
        else:
            assert code.unit_minutes is None

    for set_name, terms in STARTER_KEYTERMS.items():
        assert len(terms) <= 100, f"Keyterm set {set_name} exceeds Deepgram 100-term cap"
    assert any(e.code == "97110" and e.is_timed for e in CLEAN_THERAPY_CPT_CATALOG)
