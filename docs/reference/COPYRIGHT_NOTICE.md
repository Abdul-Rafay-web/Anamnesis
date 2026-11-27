# Licensing & Copyright Notice for Legacy Reference Data

## File Covered
- `docs/reference/medexa-fe-cpt-icd10-codes.txt`

## Mandatory Engineering Rule
1. **ICD-10-CM Codes (Lines 124–634)**:
   - Published by CMS and CDC (U.S. Government public domain). Free to load, index, embed, and display in full.
2. **CPT Codes & Long Descriptors (Lines 11–119)**:
   - CPT five-digit numeric codes and their official long/medium/short prose descriptors are copyrighted by the **American Medical Association (AMA)**.
   - Several entries in `medexa-fe-cpt-icd10-codes.txt` (e.g., `99202–99285`, `80053`, `97110`, `97140`) contain verbatim AMA official long text exported from the earlier Medexa prototype.
   - **NEVER ingest or copy official AMA long text from `medexa-fe-cpt-icd10-codes.txt` into `codes.label` or into application source/seed files.**
   - In Phase 1 (`scripts/load_cpt_labels.py`), we extract **only** the CPT code numbers + timing metadata (`is_timed`, `unit_minutes`) and pair them with **100% original, concise clinical therapy labels** written in our own words (e.g., `"Therapeutic exercise, 15 min"`, `"Manual therapy techniques, 15 min"`).
   - Commercial deployment with official AMA descriptors requires an active AMA CPT distribution license.

