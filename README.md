# Anamnesis

**Live Clinical Auscultation, Streaming Medical Coding & Chronometric Billing Engine (v2.0)**

During an outpatient physical, occupational, or speech therapy visit, a clinician's hands and eyes belong on the patient—not on billing software. **Anamnesis** captures live clinical dialogue at 16 kHz, resolves conversational negations and English/Urdu code-switching across speaker turns, proposes evidence-pinned **ICD-10-CM** and **CPT** cards in under 3 seconds, tracks non-overlapping one-on-one therapy minutes, and computes deterministic 15-minute insurance billing units under Medicare's **CMS 8-Minute Rule** and the commercial **AMA Midpoint Rule**—with zero generative LLM hallucinations on the live path.

---

## Process Topology

| Process | Role | Scaling Profile |
| :--- | :--- | :--- |
| **`gateway`** | Holds clinician & Deepgram Nova-3 Medical WebSockets (`TCP_NODELAY`, first-frame JSON auth), monotonic byte clock, 10s ring-buffer replay, Roman-Urdu homophone guard, speaker turn builder, and numbered session outbox (`last_seen_seq`). | Horizontal (connection-affined) |
| **`nlp_worker`** | Consumes 16 sharded Redis Streams under atomic Lua monotonic fencing leases (`XAUTOCLAIM` crash recovery, `XPENDING > 200` quiet-mode backpressure); runs session-consistent HMAC PHI redaction, clinical NER, clause-aware `ConText`, `PendingQuestions`, 2-turn self-corrections, two-tier SapBERT concept linking, hybrid `pgvector` HNSW + GIN `tsvector` RRF retrieval, hierarchy boost, temperature-scaled calibration, non-blocking 800ms stability min-heap, and clinician-gated therapy service detection. | Sharded CPU-pinned workers |
| **`api`** | Stateless FastAPI REST service & Ambient 3-Zone Clinician Workspace (`/workspace`): Argon2id/JWT rotating auth with reuse-detection family revocation, AES-256-GCM + AAD envelope encryption, Redis `Idempotency-Key` guard, RFC 9457 Problem Details, session & suggestion lifecycle, GiST non-overlapping therapy service ledger, pause-subtracted CMS 8-Minute & AMA Midpoint billing engine (with 1-tap tie-break swap), NCCI PTP conflict checks, End-of-Session Review Drawer, and SHA-256 claim time-capsules. | Horizontal stateless |
| **`jobs`** | Isolated background worker pool (`job_engine`, 60s statement timeout) for post-visit Constrained LLM Coding Review locked inside the 4-Wall Deterministic Hallucination Cage, weekly Stage-2 PAVA isotonic calibration refits, and INT8 ONNX model promotion gates. | Bounded async pool |

---

## Security, Reliability & Compliance by Design

1. **Zero-PHI Logging & Session-Consistent HMAC Redaction**: Structured logs scrub clinical keys and regex-redact Pakistani CNICs, SSNs, phone numbers, MRNs, emails, and tokens. Live segment redaction maps `HMAC_SHA256(session_dek, surface)` to consistent `<PERSON_1>` tags in Redis with zero plaintext PHI in memory.
2. **Envelope Encryption with AAD Binding**: Every visit generates a unique 256-bit DEK wrapped by the Master KEK; transcript segments seal ciphertext with `(session_id || segment_id)` as Associated Authenticated Data (AAD) to prevent cross-patient cell-swap attacks.
3. **Least-Privilege Audit Immutability**: Alembic DDL migrations run strictly as `anamnesis_owner`, while all runtime services connect as `anamnesis_app` (`NOSUPERUSER NOCREATEDB NOBYPASSRLS`), physically enforcing `REVOKE UPDATE, DELETE, TRUNCATE ON audit_log, suggestion_events` and GiST range non-overlap on timed services.
4. **Split-Brain Immunity & Zero-Loss Streaming**: 31-tap FIR anti-aliased `AudioWorklet` (`48 -> 16 kHz`), 10-second circular PCM16 replay buffer surviving mid-sentence ASR drops with zero lost words, and monotonic Redis Lua fencing tokens preventing stale worker writes.
5. **CPT Copyright Cleanliness**: ICD-10-CM descriptions are U.S. government public domain (CMS/CDC). Official CPT prose descriptors require an AMA license in commercial deployments; Anamnesis ships concise, original clinical therapy labels (`docs/reference/COPYRIGHT_NOTICE.md`).

---

## Quickstart

```bash
# 1. Start PostgreSQL 16 (pgvector + least-privilege roles) and Redis 7 (AOF)
podman compose up -d   # or: docker compose up -d

# 2. Install locked Python 3.12+ environment
uv sync

# 3. Run Alembic migrations & seed public-domain ICD-10-CM + clean therapy CPT catalogs + embeddings
uv run alembic upgrade head
uv run python -m scripts.load_icd10
uv run python -m scripts.load_cpt_labels
uv run python -m scripts.build_embeddings

# 4. Run linter, strict static typing, unit/integration tests & evaluation suites
uv run ruff check .
uv run mypy src scripts eval tests
uv run pytest
uv run python -m eval.replay --chaos-drop-ms 1200
uv run python -m eval.context_eval
```
