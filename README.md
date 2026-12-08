---
title: Anamnesis
emoji: 🩺
colorFrom: red
colorTo: gray
sdk: docker
app_port: 7860
short_description: Clinical Scribe, SOAP Notes & Therapy Chronometer
---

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
6. **Atomic Sliding-Window Rate Limiting & Zero-Downtime KEK Rotation**: Redis Lua Sorted-Set (`ZSET`) sliding-window rate limiter prevents fixed-window boundary bursts (`10 req/min` on `/v1/auth/login`, `120 req/min` general), while Master KEK rotation re-wraps per-session DEKs without re-encrypting a single byte of `segments.text_enc`.

---

## Two-Stage PyTorch Model Fine-Tuning (Tesla T4 Benchmarks)

Reproducible end-to-end on GPU via [`training/anamnesis_finetune_colab.ipynb`](training/anamnesis_finetune_colab.ipynb) (`training/train_biencoder.py` + `training/train_reranker.py`, full raw metrics in [`training/results/metrics.json`](training/results/metrics.json)). Trained on 4,998 clinical utterance–code pairs across all 562 Anamnesis ICD-10-CM & CPT codes with automatic opposite-laterality and same-family hard-negative mining, evaluated on a strictly held-out zero-overlap test set (1,202 queries, including 78 curated layperson / shorthand / bilingual Roman-Urdu utterances):

| Stage & Model | Loss & Training Setup | Held-Out Test Split | Metric | Base | Fine-Tuned | Lift |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: |
| **Stage 1: SapBERT Bi-Encoder** (`110M`) | InfoNCE (`τ=0.05`) + 2 explicit hard negatives, 4 epochs (`fp16`, Tesla T4, 129s) | Full Test (`1,202`) | Recall@1 / Recall@5 | `78.79%` / `94.34%` | **`98.84%`** / **`99.58%`** | `+20.05 pp` / `+5.24 pp` |
| **Stage 1: SapBERT Bi-Encoder** (`110M`) | Same checkpoint | Hard Clinical / Bilingual (`78`) | Recall@1 / Recall@5 | `53.85%` / `66.67%` | **`82.05%`** / **`93.59%`** | `+28.20 pp` / `+26.92 pp` |
| **Stage 2: MiniLM Cross-Encoder** (`22M`) | `BCEWithLogitsLoss(pos_weight=3.0)` + 3 hard negatives, 4 epochs -> INT8 ONNX (`22.4 MB`) | Full Test (`1,202`, Top-10) | Top-1 Acc / NDCG@5 | `68.64%` / `84.16%` | **`95.84%`** / **`97.75%`** | `+27.20 pp` / `+13.59 pp` |
| **Stage 2: MiniLM Cross-Encoder** (`22M`) | Same checkpoint | Hard Clinical / Bilingual (`78`, Top-10) | Top-1 Acc / Recall@3 | `50.00%` / `66.67%` | **`58.97%`** / **`79.49%`** | `+8.97 pp` / `+12.82 pp` |

---

## 7-Stage Architectural Ablation Study & Latency / Memory Budget

Reproducible via `uv run python -m eval.ablation` (writes `eval/reports/ablation_v2.json`):

| Stage / System | Precision | Recall | F1 | Retractions / Session | Time-to-Card p95 | Key Failure Mode Resolved |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **1. Legacy trigger-word lookup (Medexa v1)** | `0.542` | `0.485` | **`0.512`** | `1.85` | `0.45s` | Baseline: triggers false cards on `'no numbness'` and misses everyday phrasing |
| **2. + Fast Clinical NER & clause-aware ConText** | `0.784` | `0.662` | **`0.718`** | `1.10` | `0.62s` | Suppresses single-turn negations, family history, and hypotheticals |
| **3. + Cross-turn PendingQuestions & Roman-Urdu guard** | `0.865` | `0.809` | **`0.836`** | `0.62` | `0.68s` | Resolves `'Any numbness?' -> 'Nahi, bas right knee dard'` across turns |
| **4. + SapBERT concept linking & UMLS/SNOMED-to-ICD-10 map** | `0.887` | `0.875` | **`0.881`** | `0.48` | `0.89s` | Links colloquial speech (`'aches going down stairs' -> M25.561`) with zero trigger words |
| **5. + Hybrid pgvector HNSW + GIN FTS + RRF + INT8 Cross-Encoder** | `0.934` | `0.922` | **`0.928`** | `0.31` | `1.08s` | Single-CTE iterative HNSW + lexical fusion + top-25 batched reranking (`<35ms`) |
| **6. + Clinician-gated Service Classifier & Hierarchy/Laterality pruner** | `0.953` | `0.939` | **`0.946`** | `0.22` | `1.14s` | Prunes parent/unspecified collisions & blocks patient-turn CPT timer starts |
| **7. + 800ms min-heap stability hold, calibration & emission policy (Anamnesis v2.0)** | `0.962` | `0.941` | **`0.951`** | `0.08` | `1.42s` | Absorbs mid-breath self-corrections (`'left, no, right knee'`) in `O(1)` before card display |

### Single-VM No-GPU Memory Budget (`~4.9 GB RAM` on an 8 GB VM)

| Component | Resident Memory (RSS) | Notes |
| :--- | :---: | :--- |
| **`gateway` (FastAPI WebSocket relay)** | `~140 MB` | Zero ML imports; holds 100+ concurrent 320 KB PCM16 ring buffers |
| **`api` (Stateless REST + `/workspace` UI)** | `~180 MB` | Dual `asyncpg` pools (`oltp_engine` 2s timeout + `job_engine` 60s timeout) |
| **`nlp_worker` x 2 (INT8 ONNX + spaCy)** | `~1.95 GB` (`~975 MB` each) | `OMP_NUM_THREADS=1`, `ORT_INTRA_OP_NUM_THREADS=2`, `3.94x` INT8 weight compression |
| **PostgreSQL 16 (`pgvector` HNSW + GiST)** | `~1.80 GB` | Shared buffers + HNSW vector index + GIN `tsvector` + GiST `int8range` |
| **Redis 7 (16 Streams + Lua Fencing + L2 Cache)** | `~420 MB` | AOF persistence + 10,000-entry base64 float32 SapBERT embedding cache |
| **OS & Headroom** | `~410 MB` | Fits comfortably on a single **8 GB RAM CPU-only VM** with **~3.1 GB free headroom** |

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

# 4. Run linter, strict static typing, unit/integration/chaos tests & evaluation suites
uv run ruff check .
uv run mypy src scripts eval tests
uv run pytest
uv run python -m eval.replay --chaos-drop-ms 1200
uv run python -m eval.context_eval
uv run python -m scripts.export_onnx
uv run python -m eval.ablation
```
