"""Single-roundtrip PostgreSQL CTE hybrid retriever + weighted Reciprocal Rank Fusion (RRF).

Implements LLD v2.0 Section 6 & Safeguard #1:
  1. Short-circuits immediately (`return []`) with zero DB I/O if `not finding.entity.eligible`.
  2. Executes ONE transactional SQL round-trip combining three orthogonal signals:
     - Symbolic Map (`cui_snomed -> snomed_icd_map -> codes`)
     - Lexical FTS (`codes.tsv` GIN index via OR-relaxed `tsquery`)
     - Dense Semantic Vector (`code_embeddings.embedding <=> :qvec` HNSW cosine with
       `SET LOCAL hnsw.ef_search = 80; SET LOCAL hnsw.iterative_scan = relaxed_order;`)
  3. Fuses rankings via Weighted Reciprocal Rank Fusion (`k = 60`, `map_weight = 1.5`).
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Protocol
from uuid import UUID

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from anamnesis.domain.enums import CodeSystem
from anamnesis.nlp.link import LinkedFinding

DEFAULT_RRF_K = 60
DEFAULT_RRF_WEIGHTS: dict[str, float] = {
    "map": 1.5,
    "lexical": 1.0,
    "dense": 1.0,
}

_STOP_WORDS: frozenset[str] = frozenset(
    {"the", "and", "in", "of", "on", "to", "my", "is", "are", "with", "for", "a", "an"}
)
_WORD_RE = re.compile(r"[a-z0-9]+")

# Single-roundtrip PostgreSQL CTE uniting Symbolic Map + GIN FTS + pgvector HNSW
HYBRID_RETRIEVE_CTE_SQL = text(
    """
    WITH scoped_codes AS (
        SELECT c.code, c.label, c.parent_code, c.inclusion, c.tsv
        FROM codes c
        WHERE c.code_system = CAST(:code_system AS code_system)
          AND c.is_billable = true
          AND (
              CAST(:code_set_id AS uuid) IS NULL
              OR EXISTS (
                  SELECT 1 FROM code_set_members m
                  WHERE m.code_set_id = CAST(:code_set_id AS uuid)
                    AND m.code_system = c.code_system
                    AND m.code = c.code
              )
          )
    ),
    map_hits AS (
        SELECT sc.code,
               ROW_NUMBER() OVER (ORDER BY sim.map_group ASC, sim.map_priority ASC) AS rnk
        FROM cui_snomed cs
        JOIN snomed_icd_map sim ON sim.snomed_id = cs.snomed_id
        JOIN scoped_codes sc ON sc.code = sim.icd_code
        WHERE CAST(:cui AS varchar) IS NOT NULL AND cs.cui = CAST(:cui AS varchar)
        LIMIT 20
    ),
    lex_hits AS (
        SELECT sc.code,
               ROW_NUMBER() OVER (
                   ORDER BY ts_rank_cd(
                       sc.tsv, to_tsquery('english', CAST(:or_tsquery AS text))
                   ) DESC,
                            sc.code ASC
               ) AS rnk
        FROM scoped_codes sc
        WHERE CAST(:or_tsquery AS text) <> ''
          AND sc.tsv @@ to_tsquery('english', CAST(:or_tsquery AS text))
        LIMIT 40
    ),
    dense_hits AS (
        SELECT e.code,
               1.0 - (e.embedding <=> CAST(:qvec AS vector)) AS cosine,
               ROW_NUMBER() OVER (
                   ORDER BY e.embedding <=> CAST(:qvec AS vector) ASC, e.code ASC
               ) AS rnk
        FROM code_embeddings e
        JOIN scoped_codes sc ON sc.code = e.code
        WHERE e.code_system = CAST(:code_system AS code_system)
          AND e.model_name = CAST(:model_name AS text)
        ORDER BY e.embedding <=> CAST(:qvec AS vector) ASC
        LIMIT 40
    ),
    unioned_codes AS (
        SELECT code FROM map_hits
        UNION
        SELECT code FROM lex_hits
        UNION
        SELECT code FROM dense_hits
    )
    SELECT sc.code,
           sc.label,
           sc.parent_code,
           sc.inclusion,
           mh.rnk AS map_rank,
           lh.rnk AS lex_rank,
           dh.rnk AS dense_rank,
           COALESCE(dh.cosine, 0.0) AS dense_cosine
    FROM unioned_codes uc
    JOIN scoped_codes sc ON sc.code = uc.code
    LEFT JOIN map_hits mh ON mh.code = uc.code
    LEFT JOIN lex_hits lh ON lh.code = uc.code
    LEFT JOIN dense_hits dh ON dh.code = uc.code
    """
)


@dataclass(frozen=True, slots=True)
class RetrievedCandidate:
    """Candidate ICD-10-CM / CPT code produced by 3-way RRF fusion."""

    code_system: CodeSystem
    code: str
    label: str
    parent_code: str | None
    inclusion: tuple[str, ...]
    map_hit: bool
    lex_rank: int | None
    dense_rank: int | None
    dense_cosine: float
    fused_score: float


class HybridRetrieverProtocol(Protocol):
    async def retrieve_candidates(
        self,
        finding: LinkedFinding,
        *,
        code_system: CodeSystem = CodeSystem.ICD10CM,
        code_set_id: UUID | None = None,
        top_k: int = 25,
    ) -> list[RetrievedCandidate]: ...


def build_or_tsquery(raw_query: str) -> str:
    """Convert natural words into a safe OR-joined PostgreSQL `to_tsquery` string."""
    tokens = [
        tok
        for tok in _WORD_RE.findall(raw_query.lower())
        if len(tok) >= 2 and tok not in _STOP_WORDS
    ]
    unique = list(dict.fromkeys(tokens))[:12]
    return " | ".join(unique)


def reciprocal_rank_fusion(
    rankings: dict[str, list[str]],
    *,
    k: int = DEFAULT_RRF_K,
    weights: dict[str, float] | None = None,
) -> list[tuple[str, float]]:
    """Fuse ranked lists via Weighted Reciprocal Rank Fusion (`sum(w / (k + rank))`)."""
    active_weights = weights if weights is not None else DEFAULT_RRF_WEIGHTS
    fused: dict[str, float] = defaultdict(float)
    for source, codes in rankings.items():
        w = active_weights.get(source, 1.0)
        for rank_idx, code in enumerate(codes, start=1):
            fused[code] += w / (k + rank_idx)
    return sorted(fused.items(), key=lambda kv: (-kv[1], kv[0]))


def format_pgvector_literal(vec: list[float]) -> str:
    return "[" + ",".join(f"{v:.6f}" for v in vec) + "]"


class PostgresHybridRetriever:
    """Executes single-CTE Map + GIN FTS + pgvector HNSW retrieval (`iterative_scan`)."""

    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        *,
        ef_search: int = 80,
        rrf_k: int = DEFAULT_RRF_K,
        rrf_weights: dict[str, float] | None = None,
    ) -> None:
        self._factory = session_factory
        self._ef_search = ef_search
        self._rrf_k = rrf_k
        self._rrf_weights = rrf_weights or dict(DEFAULT_RRF_WEIGHTS)

    async def retrieve_candidates(
        self,
        finding: LinkedFinding,
        *,
        code_system: CodeSystem = CodeSystem.ICD10CM,
        code_set_id: UUID | None = None,
        top_k: int = 25,
    ) -> list[RetrievedCandidate]:
        # Safeguard #1: short-circuit ineligible findings with zero DB round-trips!
        if not finding.entity.eligible:
            return []

        or_tsq = build_or_tsquery(finding.lexical_query)
        qvec_str = format_pgvector_literal(finding.embedding)

        async with self._factory() as db, db.begin():
            await db.execute(text(f"SET LOCAL hnsw.ef_search = {int(self._ef_search)}"))
            await db.execute(text("SET LOCAL hnsw.iterative_scan = relaxed_order"))

            res = await db.execute(
                HYBRID_RETRIEVE_CTE_SQL,
                {
                    "code_system": code_system.value,
                    "code_set_id": code_set_id,
                    "cui": finding.cui,
                    "or_tsquery": or_tsq,
                    "qvec": qvec_str,
                    "model_name": finding.model_name,
                },
            )
            raw_rows = res.all()

        if not raw_rows:
            return []

        by_code: dict[
            str, tuple[str, str | None, tuple[str, ...], int | None, int | None, int | None, float]
        ] = {}
        map_pairs: list[tuple[int, str]] = []
        lex_pairs: list[tuple[int, str]] = []
        dense_pairs: list[tuple[int, str]] = []

        for row in raw_rows:
            code_val = str(row[0])
            label_val = str(row[1])
            parent_val = str(row[2]) if row[2] is not None else None
            inc_val = tuple(row[3] or ())
            m_rnk = int(row[4]) if row[4] is not None else None
            l_rnk = int(row[5]) if row[5] is not None else None
            d_rnk = int(row[6]) if row[6] is not None else None
            d_cos = float(row[7] or 0.0)

            by_code[code_val] = (label_val, parent_val, inc_val, m_rnk, l_rnk, d_rnk, d_cos)
            if m_rnk is not None:
                map_pairs.append((m_rnk, code_val))
            if l_rnk is not None:
                lex_pairs.append((l_rnk, code_val))
            if d_rnk is not None:
                dense_pairs.append((d_rnk, code_val))

        rankings = {
            "map": [c for _, c in sorted(map_pairs)],
            "lexical": [c for _, c in sorted(lex_pairs)],
            "dense": [c for _, c in sorted(dense_pairs)],
        }
        fused_list = reciprocal_rank_fusion(rankings, k=self._rrf_k, weights=self._rrf_weights)[
            :top_k
        ]

        candidates: list[RetrievedCandidate] = []
        for code_val, fused_score in fused_list:
            label_v, parent_v, inc_v, m_rnk, l_rnk, d_rnk, d_cos = by_code[code_val]
            candidates.append(
                RetrievedCandidate(
                    code_system=code_system,
                    code=code_val,
                    label=label_v,
                    parent_code=parent_v,
                    inclusion=inc_v,
                    map_hit=(m_rnk is not None),
                    lex_rank=l_rnk,
                    dense_rank=d_rnk,
                    dense_cosine=round(d_cos, 4),
                    fused_score=round(fused_score, 6),
                )
            )
        return candidates
