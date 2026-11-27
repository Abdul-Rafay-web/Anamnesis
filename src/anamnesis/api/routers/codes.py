"""Lexical clinical code search router powered by PostgreSQL TSVECTOR + GIN."""

from __future__ import annotations

from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, Query
from pydantic import BaseModel

from anamnesis.api.deps import get_code_repo, get_current_user
from anamnesis.db.repositories import CodeRepositoryProtocol
from anamnesis.domain.enums import CodeSystem
from anamnesis.domain.models import AuthenticatedPrincipal

router = APIRouter(prefix="/v1/codes", tags=["codes"])


class CodeSearchItem(BaseModel):
    code_system: CodeSystem
    code: str
    label: str
    parent_code: str | None
    is_billable: bool
    is_timed: bool
    unit_minutes: int | None
    rank: float


class CodeSearchResponse(BaseModel):
    query: str
    count: int
    results: list[CodeSearchItem]


@router.get("/search", response_model=CodeSearchResponse)
async def search_codes(
    q: Annotated[str, Query(min_length=1, max_length=120, description="Search query or code")],
    _principal: Annotated[AuthenticatedPrincipal, Depends(get_current_user)],
    code_repo: Annotated[CodeRepositoryProtocol, Depends(get_code_repo)],
    code_system: Annotated[CodeSystem | None, Query()] = None,
    code_set_id: Annotated[UUID | None, Query()] = None,
    limit: Annotated[int, Query(ge=1, le=50)] = 20,
) -> CodeSearchResponse:
    """Sub-15ms PostgreSQL GIN tsvector + code-prefix search over ICD-10-CM and clean CPT."""
    hits = await code_repo.search_lexical(
        q,
        code_system=code_system,
        code_set_id=code_set_id,
        limit=limit,
    )
    items = [
        CodeSearchItem(
            code_system=hit.code.code_system,
            code=hit.code.code,
            label=hit.code.label,
            parent_code=hit.code.parent_code,
            is_billable=hit.code.is_billable,
            is_timed=hit.code.is_timed,
            unit_minutes=hit.code.unit_minutes,
            rank=hit.rank,
        )
        for hit in hits
    ]
    return CodeSearchResponse(query=q, count=len(items), results=items)
