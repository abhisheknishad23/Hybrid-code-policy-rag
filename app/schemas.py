from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, Field


SourceFilter = Literal["all", "policy", "code"]


class CitationItem(BaseModel):
    chunk_id: str = Field(..., min_length=1)
    file_path: str = Field(..., min_length=1)
    source_type: Literal["policy", "code"]
    quote: str = Field(..., min_length=1, max_length=400)


class DraftAnswer(BaseModel):
    answer: str
    confidence_score: float = Field(..., ge=0.0, le=1.0)
    citations: list[CitationItem] = Field(default_factory=list)


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=2, max_length=2000)
    source_type: SourceFilter = "all"
    candidate_k: int = Field(default=20, ge=5, le=50)
    top_k: int = Field(default=5, ge=1, le=10)


class RetrievedDebugItem(BaseModel):
    chunk_id: str
    file_path: str
    source_type: str
    section: str
    rrf_score: float
    rerank_score: float
    passed_threshold: bool


class QueryResponse(BaseModel):
    request_id: str
    query: str
    answer: str
    refused: bool
    refusal_reason: str | None = None
    confidence_score: float = Field(ge=0.0, le=1.0)
    citations: list[CitationItem] = Field(default_factory=list)
    latency_ms: float
    retrieved_debug: list[RetrievedDebugItem] = Field(default_factory=list)


class IngestResponse(BaseModel):
    request_id: str
    documents_loaded: int
    total_chunks: int
    policy_chunks: int
    code_chunks: int
    latency_ms: float
