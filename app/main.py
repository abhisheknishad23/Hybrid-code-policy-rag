from __future__ import annotations

import time
import uuid
from fastapi import FastAPI, HTTPException

from app.config import settings
from app.generation.citation_guard import CitationGuard
from app.ingestion.chunkers import chunk_documents
from app.ingestion.embeddings import get_embeddings
from app.ingestion.indexer import build_and_persist_indexes
from app.ingestion.loaders import load_raw_documents
from app.retrieval.hybrid import HybridRetriever
from app.retrieval.reranker import CrossEncoderReranker
from app.schemas import (
    IngestResponse,
    QueryRequest,
    QueryResponse,
    RetrievedDebugItem,
)
from pathlib import Path
from fastapi.responses import FileResponse
import os
from fastapi.middleware.cors import CORSMiddleware

UI_FILE = Path(__file__).resolve().parent.parent / "ui" / "index.html"

app = FastAPI(
    title="Hybrid Code & Policy RAG with Citation Guard",
    version="0.1.0",
)

_retriever: HybridRetriever | None = None
_reranker: CrossEncoderReranker | None = None
_guard: CitationGuard | None = None

raw_origins = os.getenv(
    "CORS_ALLOW_ORIGINS",
    "http://127.0.0.1:8000,http://localhost:8000,http://127.0.0.1:5173,http://localhost:3000",
)
allow_origins = [o.strip() for o in raw_origins.split(",") if o.strip()]

app.add_middleware(
    CORSMiddleware,
    allow_origins=allow_origins,
    allow_origin_regex=r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$",
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization"],
)

@app.get("/ui", include_in_schema=False)
def serve_ui() -> FileResponse:
    if not UI_FILE.exists():
        raise HTTPException(
            status_code=404,
            detail=f"UI file not found at {UI_FILE}",
        )
    return FileResponse(UI_FILE)

def _get_services() -> tuple[HybridRetriever, CrossEncoderReranker, CitationGuard]:
    global _retriever, _reranker, _guard
    if _retriever is None:
        embeddings = get_embeddings(settings)
        _retriever = HybridRetriever(
            chroma_dir=settings.chroma_dir,
            bm25_path=settings.bm25_path,
            collection_name=settings.collection_name,
            embeddings=embeddings,
        )
    if _reranker is None:
        _reranker = CrossEncoderReranker(
            model_name=settings.reranker_model,
            score_threshold=settings.reranker_threshold,
        )
    if _guard is None:
        _guard = CitationGuard(
            model_name=settings.groq_chat_model,
            api_key=settings.groq_api_key,
        )
    return _retriever, _reranker, _guard


@app.get("/")
def root() -> dict[str, object]:
    return {
        "service": "Hybrid Code & Policy RAG with Citation Guard",
        "status": "ok",
        "endpoints": ["/health", "/ingest", "/query", "/docs"],
    }


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/ingest", response_model=IngestResponse)
def ingest() -> IngestResponse:
    global _retriever
    req_id = str(uuid.uuid4())
    t0 = time.perf_counter()

    try:
        docs = load_raw_documents(settings.raw_data_dir)
        chunks = chunk_documents(
            docs,
            policy_chunk_size=settings.policy_chunk_size,
            policy_chunk_overlap=settings.policy_chunk_overlap,
            code_chunk_size=settings.code_chunk_size,
            code_chunk_overlap=settings.code_chunk_overlap,
        )
        embeddings = get_embeddings(settings)
        stats = build_and_persist_indexes(
            chunks=chunks,
            chroma_dir=settings.chroma_dir,
            bm25_path=settings.bm25_path,
            collection_name=settings.collection_name,
            embeddings=embeddings,
        )
        _retriever = None
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    latency_ms = round((time.perf_counter() - t0) * 1000, 2)
    return IngestResponse(
        request_id=req_id,
        documents_loaded=len(docs),
        total_chunks=stats["total_chunks"],
        policy_chunks=stats["policy_chunks"],
        code_chunks=stats["code_chunks"],
        latency_ms=latency_ms,
    )


@app.post("/query", response_model=QueryResponse)
def query_rag(payload: QueryRequest) -> QueryResponse:
    req_id = str(uuid.uuid4())
    t0 = time.perf_counter()

    try:
        retriever, reranker, guard = _get_services()
        candidates = retriever.retrieve(
            query=payload.query,
            candidate_k=payload.candidate_k,
            source_type=payload.source_type,
        )
        reranked = reranker.rerank(
            query=payload.query,
            candidates=candidates,
            top_k=payload.top_k,
        )
        guarded = guard.generate_guarded(
            query=payload.query,
            reranked_hits=reranked,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    debug_items = [
        RetrievedDebugItem(
            chunk_id=str(item.chunk.document.metadata.get("chunk_id", "")),
            file_path=str(item.chunk.document.metadata.get("file_path", "")),
            source_type=str(item.chunk.document.metadata.get("source_type", "")),
            section=str(item.chunk.document.metadata.get("section", "")),
            rrf_score=float(getattr(item.chunk, "rrf_score", 0.0)),
            rerank_score=float(item.rerank_score),
            passed_threshold=bool(item.passed_threshold),
        )
        for item in reranked
    ]


    latency_ms = round((time.perf_counter() - t0) * 1000, 2)
    return QueryResponse(
        request_id=req_id,
        query=payload.query,
        answer=guarded.answer,
        refused=guarded.refused,
        refusal_reason=guarded.refusal_reason,
        confidence_score=guarded.confidence_score,
        citations=guarded.citations,
        latency_ms=latency_ms,
        retrieved_debug=debug_items,
    )
