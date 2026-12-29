from __future__ import annotations

import time
import uuid
from fastapi import FastAPI, HTTPException

from app.config import settings
from app.generation.citation_guard import CitationGuard
from app.ingestion.chunkers import chunk_documents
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


app = FastAPI(
    title="Hybrid Code & Policy RAG with Citation Guard",
    version="0.1.0",
)

_retriever: HybridRetriever | None = None
_reranker: CrossEncoderReranker | None = None
_guard: CitationGuard | None = None


def _get_services() -> tuple[HybridRetriever, CrossEncoderReranker, CitationGuard]:
    global _retriever, _reranker, _guard
    if _retriever is None:
        _retriever = HybridRetriever(
            chroma_dir=settings.chroma_dir,
            bm25_path=settings.bm25_path,
            collection_name=settings.collection_name,
            embedding_model=settings.embedding_model,
            api_key=settings.openai_api_key,
        )
    if _reranker is None:
        _reranker = CrossEncoderReranker(
            model_name=getattr(settings, "reranker_model", "cross-encoder/ms-marco-MiniLM-L-6-v2"),
            score_threshold=getattr(settings, "reranker_threshold", 0.15),
        )
    if _guard is None:
        _guard = CitationGuard(
            model_name=getattr(settings, "chat_model", "gpt-4o-mini"),
            api_key=settings.openai_api_key,
        )
    return _retriever, _reranker, _guard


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
        stats = build_and_persist_indexes(
            chunks=chunks,
            chroma_dir=settings.chroma_dir,
            bm25_path=settings.bm25_path,
            collection_name=settings.collection_name,
            embedding_model=settings.embedding_model,
            api_key=settings.openai_api_key,
        )
        # Reset cached retriever so new indexes are loaded on next query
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
            rrf_score=item.rrf_score,
            rerank_score=item.rerank_score,
            passed_threshold=item.passed_threshold,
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
