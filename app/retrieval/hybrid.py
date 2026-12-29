from __future__ import annotations

import pickle
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from rank_bm25 import BM25Okapi
from langchain_core.embeddings import Embeddings





SourceFilter = Literal["all", "policy", "code"]


def _tokenize_for_bm25(text: str) -> list[str]:
    """Preserves identifiers like SEC-402, snake_case, and camelCase tokens."""
    lowered = text.lower()
    return re.findall(r"[a-z0-9_./-]+", lowered)


@dataclass(slots=True)
class RetrievedChunk:
    document: Document
    rrf_score: float
    bm25_rank: int | None = None
    dense_rank: int | None = None


class HybridRetriever:
    """Combines persisted BM25Okapi and Chroma dense retrieval using Reciprocal Rank Fusion."""

    def __init__(
        self,
        chroma_dir: Path,
        bm25_path: Path,
        collection_name: str,
        embeddings: Embeddings,
        bm25_weight: float = 0.45,
        dense_weight: float = 0.55,
        rrf_k: int = 60,
    ) -> None:
        if not bm25_path.exists():
            raise FileNotFoundError(f"BM25 index not found at {bm25_path}. Run ingest_cli first.")
        if not chroma_dir.exists():
            raise FileNotFoundError(f"Chroma directory not found at {chroma_dir}. Run ingest_cli first.")

        self.bm25_weight = bm25_weight
        self.dense_weight = dense_weight
        self.rrf_k = rrf_k

        with bm25_path.open("rb") as f:
            payload: list[dict] = pickle.load(f)

        self._corpus_docs: list[Document] = [
            Document(page_content=item["page_content"], metadata=item["metadata"])
            for item in payload
        ]
        self._doc_by_id: dict[str, Document] = {
            doc.metadata["chunk_id"]: doc
            for doc in self._corpus_docs
            if "chunk_id" in doc.metadata
        }

        tokenized_corpus = [
            _tokenize_for_bm25(
                f"{doc.metadata.get('file_path', '')} "
                f"{doc.metadata.get('section', '')} "
                f"{doc.page_content}"
            )
            for doc in self._corpus_docs
        ]
        self._bm25 = BM25Okapi(tokenized_corpus) if tokenized_corpus else None

        embeddings: Embeddings
        #embeddings = OpenAIEmbeddings(model=embedding_model, api_key=api_key)
        self._vectorstore = Chroma(
            collection_name=collection_name,
            embedding_function=embeddings,
            persist_directory=str(chroma_dir),
        )

    @staticmethod
    def _matches_filter(doc: Document, source_type: SourceFilter) -> bool:
        if source_type == "all":
            return True
        return doc.metadata.get("source_type") == source_type

    def _search_bm25(
        self,
        query: str,
        top_k: int,
        source_type: SourceFilter,
    ) -> list[tuple[str, int]]:
        if self._bm25 is None or not self._corpus_docs:
            return []

        scores = self._bm25.get_scores(_tokenize_for_bm25(query))
        ranked_indices = sorted(
            range(len(scores)),
            key=lambda idx: scores[idx],
            reverse=True,
        )

        results: list[tuple[str, int]] = []
        rank = 1
        for idx in ranked_indices:
            doc = self._corpus_docs[idx]
            if not self._matches_filter(doc, source_type):
                continue
            chunk_id = doc.metadata.get("chunk_id")
            if not chunk_id:
                continue
            results.append((chunk_id, rank))
            rank += 1
            if len(results) >= top_k:
                break
        return results

    def _search_dense(
        self,
        query: str,
        top_k: int,
        source_type: SourceFilter,
    ) -> list[tuple[str, int, Document]]:
        chroma_filter = None if source_type == "all" else {"source_type": source_type}
        raw_hits = self._vectorstore.similarity_search(
            query=query,
            k=top_k,
            filter=chroma_filter,
        )

        results: list[tuple[str, int, Document]] = []
        for rank, doc in enumerate(raw_hits, start=1):
            chunk_id = doc.metadata.get("chunk_id")
            if not chunk_id:
                continue
            results.append((chunk_id, rank, doc))
        return results

    def retrieve(
        self,
        query: str,
        candidate_k: int = 20,
        source_type: SourceFilter = "all",
    ) -> list[RetrievedChunk]:
        """Runs BM25 and dense search in parallel-style fusion and returns RRF-ranked chunks."""
        bm25_hits = self._search_bm25(query=query, top_k=candidate_k, source_type=source_type)
        dense_hits = self._search_dense(query=query, top_k=candidate_k, source_type=source_type)

        scores: dict[str, float] = {}
        bm25_ranks: dict[str, int] = {}
        dense_ranks: dict[str, int] = {}
        docs_map: dict[str, Document] = {}

        for chunk_id, rank in bm25_hits:
            bm25_ranks[chunk_id] = rank
            scores[chunk_id] = scores.get(chunk_id, 0.0) + self.bm25_weight / (self.rrf_k + rank)
            if chunk_id in self._doc_by_id:
                docs_map[chunk_id] = self._doc_by_id[chunk_id]

        for chunk_id, rank, doc in dense_hits:
            dense_ranks[chunk_id] = rank
            scores[chunk_id] = scores.get(chunk_id, 0.0) + self.dense_weight / (self.rrf_k + rank)
            docs_map[chunk_id] = self._doc_by_id.get(chunk_id, doc)

        ordered_ids = sorted(scores.keys(), key=lambda cid: scores[cid], reverse=True)
        return [
            RetrievedChunk(
                document=docs_map[cid],
                rrf_score=round(scores[cid], 6),
                bm25_rank=bm25_ranks.get(cid),
                dense_rank=dense_ranks.get(cid),
            )
            for cid in ordered_ids
        ]
