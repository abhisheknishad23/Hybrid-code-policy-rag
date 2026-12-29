from __future__ import annotations

import math
import re
from dataclasses import dataclass

from app.retrieval.hybrid import RetrievedChunk


def _lexical_tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9_./-]+", text.lower()))


@dataclass(slots=True)
class RerankedChunk:
    chunk: RetrievedChunk
    rerank_score: float
    passed_threshold: bool


class CrossEncoderReranker:
    """Reranks hybrid candidates with a CrossEncoder and falls back cleanly if unavailable."""

    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        score_threshold: float = 0.15,
        use_fallback_on_error: bool = True,
    ) -> None:
        self.model_name = model_name
        self.score_threshold = score_threshold
        self.use_fallback_on_error = use_fallback_on_error
        self._model = None
        self._using_fallback = False

        try:
            from sentence_transformers import CrossEncoder  # type: ignore

            self._model = CrossEncoder(model_name)
        except Exception:
            if not use_fallback_on_error:
                raise
            self._using_fallback = True

    @staticmethod
    def _sigmoid(x: float) -> float:
        if x >= 0:
            z = math.exp(-x)
            return 1.0 / (1.0 + z)
        z = math.exp(x)
        return z / (1.0 + z)

    def _fallback_score(self, query: str, candidate: RetrievedChunk) -> float:
        q_tokens = _lexical_tokens(query)
        if not q_tokens:
            return 0.0
        doc = candidate.document
        doc_text = (
            f"{doc.metadata.get('file_path', '')} "
            f"{doc.metadata.get('section', '')} "
            f"{doc.page_content[:1200]}"
        )
        d_tokens = _lexical_tokens(doc_text)
        overlap = len(q_tokens & d_tokens) / len(q_tokens)
        # Blend normalized RRF signal with lexical overlap into [0, 1]
        rrf_component = min(candidate.rrf_score * 30.0, 1.0)
        return round(0.65 * overlap + 0.35 * rrf_component, 4)

    def rerank(
        self,
        query: str,
        candidates: list[RetrievedChunk],
        top_k: int = 5,
    ) -> list[RerankedChunk]:
        if not candidates:
            return []

        if self._model is not None and not self._using_fallback:
            pairs = [
                (
                    query,
                    f"[{c.document.metadata.get('source_type', 'doc')}: "
                    f"{c.document.metadata.get('file_path', '')}] {c.document.page_content[:1500]}",
                )
                for c in candidates
            ]
            raw_scores = self._model.predict(pairs)
            scored = [
                (candidate, round(self._sigmoid(float(raw_score)), 4))
                for candidate, raw_score in zip(candidates, raw_scores)
            ]
        else:
            scored = [
                (candidate, self._fallback_score(query, candidate))
                for candidate in candidates
            ]

        scored.sort(key=lambda item: item[1], reverse=True)
        top_items = scored[:top_k]

        return [
            RerankedChunk(
                chunk=candidate,
                rerank_score=score,
                passed_threshold=score >= self.score_threshold,
            )
            for candidate, score in top_items
        ]
