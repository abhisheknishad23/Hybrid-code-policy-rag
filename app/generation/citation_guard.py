from __future__ import annotations

import re
from dataclasses import dataclass

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq

from app.retrieval.reranker import RerankedChunk
from app.schemas import CitationItem, DraftAnswer


SYSTEM_PROMPT = """You are a technical grounding assistant for codebases and internal policies.
Answer ONLY using the provided numbered context chunks.
Rules:
1. Every factual claim must map to one or more chunk_ids from the context.
2. Include concise verbatim quotes (<= 25 words) in citations.
3. Never invent file paths, policy IDs, function names, or rules not present in context.
4. If the context does not contain enough evidence to answer safely, set confidence_score <= 0.2,
   return an empty citations list, and state that evidence is insufficient.
"""


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


@dataclass(slots=True)
class GuardedResult:
    answer: str
    refused: bool
    refusal_reason: str | None
    confidence_score: float
    citations: list[CitationItem]


class CitationGuard:
    """Generates structured answers with Groq and enforces strict citation/threshold grounding."""

    def __init__(
        self,
        model_name: str = "llama-3.3-70b-versatile",
        api_key: str = "",
        temperature: float = 0.0,
        min_confidence: float = 0.35,
    ) -> None:
        if not api_key:
            raise ValueError("GROQ_API_KEY is missing. Set it in .env before querying.")
        self.min_confidence = min_confidence
        self._llm = ChatGroq(
            model=model_name,
            api_key=api_key,
            temperature=temperature,
        ).with_structured_output(DraftAnswer)

        self._prompt = ChatPromptTemplate.from_messages(
            [
                ("system", SYSTEM_PROMPT),
                ("human", "Question:\n{query}\n\nContext Chunks:\n{context}"),
            ]
        )

    @staticmethod
    def _format_context(hits: list[RerankedChunk]) -> str:
        blocks: list[str] = []
        for item in hits:
            doc: Document = item.chunk.document
            meta = doc.metadata
            blocks.append(
                f"[chunk_id={meta.get('chunk_id')} | source_type={meta.get('source_type')} "
                f"| file_path={meta.get('file_path')} | section={meta.get('section')} "
                f"| rerank={item.rerank_score:.4f}]\n{doc.page_content}"
            )
        return "\n\n---\n\n".join(blocks)

    @staticmethod
    def _verify_citations(
        citations: list[CitationItem],
        allowed_docs: dict[str, Document],
    ) -> list[CitationItem]:
        verified: list[CitationItem] = []
        for cit in citations:
            doc = allowed_docs.get(cit.chunk_id)
            if doc is None:
                continue

            doc_source = doc.metadata.get("source_type")
            doc_path = doc.metadata.get("file_path", "")
            if doc_source != cit.source_type or doc_path != cit.file_path:
                continue

            norm_quote = _normalize_text(cit.quote)
            norm_content = _normalize_text(doc.page_content)
            quote_tokens = [t for t in norm_quote.split(" ") if len(t) > 2]
            if not quote_tokens:
                continue

            matched = sum(1 for tok in quote_tokens if tok in norm_content)
            coverage = matched / len(quote_tokens)
            if coverage >= 0.65:
                verified.append(cit)
        return verified

    def generate_guarded(
        self,
        query: str,
        reranked_hits: list[RerankedChunk],
    ) -> GuardedResult:
        passing_hits = [h for h in reranked_hits if h.passed_threshold]
        if not passing_hits:
            return GuardedResult(
                answer="Insufficient evidence in indexed code and policy documents to answer safely.",
                refused=True,
                refusal_reason="below_reranker_threshold",
                confidence_score=0.0,
                citations=[],
            )

        allowed_docs: dict[str, Document] = {}
        for h in passing_hits:
            cid = h.chunk.document.metadata.get("chunk_id")
            if cid:
                allowed_docs[cid] = h.chunk.document

        context_str = self._format_context(passing_hits)
        draft: DraftAnswer = (self._prompt | self._llm).invoke(
            {"query": query, "context": context_str}
        )

        verified_citations = self._verify_citations(draft.citations, allowed_docs)
        if not verified_citations:
            return GuardedResult(
                answer="Insufficient evidence: generated claims could not be verified against retrieved chunks.",
                refused=True,
                refusal_reason="no_verified_citations",
                confidence_score=min(draft.confidence_score, 0.2),
                citations=[],
            )

        if draft.confidence_score < self.min_confidence:
            return GuardedResult(
                answer="Insufficient confidence to provide a grounded answer from current sources.",
                refused=True,
                refusal_reason="low_model_confidence",
                confidence_score=draft.confidence_score,
                citations=verified_citations,
            )

        return GuardedResult(
            answer=draft.answer.strip(),
            refused=False,
            refusal_reason=None,
            confidence_score=draft.confidence_score,
            citations=verified_citations,
        )
