from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.config import settings
from app.generation.citation_guard import CitationGuard
from app.retrieval.hybrid import HybridRetriever, SourceFilter
from app.retrieval.reranker import CrossEncoderReranker


@dataclass(slots=True)
class EvalSample:
    sample_id: str
    query: str
    source_type: SourceFilter
    expected_sources: list[str]
    should_refuse: bool


def load_dataset(path: Path) -> list[EvalSample]:
    if not path.exists():
        raise FileNotFoundError(f"Golden dataset not found: {path}")

    samples: list[EvalSample] = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, raw in enumerate(f, start=1):
            line = raw.strip()
            if not line:
                continue
            obj: dict[str, Any] = json.loads(line)
            samples.append(
                EvalSample(
                    sample_id=str(obj.get("id", f"row-{line_no}")),
                    query=str(obj["query"]),
                    source_type=obj.get("source_type", "all"),
                    expected_sources=[str(s) for s in obj.get("expected_sources", [])],
                    should_refuse=bool(obj.get("should_refuse", False)),
                )
            )
    return samples


def _source_matches_expected(file_path: str, expected_sources: list[str]) -> bool:
    norm_path = file_path.replace("\\", "/").lstrip("/")
    for exp in expected_sources:
        norm_exp = exp.replace("\\", "/").lstrip("/")
        if norm_path == norm_exp or norm_path.endswith(norm_exp) or norm_exp in norm_path:
            return True
    return False


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Hybrid Code & Policy RAG.")
    parser.add_argument("--dataset", type=Path, default=Path("eval/golden_dataset.jsonl"))
    parser.add_argument("--candidate-k", type=int, default=20)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--report-out", type=Path, default=Path("eval/results/latest_report.json"))
    args = parser.parse_args()

    samples = load_dataset(args.dataset)
    if not samples:
        raise ValueError("Golden dataset is empty.")

    retriever = HybridRetriever(
        chroma_dir=settings.chroma_dir,
        bm25_path=settings.bm25_path,
        collection_name=settings.collection_name,
        embedding_model=settings.groq_chat_model,
        api_key=settings.groq_api_key,
    )
    reranker = CrossEncoderReranker(
        model_name=getattr(settings, "reranker_model", "cross-encoder/ms-marco-MiniLM-L-6-v2"),
        score_threshold=getattr(settings, "reranker_threshold", 0.15),
    )
    guard = CitationGuard(
        model_name=getattr(settings, "chat_model", "gpt-4o-mini"),
        api_key=settings.openai_api_key,
    )

    recall_hits = 0
    recall_total = 0

    citation_valid_total = 0
    citation_total = 0

    actual_refusals = 0
    refusal_accuracy_hits = 0
    latencies_ms: list[float] = []
    per_sample: list[dict[str, Any]] = []

    for s in samples:
        t0 = time.perf_counter()
        candidates = retriever.retrieve(
            query=s.query,
            candidate_k=args.candidate_k,
            source_type=s.source_type,
        )
        reranked = reranker.rerank(
            query=s.query,
            candidates=candidates,
            top_k=args.top_k,
        )
        guarded = guard.generate_guarded(query=s.query, reranked_hits=reranked)
        elapsed_ms = (time.perf_counter() - t0) * 1000
        latencies_ms.append(elapsed_ms)

        # 1. Recall@k (only for answerable queries with expected sources)
        sample_recall: float | None = None
        if not s.should_refuse and s.expected_sources:
            recall_total += 1
            retrieved_paths = [
                str(h.chunk.document.metadata.get("file_path", "")) for h in reranked
            ]
            hit = any(
                _source_matches_expected(path, s.expected_sources)
                for path in retrieved_paths
            )
            if hit:
                recall_hits += 1
            sample_recall = 1.0 if hit else 0.0

        # 2. Citation Precision (verified citations returned by CitationGuard)
        sample_cit_precision: float | None = None
        if not guarded.refused and guarded.citations:
            valid_c = sum(
                1
                for c in guarded.citations
                if _source_matches_expected(c.file_path, s.expected_sources)
            ) if s.expected_sources else 0
            citation_valid_total += valid_c
            citation_total += len(guarded.citations)
            sample_cit_precision = round(valid_c / len(guarded.citations), 4)

        # 3. Refusal metrics
        if guarded.refused:
            actual_refusals += 1
        if guarded.refused == s.should_refuse:
            refusal_accuracy_hits += 1

        per_sample.append(
            {
                "id": s.sample_id,
                "should_refuse": s.should_refuse,
                "refused": guarded.refused,
                "refusal_reason": guarded.refusal_reason,
                "recall_at_k": sample_recall,
                "citation_precision": sample_cit_precision,
                "citations_count": len(guarded.citations),
                "latency_ms": round(elapsed_ms, 2),
            }
        )

    recall_at_k = round(recall_hits / recall_total, 4) if recall_total else 0.0
    citation_precision = (
        round(citation_valid_total / citation_total, 4) if citation_total else 0.0
    )
    refusal_rate = round(actual_refusals / len(samples), 4)
    refusal_accuracy = round(refusal_accuracy_hits / len(samples), 4)
    avg_latency_ms = round(sum(latencies_ms) / len(latencies_ms), 2)

    summary = {
        "samples": len(samples),
        "top_k": args.top_k,
        f"recall_at_{args.top_k}": recall_at_k,
        "citation_precision": citation_precision,
        "refusal_rate": refusal_rate,
        "refusal_accuracy": refusal_accuracy,
        "avg_latency_ms": avg_latency_ms,
    }

    print(json.dumps(summary, indent=2))

    args.report_out.parent.mkdir(parents=True, exist_ok=True)
    args.report_out.write_text(
        json.dumps({"summary": summary, "results": per_sample}, indent=2),
        encoding="utf-8",
    )
    print(f"Saved report to {args.report_out}")


if __name__ == "__main__":
    main()
