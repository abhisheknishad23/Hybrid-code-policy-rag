import time
from app.config import settings
from app.ingestion.embeddings import get_embeddings
from app.retrieval.hybrid import HybridRetriever
from app.retrieval.reranker import CrossEncoderReranker


def main() -> None:
    t0 = time.perf_counter()
    embeddings = get_embeddings(settings)
    retriever = HybridRetriever(
        chroma_dir=settings.chroma_dir,
        bm25_path=settings.bm25_path,
        collection_name=settings.collection_name,
        embeddings=embeddings,
    )
    reranker = CrossEncoderReranker(
        model_name=settings.reranker_model,
        score_threshold=settings.reranker_threshold,
    )

    test_queries = [
        ("SEC-402 password policy", "policy"),
        ("verify_token signature", "code"),
        ("quantum teleportation billing rule", "all"),
    ]

    for query, source_filter in test_queries:
        q_start = time.perf_counter()
        candidates = retriever.retrieve(query=query, candidate_k=15, source_type=source_filter)
        top_hits = reranker.rerank(query=query, candidates=candidates, top_k=3)
        elapsed_ms = (time.perf_counter() - q_start) * 1000

        print(f"\nQuery: {query!r} | filter={source_filter} | {elapsed_ms:.1f} ms")
        for i, item in enumerate(top_hits, start=1):
            meta = item.chunk.document.metadata
            print(
                f"  #{i} score={item.rerank_score:.4f} pass={item.passed_threshold} "
                f"bm25={item.chunk.bm25_rank} dense={item.chunk.dense_rank} "
                f"src={meta.get('source_type')} file={meta.get('file_path')}"
            )

    print(f"\nTotal verification time: {(time.perf_counter() - t0):.2f}s")


if __name__ == "__main__":
    main()
