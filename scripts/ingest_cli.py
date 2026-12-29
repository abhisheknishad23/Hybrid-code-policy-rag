import json
from app.config import settings
from app.ingestion.chunkers import chunk_documents
from app.ingestion.indexer import build_and_persist_indexes
from app.ingestion.loaders import load_raw_documents


def main() -> None:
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
    print("Ingestion complete:", json.dumps(stats, indent=2))
    if chunks:
        sample = chunks[0]
        print("Sample metadata:", sample.metadata)


if __name__ == "__main__":
    main()
