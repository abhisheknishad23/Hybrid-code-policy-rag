import pickle
from pathlib import Path
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_core.embeddings import Embeddings


def build_and_persist_indexes(
    chunks: list[Document],
    chroma_dir: Path,
    bm25_path: Path,
    collection_name: str,
    embeddings: Embeddings,
) -> dict[str, int]:
    """Persists Chroma vector store and BM25 corpus pickle for hybrid retrieval."""
    if not chunks:
        raise ValueError("No chunks generated; check data/raw for supported files.")

    chroma_dir.mkdir(parents=True, exist_ok=True)
    bm25_path.parent.mkdir(parents=True, exist_ok=True)

    # embeddings = OpenAIEmbeddings(model=embedding_model, api_key=api_key)
    #embeddings: Embeddings

    ids = [c.metadata["chunk_id"] for c in chunks]
    vectorstore = Chroma(
        collection_name=collection_name,
        embedding_function=embeddings,
        persist_directory=str(chroma_dir),
    )
    # Upsert-style refresh by IDs to stay idempotent across re-runs
    vectorstore.add_documents(documents=chunks, ids=ids)

    payload = [
        {"page_content": c.page_content, "metadata": c.metadata}
        for c in chunks
    ]
    with bm25_path.open("wb") as f:
        pickle.dump(payload, f)

    return {
        "total_chunks": len(chunks),
        "policy_chunks": sum(1 for c in chunks if c.metadata.get("source_type") == "policy"),
        "code_chunks": sum(1 for c in chunks if c.metadata.get("source_type") == "code"),
    }
