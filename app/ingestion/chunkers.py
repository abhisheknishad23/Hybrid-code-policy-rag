import hashlib
from langchain_core.documents import Document
from langchain_text_splitters import (
    Language,
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)


EXT_TO_LANGUAGE: dict[str, Language] = {
    ".py": Language.PYTHON,
    ".js": Language.JS,
    ".ts": Language.TS,
}


def _make_chunk_id(file_path: str, index: int, content: str) -> str:
    digest = hashlib.sha1(f"{file_path}:{index}:{content[:120]}".encode("utf-8")).hexdigest()[:10]
    return f"{file_path}::c{index}::{digest}"


def chunk_documents(
    docs: list[Document],
    policy_chunk_size: int = 900,
    policy_chunk_overlap: int = 150,
    code_chunk_size: int = 700,
    code_chunk_overlap: int = 100,
) -> list[Document]:
    """Splits policy docs by headings + size, and code files by AST-aware language splitters."""
    header_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=[
            ("#", "h1"),
            ("##", "h2"),
            ("###", "h3"),
        ],
        strip_headers=False,
    )
    policy_fallback = RecursiveCharacterTextSplitter(
        chunk_size=policy_chunk_size,
        chunk_overlap=policy_chunk_overlap,
    )

    chunked: list[Document] = []

    for doc in docs:
        source_type = doc.metadata.get("source_type", "policy")
        file_path = doc.metadata.get("file_path", "unknown")
        ext = doc.metadata.get("ext", "")

        if source_type == "policy":
            if ext == ".md":
                sections = header_splitter.split_text(doc.page_content)
                pieces: list[Document] = []
                for sec in sections:
                    merged_meta = {**doc.metadata, **sec.metadata}
                    section_label = (
                        sec.metadata.get("h3")
                        or sec.metadata.get("h2")
                        or sec.metadata.get("h1")
                        or "general"
                    )
                    merged_meta["section"] = section_label
                    sub_docs = policy_fallback.create_documents(
                        [sec.page_content], metadatas=[merged_meta]
                    )
                    pieces.extend(sub_docs)
            else:
                meta = {**doc.metadata, "section": "body"}
                pieces = policy_fallback.create_documents([doc.page_content], metadatas=[meta])

        else:
            lang = EXT_TO_LANGUAGE.get(ext)
            if lang is not None:
                code_splitter = RecursiveCharacterTextSplitter.from_language(
                    language=lang,
                    chunk_size=code_chunk_size,
                    chunk_overlap=code_chunk_overlap,
                )
            else:
                code_splitter = RecursiveCharacterTextSplitter(
                    chunk_size=code_chunk_size,
                    chunk_overlap=code_chunk_overlap,
                )
            meta = {**doc.metadata, "section": "code_block"}
            pieces = code_splitter.create_documents([doc.page_content], metadatas=[meta])

        for idx, piece in enumerate(pieces):
            content = piece.page_content.strip()
            if not content:
                continue
            chunk_id = _make_chunk_id(file_path, idx, content)
            piece.metadata["chunk_id"] = chunk_id
            piece.metadata["chunk_index"] = idx
            chunked.append(piece)

    return chunked
