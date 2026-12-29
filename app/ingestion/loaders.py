from pathlib import Path
import hashlib
from langchain_core.documents import Document


SUPPORTED_POLICY_EXTS = {".md", ".txt"}
SUPPORTED_CODE_EXTS = {".py", ".js", ".ts"}


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            h.update(block)
    return h.hexdigest()[:12]


def load_raw_documents(raw_dir: Path) -> list[Document]:
    """Loads policy (.md/.txt) and code (.py/.js/.ts) files with base metadata."""
    if not raw_dir.exists():
        raise FileNotFoundError(f"Raw data directory not found: {raw_dir}")

    docs: list[Document] = []
    for path in sorted(raw_dir.rglob("*")):
        if not path.is_file():
            continue

        ext = path.suffix.lower()
        rel_path = path.relative_to(raw_dir).as_posix()
        doc_hash = _file_sha256(path)

        if ext in SUPPORTED_POLICY_EXTS:
            text = path.read_text(encoding="utf-8", errors="replace")
            docs.append(
                Document(
                    page_content=text,
                    metadata={
                        "source_type": "policy",
                        "file_name": path.name,
                        "file_path": rel_path,
                        "ext": ext,
                        "doc_hash": doc_hash,
                    },
                )
            )
        elif ext in SUPPORTED_CODE_EXTS:
            text = path.read_text(encoding="utf-8", errors="replace")
            docs.append(
                Document(
                    page_content=text,
                    metadata={
                        "source_type": "code",
                        "file_name": path.name,
                        "file_path": rel_path,
                        "ext": ext,
                        "doc_hash": doc_hash,
                    },
                )
            )

    return docs
