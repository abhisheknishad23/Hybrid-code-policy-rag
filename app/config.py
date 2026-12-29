# from pathlib import Path
# from pydantic import Field
# from pydantic_settings import BaseSettings, SettingsConfigDict


# class Settings(BaseSettings):
#     model_config = SettingsConfigDict(env_file=".env", extra="ignore")

#     openai_api_key: str = Field(default="", alias="OPENAI_API_KEY")
#     embedding_model: str = "text-embedding-3-small"

#     raw_data_dir: Path = Path("data/raw")
#     processed_dir: Path = Path("data/processed")
#     chroma_dir: Path = Path("data/processed/chroma")
#     bm25_path: Path = Path("data/processed/bm25_chunks.pkl")

#     collection_name: str = "hybrid_code_policy_rag"
#     policy_chunk_size: int = 900
#     policy_chunk_overlap: int = 150
#     code_chunk_size: int = 700
#     code_chunk_overlap: int = 100


# settings = Settings()

# ==============
#  use groq api 
# =============

from pathlib import Path
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    groq_api_key: str = Field(default="", alias="GROQ_API_KEY")
    groq_chat_model: str = Field(default="llama-3.3-70b-versatile", alias="GROQ_CHAT_MODEL")

    embedding_provider: str = Field(default="huggingface", alias="EMBEDDING_PROVIDER")
    hf_embedding_model: str = Field(
        default="sentence-transformers/all-MiniLM-L6-v2",
        alias="HF_EMBEDDING_MODEL",
    )
    openai_api_key: str = Field(default="", alias="OPENAI_API_KEY")
    embedding_model: str = "text-embedding-3-small"

    raw_data_dir: Path = Path("data/raw")
    processed_dir: Path = Path("data/processed")
    chroma_dir: Path = Path("data/processed/chroma")
    bm25_path: Path = Path("data/processed/bm25_chunks.pkl")

    collection_name: str = "hybrid_code_policy_rag"
    policy_chunk_size: int = 900
    policy_chunk_overlap: int = 150
    code_chunk_size: int = 700
    code_chunk_overlap: int = 100
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    reranker_threshold: float = 0.15


settings = Settings()
