from langchain_core.embeddings import Embeddings
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import OpenAIEmbeddings

from app.config import Settings


def get_embeddings(cfg: Settings) -> Embeddings:
    provider = cfg.embedding_provider.lower().strip()
    if provider == "huggingface":
        return HuggingFaceEmbeddings(model_name=cfg.hf_embedding_model)
    if provider == "openai":
        if not cfg.openai_api_key:
            raise ValueError("OPENAI_API_KEY is required when EMBEDDING_PROVIDER=openai.")
        return OpenAIEmbeddings(model=cfg.embedding_model, api_key=cfg.openai_api_key)
    raise ValueError(f"Unsupported EMBEDDING_PROVIDER: {cfg.embedding_provider}")
