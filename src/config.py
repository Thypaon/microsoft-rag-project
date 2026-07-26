"""
Proje genelinde kullanılan ayarları .env dosyasından (veya ortam
değişkenlerinden) okuyup tek bir yerden yönetir.
"""
import os
from dataclasses import dataclass
from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    ollama_base_url: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    llm_model: str = os.getenv("LLM_MODEL", "llama3.1")
    embed_model: str = os.getenv("EMBED_MODEL", "nomic-embed-text")

    chroma_db_dir: str = os.getenv("CHROMA_DB_DIR", "data/vector_db")
    chroma_collection_name: str = os.getenv("CHROMA_COLLECTION_NAME", "rag_collection")

    chunk_size: int = int(os.getenv("CHUNK_SIZE", "800"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "120"))

    top_k: int = int(os.getenv("TOP_K", "4"))


settings = Settings()
