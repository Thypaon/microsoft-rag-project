"""
ChromaDB üzerinde ince bir katman: chunk ekleme, benzerlik araması ve
koleksiyonu sıfırlama gibi işlemleri tek bir sınıfta toplar.

ChromaDB'yi tercih etme sebebi: kurulumu tek satır (pip install chromadb),
diske kalıcı (persistent) yazabiliyor ve ekstra bir sunucu/servis
çalıştırmaya gerek yok — staj projesi için ideal.
"""
from __future__ import annotations

import hashlib
from typing import List, Dict

import chromadb

from .config import settings
from .embeddings import OllamaEmbedder


def _make_id(source: str, chunk_index: int, text: str) -> str:
    # Aynı içerik tekrar eklenirse aynı ID'yi üretip upsert yapmak için
    # deterministik bir hash kullanıyoruz.
    raw = f"{source}::{chunk_index}::{text[:50]}"
    return hashlib.md5(raw.encode("utf-8")).hexdigest()


class VectorStore:
    def __init__(self, persist_dir: str | None = None, collection_name: str | None = None):
        self.persist_dir = persist_dir or settings.chroma_db_dir
        self.collection_name = collection_name or settings.chroma_collection_name
        self.client = chromadb.PersistentClient(
            path=self.persist_dir,
            settings=chromadb.config.Settings(anonymized_telemetry=False),
        )
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        self.embedder = OllamaEmbedder()

    def add_chunks(self, chunks: List[Dict], batch_size: int = 32) -> int:
        """Chunk'ları embed edip koleksiyona ekler. Eklenen chunk sayısını döner."""
        total_added = 0
        for i in range(0, len(chunks), batch_size):
            batch = chunks[i:i + batch_size]
            texts = [c["text"] for c in batch]
            ids = [_make_id(c["source"], c["metadata"].get("chunk_index", 0), c["text"]) for c in batch]
            metadatas = [{"source": c["source"], **c["metadata"]} for c in batch]

            embeddings = self.embedder.embed_batch(texts)

            self.collection.upsert(
                ids=ids,
                embeddings=embeddings,
                documents=texts,
                metadatas=metadatas,
            )
            total_added += len(batch)
        return total_added

    def search(self, query: str, top_k: int | None = None) -> List[Dict]:
        top_k = top_k or settings.top_k
        query_embedding = self.embedder.embed_text(query)

        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
        )

        hits: List[Dict] = []
        docs = results.get("documents", [[]])[0]
        metas = results.get("metadatas", [[]])[0]
        dists = results.get("distances", [[]])[0]

        for doc, meta, dist in zip(docs, metas, dists):
            hits.append({
                "text": doc,
                "source": meta.get("source", "bilinmiyor"),
                "metadata": meta,
                "distance": dist,
            })
        return hits

    def count(self) -> int:
        return self.collection.count()

    def reset(self) -> None:
        self.client.delete_collection(self.collection_name)
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )
