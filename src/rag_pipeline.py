"""
Tüm parçaları bir araya getiren üst seviye pipeline.

Kullanım:
    from src.rag_pipeline import RAGPipeline
    rag = RAGPipeline()
    rag.ingest(["data/documents"])                 # klasör, dosya veya URL listesi
    answer = rag.ask("Bu döküman ne anlatıyor?")
"""
from __future__ import annotations

import os
from typing import List, Dict

from .config import settings
from .document_loader import load_directory, load_source
from .chunker import chunk_documents
from .vector_store import VectorStore
from .llm import OllamaChat


class RAGPipeline:
    def __init__(self):
        self.vector_store = VectorStore()
        self.chat = OllamaChat()

    def ingest(self, sources: List[str]) -> int:
        """
        sources: klasör yolu, dosya yolu veya URL listesi olabilir.
        Örn: ["data/documents", "https://example.com/makale", "notlar.pdf"]
        Döner: eklenen chunk sayısı.
        """
        all_docs: List[Dict] = []
        for src in sources:
            if os.path.isdir(src):
                all_docs.extend(load_directory(src))
            else:
                all_docs.extend(load_source(src))

        if not all_docs:
            print("[UYARI] Hiçbir döküman yüklenemedi.")
            return 0

        chunks = chunk_documents(all_docs, settings.chunk_size, settings.chunk_overlap)
        added = self.vector_store.add_chunks(chunks)
        print(f"[BİLGİ] {len(all_docs)} döküman -> {added} chunk vector store'a eklendi.")
        return added

    def ask(self, question: str, top_k: int | None = None, return_sources: bool = True):
        hits = self.vector_store.search(question, top_k=top_k)

        if not hits:
            answer = "Vector store boş görünüyor. Önce `ingest` ile döküman ekleyin."
            return (answer, []) if return_sources else answer

        answer = self.chat.generate(question, hits)

        if return_sources:
            return answer, hits
        return answer

    def ask_stream(self, question: str, top_k: int | None = None):
        hits = self.vector_store.search(question, top_k=top_k)
        for token in self.chat.generate_stream(question, hits):
            yield token
