"""
Ollama'nın /api/embeddings uç noktasını kullanarak metinleri vektöre çevirir.

Not: Bu dosya harici bir framework'e (langchain vb.) bağımlı değildir,
sadece `requests` ile Ollama'ya HTTP isteği atar. Bu, hem projeyi hafif
tutar hem de stajda "arka planda ne oluyor" sorusuna net bir cevap verir.
"""
from __future__ import annotations

from typing import List

import requests

from .config import settings


class OllamaEmbedder:
    def __init__(self, base_url: str | None = None, model: str | None = None):
        self.base_url = (base_url or settings.ollama_base_url).rstrip("/")
        self.model = model or settings.embed_model

    def embed_text(self, text: str) -> List[float]:
        resp = requests.post(
            f"{self.base_url}/api/embeddings",
            json={"model": self.model, "prompt": text},
            timeout=60,
        )
        resp.raise_for_status()
        data = resp.json()
        embedding = data.get("embedding")
        if not embedding:
            raise RuntimeError(f"Ollama embedding döndürmedi: {data}")
        return embedding

    def embed_batch(self, texts: List[str]) -> List[List[float]]:
        # Ollama'nın embeddings endpoint'i şu an tek seferde tek metin alıyor,
        # bu yüzden burada sırayla çağırıyoruz. İleride toplu (batch) API
        # gelirse sadece bu metodu değiştirmek yeterli olacak.
        return [self.embed_text(t) for t in texts]
