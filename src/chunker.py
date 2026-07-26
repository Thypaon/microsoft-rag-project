"""
Uzun metinleri, embedding modeline ve LLM context penceresine uygun,
birbiriyle örtüşen (overlap) parçalara böler.

Neden overlap var? Bir cümle tam ortadan bölünürse anlam kaybolabilir;
overlap sayesinde bir chunk'ın sonundaki bağlam bir sonraki chunk'ın
başında da bulunur, böylece arama sırasında bağlam kopmaz.
"""
from __future__ import annotations

from typing import List, Dict


def split_text(text: str, chunk_size: int, chunk_overlap: int) -> List[str]:
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap, chunk_size'dan küçük olmalı")

    # Önce paragraf sınırlarından kabaca ayırıp, sonra karakter bazlı
    # pencereleme uygulayarak cümlelerin ortasından bölünme ihtimalini azaltıyoruz.
    text = text.strip()
    if len(text) <= chunk_size:
        return [text] if text else []

    chunks = []
    start = 0
    text_len = len(text)

    while start < text_len:
        end = min(start + chunk_size, text_len)

        # Kelimenin ortasından kesmemek için en yakın boşluğa geri git
        if end < text_len:
            last_space = text.rfind(" ", start, end)
            if last_space > start:
                end = last_space

        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)

        if end >= text_len:
            break

        start = end - chunk_overlap
        if start < 0:
            start = 0

    return chunks


def chunk_documents(documents: List[Dict], chunk_size: int, chunk_overlap: int) -> List[Dict]:
    """
    document_loader'dan gelen {"text", "source", "metadata"} listesini
    alır, her birini parçalar ve her parça için kaynak bilgisini korur.
    """
    chunked: List[Dict] = []
    for doc in documents:
        pieces = split_text(doc["text"], chunk_size, chunk_overlap)
        for idx, piece in enumerate(pieces):
            chunked.append({
                "text": piece,
                "source": doc["source"],
                "metadata": {**doc.get("metadata", {}), "chunk_index": idx},
            })
    return chunked
