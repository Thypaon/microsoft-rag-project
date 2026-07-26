"""
Genel amaçlı döküman yükleyici.

Desteklenen kaynaklar:
- .pdf   -> pypdf ile sayfa sayfa metin çıkarımı
- .docx  -> python-docx ile paragraf metinleri
- .txt / .md -> doğrudan okuma
- http(s):// ile başlayan linkler -> web sayfası indirip metne çevirme

Her yükleyici, geriye standart bir sözlük listesi döner:
    {"text": "...", "source": "dosya_adi_veya_url", "metadata": {...}}
Bu sayede pipeline'ın geri kalanı kaynağın türünü bilmek zorunda kalmaz.
"""
from __future__ import annotations

import os
from typing import List, Dict

import requests
from bs4 import BeautifulSoup
from pypdf import PdfReader
from docx import Document as DocxDocument


def load_pdf(path: str) -> List[Dict]:
    reader = PdfReader(path)
    docs = []
    for i, page in enumerate(reader.pages):
        text = (page.extract_text() or "").strip()
        if not text:
            continue
        docs.append({
            "text": text,
            "source": os.path.basename(path),
            "metadata": {"page": i + 1, "type": "pdf"},
        })
    return docs


def load_docx(path: str) -> List[Dict]:
    doc = DocxDocument(path)
    full_text = "\n".join(p.text for p in doc.paragraphs if p.text.strip())
    if not full_text.strip():
        return []
    return [{
        "text": full_text,
        "source": os.path.basename(path),
        "metadata": {"type": "docx"},
    }]


def load_text_file(path: str) -> List[Dict]:
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        text = f.read()
    if not text.strip():
        return []
    return [{
        "text": text,
        "source": os.path.basename(path),
        "metadata": {"type": "text"},
    }]


def load_url(url: str, timeout: int = 15) -> List[Dict]:
    resp = requests.get(url, timeout=timeout, headers={"User-Agent": "rag-bot/1.0"})
    resp.raise_for_status()
    soup = BeautifulSoup(resp.text, "html.parser")

    for tag in soup(["script", "style", "nav", "footer", "header", "noscript"]):
        tag.decompose()

    text = soup.get_text(separator="\n")
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    cleaned = "\n".join(lines)

    if not cleaned.strip():
        return []
    return [{
        "text": cleaned,
        "source": url,
        "metadata": {"type": "web"},
    }]


def load_path(path: str) -> List[Dict]:
    """Tek bir dosya yolunu türüne göre uygun yükleyiciye yönlendirir."""
    ext = os.path.splitext(path)[1].lower()
    if ext == ".pdf":
        return load_pdf(path)
    if ext == ".docx":
        return load_docx(path)
    if ext in (".txt", ".md"):
        return load_text_file(path)
    raise ValueError(f"Desteklenmeyen dosya türü: {ext} ({path})")


def load_source(source: str) -> List[Dict]:
    """Dosya yolu ya da URL fark etmeksizin tek giriş noktası."""
    if source.startswith("http://") or source.startswith("https://"):
        return load_url(source)
    return load_path(source)


def load_directory(directory: str) -> List[Dict]:
    """Bir klasördeki tüm desteklenen dosyaları yükler."""
    supported_ext = {".pdf", ".docx", ".txt", ".md"}
    all_docs: List[Dict] = []
    for root, _, files in os.walk(directory):
        for fname in files:
            ext = os.path.splitext(fname)[1].lower()
            if ext in supported_ext:
                full_path = os.path.join(root, fname)
                try:
                    all_docs.extend(load_path(full_path))
                except Exception as e:
                    print(f"[UYARI] {full_path} okunamadı: {e}")
    return all_docs
