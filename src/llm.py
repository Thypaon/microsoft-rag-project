"""
Ollama'nın /api/chat uç noktasını kullanarak, verilen bağlama (context)
dayalı cevap üretir. Stream desteği de vardır (CLI'da canlı yazım için).
"""
from __future__ import annotations

import json
from typing import Iterator, List, Dict

import requests

from .config import settings

SYSTEM_PROMPT = (
    "Sen, sana verilen BAĞLAM (context) içindeki bilgilere dayanarak "
    "soruları yanıtlayan bir asistansın. Kurallar:\n"
    "1) Sadece bağlamda geçen bilgilere dayan; bağlamda olmayan bir şeyi "
    "uydurma (halüsinasyon yapma).\n"
    "2) Eğer cevap bağlamda yoksa, açıkça 'Verilen dökümanlarda bu bilgiye "
    "rastlamadım' de.\n"
    "3) Mümkün olduğunca hangi kaynaktan (dosya adı/URL) yararlandığını belirt.\n"
    "4) Kısa, net ve düzenli (gerekirse maddeler halinde) cevap ver."
)


def build_user_prompt(question: str, context_chunks: List[Dict]) -> str:
    context_text = "\n\n".join(
        f"[Kaynak: {c['source']}]\n{c['text']}" for c in context_chunks
    )
    return (
        f"BAĞLAM:\n{context_text}\n\n"
        f"SORU: {question}\n\n"
        "Yukarıdaki bağlamı kullanarak soruyu yanıtla."
    )


class OllamaChat:
    def __init__(self, base_url: str | None = None, model: str | None = None):
        self.base_url = (base_url or settings.ollama_base_url).rstrip("/")
        self.model = model or settings.llm_model

    def generate(self, question: str, context_chunks: List[Dict]) -> str:
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": build_user_prompt(question, context_chunks)},
            ],
            "stream": False,
        }
        resp = requests.post(f"{self.base_url}/api/chat", json=payload, timeout=120)
        resp.raise_for_status()
        data = resp.json()
        return data.get("message", {}).get("content", "").strip()

    def generate_stream(self, question: str, context_chunks: List[Dict]) -> Iterator[str]:
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": build_user_prompt(question, context_chunks)},
            ],
            "stream": True,
        }
        with requests.post(f"{self.base_url}/api/chat", json=payload, stream=True, timeout=120) as resp:
            resp.raise_for_status()
            for line in resp.iter_lines():
                if not line:
                    continue
                chunk = json.loads(line)
                content = chunk.get("message", {}).get("content", "")
                if content:
                    yield content
                if chunk.get("done"):
                    break
