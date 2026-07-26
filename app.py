"""
Basit Streamlit arayüzü.

Çalıştırma:
    streamlit run app.py
"""
import tempfile
import os

import streamlit as st

from src.rag_pipeline import RAGPipeline
from src.config import settings

st.set_page_config(page_title="Local RAG", page_icon="📚", layout="wide")


@st.cache_resource
def get_pipeline():
    return RAGPipeline()


rag = get_pipeline()

st.title("📚 Local RAG Asistanı")
st.caption(f"LLM: `{settings.llm_model}` | Embedding: `{settings.embed_model}` (Ollama üzerinden, tamamen local)")

with st.sidebar:
    st.header("📥 Döküman Ekle")

    uploaded_files = st.file_uploader(
        "PDF, DOCX, TXT veya MD dosyası yükle",
        type=["pdf", "docx", "txt", "md"],
        accept_multiple_files=True,
    )
    if uploaded_files and st.button("Yüklenenleri işle"):
        with st.spinner("Dökümanlar işleniyor..."):
            tmp_paths = []
            for uf in uploaded_files:
                suffix = os.path.splitext(uf.name)[1]
                with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                    tmp.write(uf.read())
                    tmp_paths.append(tmp.name)
            added = rag.ingest(tmp_paths)
        st.success(f"{added} parça (chunk) vector store'a eklendi.")

    url = st.text_input("veya bir web sayfası URL'si gir")
    if url and st.button("URL'yi işle"):
        with st.spinner("Sayfa işleniyor..."):
            added = rag.ingest([url])
        st.success(f"{added} parça (chunk) vector store'a eklendi.")

    st.divider()
    st.metric("Vector store'daki toplam chunk sayısı", rag.vector_store.count())
    if st.button("🗑️ Vector store'u temizle"):
        rag.vector_store.reset()
        st.rerun()

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

question = st.chat_input("Dökümanlarınla ilgili bir soru sor...")

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        placeholder = st.empty()
        full_answer = ""
        try:
            for token in rag.ask_stream(question):
                full_answer += token
                placeholder.markdown(full_answer + "▌")
            placeholder.markdown(full_answer)
        except Exception as e:
            full_answer = f"Bir hata oluştu: {e}\n\nOllama'nın çalıştığından emin ol (`ollama serve`)."
            placeholder.markdown(full_answer)

    st.session_state.messages.append({"role": "assistant", "content": full_answer})
