"""
Terminalden RAG projesini kullanmak için basit CLI.

Örnek kullanım:
    python cli.py ingest data/documents
    python cli.py ingest rapor.pdf https://example.com/makale
    python cli.py ask "Bu dökümanların ana konusu nedir?"
    python cli.py chat            # etkileşimli sohbet modu
    python cli.py reset           # vector store'u temizle
"""
import argparse
import sys

from src.rag_pipeline import RAGPipeline


def cmd_ingest(args):
    rag = RAGPipeline()
    rag.ingest(args.sources)


def cmd_ask(args):
    rag = RAGPipeline()
    answer, sources = rag.ask(args.question)
    print("\n=== CEVAP ===")
    print(answer)
    print("\n=== KULLANILAN KAYNAKLAR ===")
    for s in sources:
        print(f"- {s['source']} (benzerlik mesafesi: {s['distance']:.4f})")


def cmd_chat(_args):
    rag = RAGPipeline()
    print("Etkileşimli sohbet moduna hoş geldin. Çıkmak için 'q' yaz.\n")
    while True:
        question = input("Sen: ").strip()
        if question.lower() in ("q", "quit", "exit"):
            break
        if not question:
            continue
        print("Asistan: ", end="", flush=True)
        for token in rag.ask_stream(question):
            print(token, end="", flush=True)
        print("\n")


def cmd_reset(_args):
    rag = RAGPipeline()
    rag.vector_store.reset()
    print("Vector store temizlendi.")


def main():
    parser = argparse.ArgumentParser(description="Local RAG projesi CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_ingest = sub.add_parser("ingest", help="Döküman/klasör/URL ekle")
    p_ingest.add_argument("sources", nargs="+", help="Dosya yolu, klasör yolu veya URL")
    p_ingest.set_defaults(func=cmd_ingest)

    p_ask = sub.add_parser("ask", help="Tek seferlik soru sor")
    p_ask.add_argument("question", help="Sorulacak soru")
    p_ask.set_defaults(func=cmd_ask)

    p_chat = sub.add_parser("chat", help="Etkileşimli sohbet modu")
    p_chat.set_defaults(func=cmd_chat)

    p_reset = sub.add_parser("reset", help="Vector store'u sıfırla")
    p_reset.set_defaults(func=cmd_reset)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    sys.exit(main())
