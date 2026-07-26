# Local RAG Projesi (Ollama + ChromaDB)

Tamamen ücretsiz ve local çalışan bir Retrieval-Augmented Generation (RAG)
sistemi. Hiçbir API key gerektirmez; LLM ve embedding modelleri kendi
bilgisayarında **Ollama** üzerinden çalışır, vektörler **ChromaDB** ile
diskte saklanır.

## Nasıl Çalışır? (Mimari)

```
Döküman(lar)  ──►  Yükleme (PDF/DOCX/TXT/MD/URL)
                        │
                        ▼
                  Chunking (parçalama, overlap'li)
                        │
                        ▼
              Ollama Embedding Modeli (nomic-embed-text)
                        │
                        ▼
                 ChromaDB (vector store, diskte kalıcı)

Soru sorulunca:
Soru ──► embed et ──► ChromaDB'de benzer chunk'ları bul (top-k)
      ──► bulunan chunk'ları context olarak LLM'e ver
      ──► Ollama LLM (llama3.1) bağlama dayalı cevap üretir
```

Bu yapı, "önce ara, sonra bulduğunu context olarak modele ver" mantığına
dayanır. Böylece model, kendi eğitim verisinde olmayan/güncel/özel
dökümanlar hakkında da doğru cevap verebilir ve halüsinasyon riski azalır.

## Klasör Yapısı

```
rag_project/
├── app.py                  # Streamlit web arayüzü
├── cli.py                  # Terminal (komut satırı) arayüzü
├── requirements.txt
├── .env.example             # Ayarları buradan kopyalayıp .env yap
├── data/
│   ├── documents/            # Ingest edilecek örnek dökümanlar
│   └── vector_db/             # ChromaDB'nin diske yazdığı yer (otomatik oluşur)
└── src/
    ├── config.py             # Ayarlar (.env okuma)
    ├── document_loader.py    # PDF/DOCX/TXT/MD/URL okuma
    ├── chunker.py             # Metni parçalara bölme
    ├── embeddings.py          # Ollama embedding API istemcisi
    ├── llm.py                  # Ollama chat API istemcisi + prompt
    ├── vector_store.py        # ChromaDB wrapper (ekleme/arama)
    └── rag_pipeline.py        # Her şeyi birleştiren ana pipeline
```

## Kurulum

### 1) Ollama'yı kur ve modelleri indir

Ollama'yı https://ollama.com adresinden indir, kur ve çalıştır (`ollama serve`
genelde otomatik başlar). Sonra terminalden:

```bash
ollama pull llama3.1          # cevap üreten LLM (~4.7 GB)
ollama pull nomic-embed-text  # embedding modeli (~270 MB)
```

Daha küçük/hafif bir makine kullanıyorsan `llama3.1` yerine `llama3.2` veya
`phi3` gibi daha küçük modeller de kullanılabilir; `.env` dosyasından
model adını değiştirmen yeterli.

### 2) Python ortamını hazırla

```bash
cd rag_project
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env
```

### 3) Dökümanlarını ekle (ingest)

`data/documents/` klasörüne kendi PDF/DOCX/TXT/MD dosyalarını koy, sonra:

```bash
python cli.py ingest data/documents
```

Tek dosya veya URL de verebilirsin:

```bash
python cli.py ingest rapor.pdf
python cli.py ingest https://ornek-site.com/makale
```

### 4) Soru sor

Tek seferlik:
```bash
python cli.py ask "İzin politikası nedir?"
```

Etkileşimli sohbet modu:
```bash
python cli.py chat
```

Web arayüzü (dosya sürükle-bırak destekli):
```bash
streamlit run app.py
```

## Kod İçinde Nasıl Kullanılır?

```python
from src.rag_pipeline import RAGPipeline

rag = RAGPipeline()
rag.ingest(["data/documents"])

answer, sources = rag.ask("Bu dökümanların ana konusu nedir?")
print(answer)
for s in sources:
    print(s["source"], s["distance"])
```

## Tasarım Kararları ve Neden Böyle Yapıldı?

- **Framework yok (langchain vb. kullanılmadı):** Bilerek. Amaç, stajda
  "RAG aslında ne yapıyor?" sorusuna kod okuyarak cevap verebilmen.
  `embeddings.py` ve `llm.py` dosyaları Ollama'ya düz HTTP isteği atıyor,
  hiçbir şey gizli kalmıyor.
- **ChromaDB:** Ekstra sunucu kurmadan, tek satır kodla diske kalıcı
  vector store sağlıyor. Küçük/orta ölçekli projeler için ideal.
- **Chunking overlap'li:** Cümlelerin ortadan bölünüp anlam kaybetmesini
  azaltmak için parçalar arasında örtüşme (varsayılan 120 karakter) var.
- **Deterministik chunk ID'leri:** Aynı dökümanı tekrar ingest edersen
  chroma `upsert` ile üzerine yazar, duplicate kayıt oluşmaz.
- **Sistem prompt'unda "bağlamda yoksa uydurma" kuralı var:** Halüsinasyonu
  azaltmak için LLM'e açıkça, sadece verilen context'e dayanması ve
  bilmediğini söylemesi talimatı veriliyor.

## Sunum/Rapor İçin Geliştirme Fikirleri

Eğer stajda "sağlamlaştır" denirse, eklenebilecek başlıklar:
- **Değerlendirme (evaluation):** Örnek soru-cevap seti ile retrieval
  doğruluğunu (precision@k) ölçme.
- **Hybrid search:** ChromaDB'deki anlamsal aramayı, anahtar kelime
  (BM25) aramasıyla birleştirme.
- **Re-ranking:** İlk bulunan top-k sonucu küçük bir cross-encoder ile
  yeniden sıralama.
- **Metadata filtreleme:** Belirli bir kaynağa/tarihe göre arama kısıtlama.
- **Docker:** `docker-compose.yml` ile Ollama + uygulamayı tek komutla
  ayağa kaldırma.
- **Kaynak gösterme (citation):** Cevapta hangi chunk'ın hangi
  sayfadan/satırdan geldiğini kullanıcıya gösterme (`vector_store.py`
  içindeki `metadata["page"]` zaten bunun altyapısını hazırlıyor).

## Sorun Giderme

- `ConnectionError` alıyorsan: Ollama'nın çalıştığından emin ol
  (`ollama serve` veya uygulamanın açık olması).
- Embedding/LLM modeli bulunamadı hatası: `ollama pull <model_adı>`
  komutunu çalıştırmayı unutma.
- PDF'den metin çıkmıyor (boş chunk): Taranmış (scanned/image) PDF'ler
  için önce OCR gerekir; bu proje düz metin içeren PDF'leri hedefler.
