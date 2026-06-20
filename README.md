# ◈ Converge

> Bringing your ML questions and the latest research together.

Converge is a RAG-powered research assistant built over a weekend. You search arXiv for papers on a topic, index them locally, and then chat with them: asking questions and getting answers grounded in the actual text, with source excerpts you can inspect.

I built it to get hands-on experience with the parts of the LLM/GenAI stack I hadn't worked with directly: vector databases, retrieval pipelines, and LLM API integration. The backend was written from scratch; UI design was assisted by Claude.

---

## Stack

- **Anthropic API** (`claude-sonnet-4-6`): Q&A and paper summarization
- **LlamaIndex**: document chunking and vector store management
- **FAISS**: local vector similarity search
- **HuggingFace Embeddings** (`BAAI/bge-small-en-v1.5`): runs locally, no extra API key
- **PyMuPDF**: PDF text extraction
- **arXiv API**: paper search and download
- **Streamlit**: frontend and deployment

---

## Features

- Search arXiv by topic and download papers automatically
- Chunk, embed, and index papers into a local FAISS vector store
- Multi-turn chat grounded in retrieved passages
- Source excerpts dropdown on every answer: see exactly what Claude was working from
- Per-paper summarization from abstract
- Persistent index saved to disk across sessions

---

## Project structure

```
converge/
├── app.py                  # Streamlit frontend
├── src/
│   ├── arxiv_fetcher.py    # arXiv search + PDF download
│   ├── rag_pipeline.py     # PDF parsing, FAISS index build/load, chunk retrieval
│   └── chat.py             # Anthropic API chat + summarization
├── data/
│   ├── papers/             # Downloaded PDFs (git-ignored)
│   └── index/              # FAISS index files (git-ignored)
├── requirements.txt
└── .env.example
```

---

## Setup

```bash
git clone https://github.com/Nyabu3/converge
cd converge

python -m venv .venv
.venv\Scripts\activate      # Windows
source .venv/bin/activate   # macOS/Linux

pip install -r requirements.txt

cp .env.example .env
# paste your Anthropic API key from console.anthropic.com
```

## Run locally

```bash
python -m streamlit run app.py
```

---

## How it works

1. Enter a topic in the sidebar: Converge fetches matching papers from arXiv and downloads the PDFs
2. Click **Build Index** to parse, chunk, embed, and store them in FAISS (first run downloads the embedding model, ~90 MB)
3. Ask questions in the chat: the most relevant chunks are retrieved and passed to Claude as context
4. Expand *source excerpts* under any answer to see which passages were used

---


**Nyambura Njenga** · [github.com/Nyabu3](https://github.com/Nyabu3)

*Backend engineered by Nyambura Njenga · UI design assisted by Claude*