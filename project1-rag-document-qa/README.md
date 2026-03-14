# Project 1 — RAG Document Q&A

![Python](https://img.shields.io/badge/Python-3.11-blue) ![LangChain](https://img.shields.io/badge/LangChain-0.2-green) ![OpenAI](https://img.shields.io/badge/OpenAI-GPT--4-412991) ![ChromaDB](https://img.shields.io/badge/ChromaDB-0.5-orange) ![Streamlit](https://img.shields.io/badge/Streamlit-1.37-FF4B4B)

Ask natural-language questions against any PDF using Retrieval-Augmented Generation (RAG).

## Architecture

```
PDF Upload
    │
    ▼
PyPDFLoader ──► RecursiveCharacterTextSplitter (chunk=1000, overlap=200)
                        │
                        ▼
              OpenAI text-embedding-ada-002
                        │
                        ▼
                   ChromaDB (local vector store)
                        │
          User Question ──► Similarity Search (top-4 chunks)
                                    │
                                    ▼
                          GPT-4o-mini + Custom Prompt
                                    │
                                    ▼
                               Answer + Sources
```

## Features

- Upload any PDF (research papers, contracts, manuals)
- Automatic chunking with overlap to preserve context
- Persistent ChromaDB — no re-embedding on page refresh
- Source attribution for every answer
- Custom prompt that refuses to hallucinate outside the document
- Chat history with expandable source citations

## Quick Start

```bash
cd project1-rag-document-qa
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt

# Add your OpenAI key
cp .env.example .env
# Edit .env and set OPENAI_API_KEY

streamlit run app.py
```

## Performance

| Metric | Value |
|--------|-------|
| Avg response time | ~2.1s |
| Chunk size | 1,000 tokens |
| Chunk overlap | 200 tokens |
| Retrieved chunks | Top 4 |
| Embedding model | text-embedding-ada-002 |
| LLM | GPT-4o-mini |

## Future Improvements

- Multi-PDF support with per-document namespacing
- Streaming responses token by token
- Hybrid BM25 + semantic search
- Local LLM support via Ollama
