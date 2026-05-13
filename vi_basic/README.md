# v1 — Basic RAG Prototype

First working version of the RAG system. Built to learn the core pipeline.

## What It Does
Loads a text knowledge base, chunks it, embeds it locally with 
sentence-transformers, stores in ChromaDB, and answers questions 
using Groq's Llama 3.3 70B.

## Stack
- LangChain 0.3 — orchestration
- ChromaDB — in-memory vector store
- HuggingFace `all-MiniLM-L6-v2` — local embeddings (free)
- Groq — LLM inference (free tier)

## Run
```bash
pip install -r requirements.txt
cp .env.example .env       # add your GROQ_API_KEY
python rag_system.py
```

## Known Limitations (Fixed in v2)
- Vector store is in-memory — re-indexes on every run
- No metadata filtering — can't scope search by section
- No caching — same question costs an API call every time
- No evaluation — no way to measure if retrieval is actually good