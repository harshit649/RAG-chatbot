# RAG Chatbot — Prototype to Production

A retrieval-augmented chatbot that evolved from a basic prototype 
to a production-ready system. This repo shows the engineering 
journey, not just the final code.

## Versions

### v1 — Basic Prototype ([v1_basic/](./v1_basic))
- LangChain + Chroma + Groq
- Simple similarity search, no filtering, no caching
- Goal: understand the core RAG loop

### v2 — Production Upgrade ([v2_production/](./v2_production)) *(in progress)*
- Persistent vector store
- Metadata filtering (section, doc_type)
- In-memory semantic caching
- RAGAS evaluation (faithfulness, context precision)
- Cost tracking per query

## Why This Repo Exists
Most tutorials show how to build basic RAG. This repo shows 
what changes between "it works on my laptop" and "it's ready for production."

## Tech Decisions
- **Why ChromaDB?** Free, embedded, ~50K docs is well within range. 
  Would migrate to Pinecone for >1M docs.
- **Why local embeddings?** Avoids per-query API cost. 
  `all-MiniLM-L6-v2` gives 384-dim vectors, good enough for English.
- **Why Groq?** Free tier, sub-second latency, hosts Llama 3.3 70B.