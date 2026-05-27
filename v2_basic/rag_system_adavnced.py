"""
v1: Basic RAG system
Stack: LangChain + ChromaDB + HuggingFace embeddings + Groq LLM

Limitations (intentional — v2 fixes these):
  - In-memory vector store (re-indexes every run)
  - No metadata filtering
  - No caching
  - No evaluation framework
"""

import os
from dotenv import load_dotenv
from groq import Groq
import shutil

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

load_dotenv()

def build_or_load_vectorstore(file_path = "knowledge.txt", persist_directory = "./chroma_db" ,force_rebuild =False):
    #persitent directory
    if force_rebuild and os.path.exists(persist_directory):
        # check if there is existing folder we should delete
        shutil.rmtree(persist_directory)
        
    if os.path.exists(persist_directory):
        print("Loading existing folder")
        # Embed locally (free, no API cost)
        embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        vectorstore = Chroma(
            persist_directory=persist_directory,
            embedding_function= embeddings

        )
        return vectorstore
    else:
        # Load document
        loader = TextLoader(file_path)
        documents = loader.load()
        print(f"✓ Loaded {len(documents)} document(s)")
        
        # Split into chunks
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=50
        )
        chunks = splitter.split_documents(documents)
        print(f"✓ Split into {len(chunks)} chunks")
        
        # Embed locally (free, no API cost)
        embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        
        # Store in Chroma (in-memory)
        vectorstore = Chroma.from_documents(
            documents= chunks,
            embedding=embeddings,
            persist_directory= persist_directory
        )
        print("✓ Vector store ready\n")
        return vectorstore    

def ask(question: str, vectorstore, groq_client, verbose: bool = True):
    """Answer a question using RAG."""
    
    # Retrieve relevant chunks
    relevant_chunks = vectorstore.similarity_search(question, k=3)
    context = "\n".join([chunk.page_content for chunk in relevant_chunks])
    
    # Generate answer
    response = groq_client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        temperature=0.0,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a helpful assistant. Answer ONLY using the context below. "
                    "If the answer is not in the context, say "
                    "'I don't have this information.'\n\nContext:\n" + context
                )
            },
            {"role": "user", "content": question}
        ]
    )
    
    answer = response.choices[0].message.content
    
    if verbose:
        print(f"Q: {question}")
        print(f"A: {answer}\n")
    
    return answer


if __name__ == "__main__":
    # Setup
    vectorstore = build_or_load_vectorstore(force_rebuild=True)
    groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))
    
    # Test queries
    test_questions = [
        "How do I reset my password?",
        "What is the refund policy?",
        "Who is the CEO?",
        "What is the price of FlowAPI?",
        "What is the capital of India?",   # not in doc — should refuse
    ]
    
    for q in test_questions:
        ask(q, vectorstore, groq_client)