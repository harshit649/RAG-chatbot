
import os
from dotenv import load_dotenv

from llama_index.core import Settings
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.groq import Groq
from llama_index.core import SimpleDirectoryReader
from llama_index.core import VectorStoreIndex

load_dotenv()
print(f"Key loaded: {os.getenv('GROQ_API_KEY')[:10]}..." 
      if os.getenv('GROQ_API_KEY') 
      else "GROQ_API_KEY is NONE")

Settings.embed_model = HuggingFaceEmbedding(model_name="all-MiniLM-L6-v2")
Settings.llm = Groq(model="llama-3.3-70b-versatile", api_key=os.getenv("GROQ_API_KEY"))

documents = SimpleDirectoryReader(input_files=["knowledge.txt"]).load_data()
index = VectorStoreIndex.from_documents(documents)
query_engine = index.as_query_engine(similarity_top_k=3)
query_list = [
    "What is the refund policy?",
    "How do I reset my password?",
    "Who is the CEO?",
    "What is the price of FlowAPI?",
    "What is the capital of India?",

]
for i in query_list:
    response = query_engine.query(i)
    print(response)