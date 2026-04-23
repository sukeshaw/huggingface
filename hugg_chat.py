
"""
RAG Chat Application using Hugging Face Inference API and ChromaDB.

This script implements a Retrieval-Augmented Generation (RAG) system that:
1. Embeds user questions using a local Ollama embedding model
2. Retrieves relevant documents from a ChromaDB collection
3. Generates answers using the Hugging Face Inference API with Gemma model
4. Ensures answers are based only on the retrieved context

Requires:
- HF_TOKEN environment variable (loaded from .env file)
- Local Ollama server running with nomic-embed-text model
- ChromaDB collection named 'docs' in ./chroma_db
"""

import os
from dotenv import load_dotenv
load_dotenv()
from huggingface_hub import InferenceClient
import chromadb
import requests

def get_embedding(text):
    response = requests.post("http://localhost:11434/api/embeddings", json={"model": "nomic-embed-text", "prompt": text})
    response.raise_for_status()
    return response.json()["embedding"]

client = InferenceClient(api_key=os.environ["HF_TOKEN"])
db_client = chromadb.PersistentClient(path="./chroma_db")
collection = db_client.get_collection(name="docs")

def ask(question: str):
    # Embed question
    q_embedding = get_embedding(question)

    # Retrieve top docs
    results = collection.query(
        query_embeddings=[q_embedding],
        n_results=3
    )

    context = "\n".join(results["documents"][0])

    print("Context retrieved:")
    print(context)

    prompt = f"""
Use ONLY the following context to answer.
If the answer is not present, say "I don't know".

Context:
{context}

Question:
{question}
"""

    messages = [{"role": "user", "content": prompt}]
    completion = client.chat.completions.create(
        model="google/gemma-4-31B-it:novita",
        messages=messages
    )
    print("---------------------------")
    print("Answering question with RAG:")

    return completion.choices[0].message.content

# Example

print(ask("Summarise the retrieved context."))