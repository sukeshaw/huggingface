import ollama
import chromadb
import requests

def get_embedding(text):
    response = requests.post("http://localhost:11434/api/embeddings", json={"model": "nomic-embed-text", "prompt": text})
    response.raise_for_status()
    return response.json()["embedding"]

client = chromadb.PersistentClient(path="./chroma_db")
collection = client.get_collection(name="docs")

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

    response = ollama.generate(
        model="Gemma4:E2B",
        prompt=prompt
    )

    print("Answering question with RAG:")

    return response["response"]

# Example

print(ask("Give summary of news as a list"))