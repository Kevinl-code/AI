import os
import requests
import chromadb
from dotenv import load_dotenv

load_dotenv()
API_KEY = os.getenv("GEMINI_API_KEY")
EMBED_URL = "https://generativelanguage.googleapis.com/v1beta/models/gemini-embedding-001:embedContent"

# --- 1. Text-a Chunks-a cut panra function ---
def chunk_text(text: str, chunk_size: int = 150) -> list[str]:
    """Periya text-a chinna chunks-a split pannum."""
    lines = [line.strip() for line in text.split("\n") if line.strip()]
    return lines  # Simple-a line by line chunk panrom

# --- 2. Gemini Embedding API call ---
def get_embedding(text: str) -> list[float]:
    """Text-a numbers list-a (vector) maathum."""
    headers = {"Content-Type": "application/json", "x-goog-api-key": API_KEY}
    payload = {
        "model": "models/gemini-embedding-001",
        "content": {"parts": [{"text": text}]}
    }
    res = requests.post(EMBED_URL, headers=headers, json=payload, timeout=15)
    res.raise_for_status()
    return res.json()["embedding"]["values"]

# --- 3. ChromaDB Setup ---
chroma_client = chromadb.PersistentClient(path="./chroma_data")
collection = chroma_client.get_or_create_collection(name="my_local_docs")

def ingest_document(file_path: str):
    """File read panni, embed panni, ChromaDB-la save pannum."""
    with open(file_path, "r", encoding="utf-8") as f:
        text = f.read()

    chunks = chunk_text(text)
    print(f"Total {len(chunks)} chunks found. Embeddings generate aagudhu...")

    for idx, chunk in enumerate(chunks):
        vector = get_embedding(chunk)
        collection.upsert(
            ids=[f"doc_{idx}"],
            embeddings=[vector],
            documents=[chunk]
        )
    print("Ella chunks-um ChromaDB-la save aayiduchu!\n")

def search_documents(query: str, top_k: int = 2):
    """User question-ku meaning match aagura top_k chunks-a thedi edukkum."""
    query_vector = get_embedding(query)
    results = collection.query(
        query_embeddings=[query_vector],
        n_results=top_k
    )
    return results["documents"][0]

# --- 4. Main CLI Loop ---
if __name__ == "__main__":
    # First time notes.txt-a database-la load panrom
    ingest_document("notes.txt")

    print("Semantic Search Ready! ('exit' type panna stop aagum)")
    while True:
        query = input("\nSearch query: ").strip()
        if query.lower() in ("exit", "quit"):
            break

        matches = search_documents(query, top_k=2)
        print("\n--- Top Matching Results ---")
        for i, doc in enumerate(matches, 1):
            print(f"{i}. {doc}")