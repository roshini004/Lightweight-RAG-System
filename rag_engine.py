
import requests
import numpy as np
from pathlib import Path

OLLAMA = "http://localhost:11434"
EMBED_MODEL = "nomic-embed-text"
CHAT_MODEL = "qwen3:4b-instruct"

def embed(texts):
    r = requests.post(
        f"{OLLAMA}/api/embed",
        json={
            "model": EMBED_MODEL,
            "input": texts
        },
        timeout=120
    )
    r.raise_for_status()
    return np.array(r.json()["embeddings"])

def ask_llm(prompt):
    r = requests.post(
        f"{OLLAMA}/api/chat",
        json={
            "model": CHAT_MODEL,
            "stream": False,
            "messages": [
                {"role": "user", "content": prompt}
            ]
        },
        timeout=180
    )
    r.raise_for_status()
    return r.json()["message"]["content"]

def load_documents():
    chunks = []

    for file in Path("docs").glob("*.md"):
        chunks += [
            p.strip()
            for p in file.read_text(encoding="utf-8").split("\n\n")
            if p.strip()
        ]

    if not chunks:
        raise ValueError("No Markdown documents found in docs folder.")

    chunk_vectors = embed(chunks)

    return chunks, chunk_vectors

def retrieve(question, chunks, chunk_vectors, k=3):
    q = embed([question])[0]

    scores = chunk_vectors @ q / (
        np.linalg.norm(chunk_vectors, axis=1)
        * np.linalg.norm(q)
    )

    top_indices = np.argsort(scores)[::-1][:k]

    return [chunks[i] for i in top_indices]

def generate_answer(question, chunks, chunk_vectors):

    relevant_chunks = retrieve(
        question,
        chunks,
        chunk_vectors
    )

    context = "\n\n".join(relevant_chunks)

    prompt = f"""Answer the question using ONLY the context below.
If the answer isn't in the context, say "I don't know".

Context:
{context}

Question: {question}"""

    return ask_llm(prompt)