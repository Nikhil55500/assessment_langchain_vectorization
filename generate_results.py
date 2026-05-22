"""
Generate results.json by running three sample queries against the vector store.
Run this AFTER ingest.py has been executed.

Usage:
    python generate_results.py
"""

import json
import sys

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

CHROMA_PERSIST_DIR = "./chroma_db"
COLLECTION_NAME    = "pdf_chunks"
EMBED_MODEL        = "sentence-transformers/all-MiniLM-L6-v2"

QUERIES = [
    "What is the purpose of the PDF vectorisation pipeline?",
    "How should the ingestion script split documents and what chunk size is recommended?",
    "What are the evaluation criteria and their weights for this assessment?",
]

def run_queries():
    print("Loading embeddings model …")
    embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL)
    vectorstore = Chroma(
        persist_directory=CHROMA_PERSIST_DIR,
        embedding_function=embeddings,
        collection_name=COLLECTION_NAME,
    )

    all_results = []

    for query in QUERIES:
        print(f"\nQuery: {query!r}")
        raw = vectorstore.similarity_search_with_score(query, k=3)
        results = []
        for doc, score in raw:
            page_num = doc.metadata.get("page")
            similarity = round(float(1 / (1 + score)), 4)
            results.append({
                "chunk_text":  doc.page_content,
                "page_number": int(page_num) + 1 if page_num is not None else None,
                "score":       similarity,
            })
            print(f"  → page {page_num}, score={similarity:.4f}")

        all_results.append({
            "query":   query,
            "top_k":   3,
            "results": results,
        })

    with open("results.json", "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)

    print("\n✅  results.json written successfully.")


if __name__ == "__main__":
    run_queries()
