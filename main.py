import os

import uvicorn

from src.api import create_app
from src.bm25_index import create_bm25_index
from src.config import (
    API_HOST,
    API_PORT,
    DEVICE,
    PROJECT_DIR,
    RAW_DATA_DIR,
    VECTOR_DB_DIR,
)
from src.embeddings import EMBEDDING_MODEL, load_embeddings_model
from src.pdf_loader import load_documents
from src.problem_solving_agent import build_problem_solving_agent
from src.rag_pipeline import answer_question
from src.retriever import load_reranker, retrieve_documents
from src.text_splitter import split_documents
from src.vector_store import create_vector_store


def build_agent():
    print("Project folder:", PROJECT_DIR)
    print("PDF folder:", RAW_DATA_DIR)
    print("Compute device:", DEVICE)

    pdf_files, documents = load_documents(RAW_DATA_DIR)
    print(f"PDF files: {len(pdf_files)}")
    print(f"Extracted page/table records: {len(documents)}")

    chunks = split_documents(documents)
    print(f"Chunks created: {len(chunks)}")

    embeddings_model = load_embeddings_model()
    print("Embedding model loaded:", EMBEDDING_MODEL)

    rebuild = os.getenv("MANUFACTURINGIQ_REBUILD_VECTOR_STORE", "0").lower() in {
        "1",
        "true",
        "yes",
    }
    vector_store = create_vector_store(
        chunks,
        embeddings_model,
        persist_directory=VECTOR_DB_DIR,
        rebuild=rebuild,
    )
    print("Chroma records:", vector_store._collection.count())

    bm25_index = create_bm25_index(chunks)
    reranker = load_reranker()

    def retrieve(query: str, k: int = 5):
        return retrieve_documents(
            query,
            bm25_index,
            chunks,
            vector_store,
            reranker,
            k=k,
        )

    def answer(query: str, k: int = 5):
        return answer_question(query, retrieve, k=k)

    agent = build_problem_solving_agent(answer)
    print("ManufacturingIQ agent is ready.")
    return agent


def main():
    agent = build_agent()
    app = create_app(agent)
    uvicorn.run(app, host=API_HOST, port=API_PORT)


if __name__ == "__main__":
    main()
