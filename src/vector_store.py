import time
from pathlib import Path

import chromadb
from langchain_chroma import Chroma
from langchain_core.documents import Document
from tqdm.auto import tqdm

from src.config import COLLECTION_NAME, VECTOR_DB_DIR


def create_vector_store(
    chunks: list[Document],
    embedding_model,
    persist_directory: str | Path = VECTOR_DB_DIR,
    collection_name: str = COLLECTION_NAME,
    rebuild: bool = False,
) -> Chroma:
    if not chunks:
        raise ValueError("No chunks provided.")

    persist_directory = Path(persist_directory)
    persist_directory.mkdir(parents=True, exist_ok=True)

    client = chromadb.PersistentClient(path=str(persist_directory))
    if rebuild:
        collection_names = {item.name for item in client.list_collections()}
        if collection_name in collection_names:
            client.delete_collection(collection_name)

    vector_store = Chroma(
        client=client,
        collection_name=collection_name,
        embedding_function=embedding_model,
    )
    existing_count = vector_store._collection.count()
    if existing_count:
        if existing_count != len(chunks):
            raise RuntimeError(
                f"Stored collection has {existing_count} records but the current "
                f"corpus has {len(chunks)} chunks. Set "
                "MANUFACTURINGIQ_REBUILD_VECTOR_STORE=1 to rebuild it."
            )
        print(f"Reusing Chroma collection with {existing_count} records.")
        return vector_store

    batch_size = 50
    started_at = time.time()
    progress = tqdm(
        range(0, len(chunks), batch_size),
        desc="Generating embeddings and storing in Chroma",
    )
    for start in progress:
        batch = chunks[start : start + batch_size]
        vector_store.add_documents(batch)
        progress.set_postfix(
            processed=f"{min(start + len(batch), len(chunks))}/{len(chunks)}",
            elapsed=f"{time.time() - started_at:.1f}s",
        )

    print(f"Vector store updated in {time.time() - started_at:.2f} seconds.")
    return vector_store
