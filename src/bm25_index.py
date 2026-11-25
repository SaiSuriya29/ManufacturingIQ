import re

from langchain_core.documents import Document
from rank_bm25 import BM25Okapi


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-zA-Z0-9]+", text.lower())


def create_bm25_index(chunks: list[Document]) -> BM25Okapi:
    if not chunks:
        raise ValueError("Cannot create a BM25 index without document chunks.")
    return BM25Okapi([tokenize(chunk.page_content) for chunk in chunks])
