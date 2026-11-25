from collections import defaultdict

from langchain_chroma import Chroma
from langchain_core.documents import Document
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder

from src.bm25_index import tokenize
from src.config import DEVICE


def load_reranker(device: str = DEVICE) -> CrossEncoder:
    return CrossEncoder("BAAI/bge-reranker-base", device=device)


def retrieve_bm25(
    query: str,
    bm25_index: BM25Okapi,
    chunks: list[Document],
    k: int = 20,
) -> list[tuple[Document, float]]:
    scores = bm25_index.get_scores(tokenize(query))
    ranked_indices = sorted(
        range(len(scores)),
        key=lambda index: scores[index],
        reverse=True,
    )
    return [
        (chunks[index], float(scores[index]))
        for index in ranked_indices[:k]
        if scores[index] > 0
    ]


def retrieve_vector(
    query: str,
    vector_store: Chroma,
    k: int = 20,
) -> list[tuple[Document, float]]:
    return vector_store.similarity_search_with_score(query, k=k)


def reciprocal_rank_fusion(
    bm25_results: list[tuple[Document, float]],
    vector_results: list[tuple[Document, float]],
    top_k: int = 30,
) -> list[tuple[Document, float]]:
    fused_scores = defaultdict(float)
    documents_by_key = {}

    for result_list in (bm25_results, vector_results):
        for rank, (document, _) in enumerate(result_list, start=1):
            key = (
                document.metadata.get("source_name", ""),
                document.metadata.get("page"),
                document.metadata.get("content_type", ""),
                document.page_content,
            )
            fused_scores[key] += 1 / (60 + rank)
            documents_by_key[key] = document

    ranked_keys = sorted(
        fused_scores,
        key=fused_scores.get,
        reverse=True,
    )
    return [
        (documents_by_key[key], fused_scores[key])
        for key in ranked_keys[:top_k]
    ]


def retrieve_documents(
    query: str,
    bm25_index: BM25Okapi,
    chunks: list[Document],
    vector_store: Chroma,
    reranker: CrossEncoder,
    k: int = 5,
) -> list[tuple[Document, float]]:
    keyword_results = retrieve_bm25(query, bm25_index, chunks, k=20)
    semantic_results = retrieve_vector(query, vector_store, k=20)
    combined_results = reciprocal_rank_fusion(
        keyword_results,
        semantic_results,
        top_k=30,
    )
    if not combined_results:
        return []

    pairs = [
        [query, document.page_content]
        for document, _ in combined_results
    ]
    scores = reranker.predict(pairs)
    ranked = sorted(
        zip(combined_results, scores),
        key=lambda item: float(item[1]),
        reverse=True,
    )

    unique_results = []
    seen_pages = set()
    for (document, _), score in ranked:
        page_key = (
            document.metadata.get("source_name", ""),
            document.metadata.get("page"),
        )
        if page_key in seen_pages:
            continue
        seen_pages.add(page_key)
        unique_results.append((document, float(score)))
        if len(unique_results) == k:
            break

    return unique_results
