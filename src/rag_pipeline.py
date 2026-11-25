from collections.abc import Callable
from typing import Any

from src.llm import get_llm


def format_context(results: list[tuple[Any, float]]) -> str:
    context_parts = []
    for rank, (document, _) in enumerate(results, start=1):
        source = document.metadata.get("source_name", "Unknown PDF")
        page = document.metadata.get("page", "Unknown")
        context_parts.append(
            f"[E{rank}] PDF: {source} | Page: {page}\n{document.page_content}"
        )
    return "\n\n".join(context_parts)


def answer_question(
    query: str,
    retrieve: Callable[..., list[tuple[Any, float]]],
    k: int = 5,
) -> dict[str, Any]:
    results = retrieve(query, k=k)
    if not results:
        return {
            "question": query,
            "answer": "No relevant PDF passages were found.",
            "results": [],
        }

    context = format_context(results)
    prompt = f"""
You are ManufacturingIQ, an assistant for manufacturing
quality engineers.

USER QUESTION:
{query}

RETRIEVED PDF EVIDENCE:
{context}

STRICT RULES:

1. Use only the supplied PDF passages for technical findings.
2. Do not invent causes, corrective actions, process settings,
   measurements, or technical explanations.
3. Do not convert a possible cause into a confirmed root cause.
4. Clearly distinguish directly documented information,
   related information, and information not available in the PDFs.
5. Every technical finding must cite its evidence ID, PDF filename,
   and page number.
6. Do not invent quotations. Only quote text in the supplied passages.
7. Combine repeated information without presenting it as separate findings.
8. Do not create a cause/action relationship unless the documents support it.
9. Present documented corrective actions as recommendations to investigate,
   not instructions to immediately change production settings.
10. Never invent explanations for why a corrective action works.
11. Check production adjustments against material recommendations,
    machine specifications, mould design, and approved process limits.
12. State clearly when evidence is insufficient.

USE THESE HEADINGS:

1. Problem Understanding
2. Documented Findings
3. Supporting Evidence
4. Recommended Actions
5. Information Gaps

Keep the answer practical, clear, and evidence-based.
"""
    response = get_llm().invoke(prompt)
    return {
        "question": query,
        "answer": response.content,
        "results": results,
    }
