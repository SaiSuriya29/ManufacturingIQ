from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel


class QuestionRequest(BaseModel):
    question: str
    thread_id: str


def create_app(agent: Any) -> FastAPI:
    app = FastAPI(
        title="ManufacturingIQ API",
        description="AI-powered manufacturing quality assistant",
        version="1.1.0",
    )

    @app.get("/")
    def home():
        return {"message": "Welcome to ManufacturingIQ API", "status": "running"}

    @app.post("/ask")
    def ask_question(request: QuestionRequest):
        question = request.question.strip()
        thread_id = request.thread_id.strip()
        if not question:
            raise HTTPException(status_code=422, detail="Question cannot be empty.")
        if not thread_id:
            raise HTTPException(status_code=422, detail="Conversation ID cannot be empty.")

        result = agent.invoke(
            {"query": question},
            config={"configurable": {"thread_id": thread_id}},
        )
        rag_result = result.get("rag_result", {})
        evidence = []
        evidence_summary = []

        for index, (document, score) in enumerate(rag_result.get("results", []), start=1):
            evidence_id = f"E{index}"
            source = str(
                document.metadata.get(
                    "source",
                    document.metadata.get("source_name", "Unknown"),
                )
            )
            page = document.metadata.get("page")
            retrieval_score = float(score)
            evidence.append(
                {
                    "evidence_id": evidence_id,
                    "source": source,
                    "page": page,
                    "content": document.page_content,
                    "retrieval_score": retrieval_score,
                }
            )
            evidence_summary.append(
                {
                    "evidence_id": evidence_id,
                    "document_name": Path(source).name,
                    "page": page,
                    "retrieval_score": retrieval_score,
                }
            )

        return {
            "status": "success",
            "thread_id": thread_id,
            "question": question,
            "retrieval_query": result.get("retrieval_query"),
            "problem_understanding": result.get("problem_understanding"),
            "answer": result.get("final_response"),
            "evidence_summary": evidence_summary,
            "retrieved_evidence": evidence,
        }

    return app
