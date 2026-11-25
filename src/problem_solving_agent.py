from collections.abc import Callable
from typing import Any, TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from src.llm import get_llm


class ManufacturingState(TypedDict, total=False):
    query: str
    retrieval_query: str
    problem_understanding: str
    rag_result: dict[str, Any]
    final_response: str
    conversation_history: list[dict[str, str]]


def build_problem_solving_agent(
    answer: Callable[..., dict[str, Any]],
    llm_factory: Callable = get_llm,
):
    def problem_understanding_node(state: ManufacturingState):
        query = state["query"].strip()
        return {
            "problem_understanding": f"""
PROBLEM UNDERSTANDING

Reported problem:
{query}

Symptoms:
Not separately specified by the user.

Manufacturing process:
Use only the process explicitly mentioned in the query.
Do not assume additional process details.

Information available:
The original user query.

Information still required:
- Material or polymer grade
- Machine specifications
- Mould design and geometry
- Actual process parameters
- When and where the defect occurs
- Any recent process or tooling changes

Note:
No root cause has been established.
"""
        }

    def query_rewriting_node(state: ManufacturingState):
        current_query = state["query"].strip()
        conversation_history = state.get("conversation_history", [])
        if not conversation_history:
            return {"retrieval_query": current_query}

        history_text = "".join(
            f"{message['role'].upper()}: {message['content']}\n\n"
            for message in conversation_history[-6:]
        )
        prompt = f"""
You are a query rewriting assistant for ManufacturingIQ.
Rewrite the latest question as a clear, standalone question for a
manufacturing PDF retrieval system, using the previous conversation only
to resolve references. Preserve the user's meaning, do not add details,
and do not answer. Return only the rewritten question.

PREVIOUS CONVERSATION:
{history_text}

LATEST USER QUESTION:
{current_query}
"""
        response = llm_factory().invoke(prompt)
        rewritten_query = str(response.content).strip().strip('"').strip("'")
        return {"retrieval_query": rewritten_query or current_query}

    def rag_assistant_node(state: ManufacturingState):
        retrieval_query = state.get("retrieval_query", state["query"])
        rag_result = answer(retrieval_query, k=5)
        final_response = rag_result["answer"]
        history = state.get("conversation_history", [])
        updated_history = history + [
            {"role": "user", "content": state["query"]},
            {"role": "assistant", "content": final_response},
        ]
        return {
            "rag_result": rag_result,
            "final_response": final_response,
            "conversation_history": updated_history,
            "retrieval_query": retrieval_query,
        }

    workflow = StateGraph(ManufacturingState)
    workflow.add_node("problem_understanding", problem_understanding_node)
    workflow.add_node("query_rewriting", query_rewriting_node)
    workflow.add_node("rag_assistant", rag_assistant_node)
    workflow.add_edge(START, "problem_understanding")
    workflow.add_edge("problem_understanding", "query_rewriting")
    workflow.add_edge("query_rewriting", "rag_assistant")
    workflow.add_edge("rag_assistant", END)
    return workflow.compile(checkpointer=InMemorySaver())
