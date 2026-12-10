from typing import NotRequired, TypedDict

from langchain_core.documents import Document
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command
from langsmith import traceable

from answering.evaluate_context import ContextResult, evaluate_context
from answering.reranking import rerank
from answering.rewrite_query import rewrite_question
from answering.vector_search import vector_search


class RetrievalResult(ContextResult):
    reranked_documents: list[Document]


class RetrievalState(TypedDict):
    question: str
    has_retried: bool
    search_query: NotRequired[str]
    reranked_documents: NotRequired[list[Document]]
    documents: NotRequired[list[Document]]
    sufficient: NotRequired[bool]


@traceable(enabled=True, name="Retrieve Chunks", run_type="retriever")
def retrieve_and_rerank(state: RetrievalState):
    query = state.get("search_query", state["question"])
    candidates = vector_search(query)
    reranked_documents = rerank(query, candidates) if candidates else []
    return {"reranked_documents": reranked_documents}


@traceable(enabled=True, name="Query rewrite")
def rewrite_original_question(state: RetrievalState) -> Command[str]:
    question = state["question"]
    query = rewrite_question(question=question)

    if not query or query == question.strip():
        return Command(goto=END)

    return Command(
        update={"search_query": query, "has_retried": True},
        goto="retrieve_and_rerank",
    )


@traceable(enabled=True, name="Eval Chunks", run_type="tool")
def judge_context(state: RetrievalState) -> Command[str]:
    reranked_documents = state.get("reranked_documents", [])

    if reranked_documents:
        context = evaluate_context(
            question=state["question"], documents=reranked_documents
        )
    else:
        context = ContextResult(sufficient=False, documents=[])

    destination = (
        END
        if context.sufficient or state["has_retried"]
        else "rewrite_original_question"
    )
    return Command(
        update={
            "sufficient": context.sufficient,
            "documents": context.documents,
        },
        goto=destination,
    )


builder = StateGraph(RetrievalState)

builder.add_node("retrieve_and_rerank", retrieve_and_rerank)
builder.add_node(
    "judge_context",
    judge_context,
    destinations=("rewrite_original_question", END),
)
builder.add_node(
    "rewrite_original_question",
    rewrite_original_question,
    destinations=("retrieve_and_rerank", END),
)

builder.add_edge(START, "retrieve_and_rerank")
builder.add_edge("retrieve_and_rerank", "judge_context")

retrieval_graph = builder.compile()


def retrieve_context(question: str) -> RetrievalResult:
    initial_state: RetrievalState = {"question": question, "has_retried": False}
    result = retrieval_graph.invoke(initial_state)

    documents = result.get("documents", [])
    sufficient = result.get("sufficient", False)
    reranked_documents = result.get("reranked_documents", [])

    return RetrievalResult(
        sufficient=sufficient,
        documents=documents,
        reranked_documents=reranked_documents,
    )


# @dev Builds Graph Image
def draw_retrieval_graph() -> None:
    output_file = "retrieval-graph.png"
    retrieval_graph.get_graph().draw_mermaid_png(output_file_path=output_file)
    print(f"Saved {output_file}")


if __name__ == "__main__":
    draw_retrieval_graph()
