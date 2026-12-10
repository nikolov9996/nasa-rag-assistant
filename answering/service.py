from dataclasses import dataclass

from langchain_core.documents import Document

from answering.generate_answer import generate_answer
from answering.retrieve_context import retrieve_context


@dataclass
class AnswerRun:
    answer: str
    abstained: bool
    reranked_documents: list[Document]
    generation_documents: list[Document]


def run_answer(question: str) -> AnswerRun:
    context = retrieve_context(question=question)

    generation_documents = context.documents

    answer_text = generate_answer(
        sufficient_context=context.sufficient,
        question=question,
        documents=generation_documents,
    )

    return AnswerRun(
        answer=answer_text,
        abstained=False,
        reranked_documents=context.reranked_documents,
        generation_documents=generation_documents,
    )


def answer(question: str) -> str:
    return run_answer(question).answer
