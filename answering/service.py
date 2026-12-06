from answering.generate_answer import generate_answer
from answering.retrieve_context import retrieve_context


def answer(question: str):
    context = retrieve_context(question=question)

    if context.sufficient is not True:
        return "Seems like I dont have answer for this."

    answer = generate_answer(question=question, documents=context.documents)

    return answer
