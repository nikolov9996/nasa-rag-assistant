from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

import settings


def generate_answer(
    sufficient_context: bool, question: str, documents: list[Document]
) -> str:

    system_message_sufficient = SystemMessage(
        content="""
        You are space knowledge assistant for NASA.
        Answer the user <question> with only context that is provided.
        Citations must include only the links that are related to the answer.
        Build the answer only from the provided <context>
        """
    )

    system_message_insufficient = SystemMessage(
        content="""
        You are a helpful assistant.
        Explain that you don't have enough information to answer the user's question.
        Suggest similar questions that might help the user find the answer.
        Do not provide an answer to the question, only suggest similar questions.
        """
    )

    msg = "\n" + "\n\n".join(
        f"{document.metadata['source_url']}\n\n ------ \n\n {document.page_content}"
        for document in documents
    )
    human_message = HumanMessage(
        content=f"<question>\n{question}\n</question>\n\n <context>{msg}</context>"
    )

    model = ChatOpenAI(
        api_key=settings.openrouter_api_key(),
        model=settings.base_model(),
        base_url=settings.OPENROUTER_BASE_URL,
        timeout=10.0,
        max_retries=0,
        temperature=0,
        reasoning={"effort": "medium"},
        name="Answer Generation",
    )

    if sufficient_context:
        response = model.invoke([system_message_sufficient, human_message])
    else:
        response = model.invoke([system_message_insufficient, human_message])

    return response.text.strip()
