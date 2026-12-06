from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

import settings


def generate_answer(question: str, documents: list[Document]) -> str:

    system_message = SystemMessage(
        content="""
        You are space knowledge assistant for NASA.
        Answer the user <question> with only context that is provided.
        Citations must include only the links that are related to the answer.
        Build the answer only from the provided <context>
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

    response = model.invoke([system_message, human_message])

    return response.text.strip()
