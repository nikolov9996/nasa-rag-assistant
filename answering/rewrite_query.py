from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

import settings


def rewrite_question(question: str) -> str:

    client_open_ai = ChatOpenAI(
        api_key=settings.openrouter_api_key(),
        base_url=settings.OPENROUTER_BASE_URL,
        timeout=15.0,
        max_retries=2,
        temperature=0.1,
        max_completion_tokens=120,
        model=settings.base_model(),
    )

    response = client_open_ai.invoke(
        [
            SystemMessage(
                content="""
                Rewrite the question as a concise NASA document search query. 
                Preserve its meaning and return only the search query.
                Formulate improved question.
                Fix typos if there are any.
                Do not include any additional text or explanation.
                Return only the rewritten question.
                """
            ),
            HumanMessage(content=question),
        ]
    )

    return response.text.strip()
