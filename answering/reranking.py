from langchain_core.documents import Document
from langsmith import get_current_run_tree, traceable
from openai import OpenAI, OpenAIError

import settings


@traceable(
    enabled=True,
    name="Rerank",
    run_type="llm",
    metadata={"ls_provider": "qwen", "ls_model_name": "qwen3-reranker-8b"},
)
def rerank(question: str, docs: list[tuple[Document, float]]) -> list[Document]:

    top_n = min(3, len(docs))
    fallback = [doc for doc, _ in docs[:top_n]]

    if len(docs) <= 2:
        return fallback

    docs_for_reranking = [doc[0].page_content for doc in docs]

    client_rerank = OpenAI(
        api_key=settings.OPENROUTER_API_KEY_STR,
        base_url=settings.OPENROUTER_BASE_URL,
        timeout=5.0,
        max_retries=0,
    )

    try:
        data = client_rerank.post(
            "/rerank",
            cast_to=dict,
            body={
                "model": settings.RERANKING_MODEL,
                "query": question,
                "documents": docs_for_reranking,
                "top_n": top_n,
                "temperature": 0,
            },
        )
        run = get_current_run_tree()
        if run is not None:
            run.set(
                usage_metadata={
                    "input_tokens": data["usage"]["total_tokens"],
                    "output_cost": data["usage"]["cost"],
                }
            )
    except OpenAIError:
        print("Reranking request failed")
        return fallback

    results = data.get("results")

    if not isinstance(results, list) or not 2 <= len(results) <= top_n:
        return fallback

    indices = []

    for item in results:
        index = item.get("index") if isinstance(item, dict) else None

        if type(index) is not int:
            return fallback

        if not 0 <= index < len(docs) or index in indices:
            return fallback

        indices.append(index)

    return [docs[index][0] for index in indices]
