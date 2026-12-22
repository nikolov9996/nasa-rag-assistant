import logging

from langchain_core.documents import Document
from langsmith import get_current_run_tree, traceable
from langsmith.schemas import ExtractedUsageMetadata
from openai import OpenAI, OpenAIError

import settings

logger = logging.getLogger(__name__)

RERANK_PROVIDER, RERANK_MODEL_NAME = settings.RERANKING_MODEL.split("/", 1)


@traceable(
    enabled=True,
    name="Rerank",
    run_type="llm",
    metadata={
        "ls_provider": RERANK_PROVIDER,
        "ls_model_name": RERANK_MODEL_NAME,
    },
)
def rerank(question: str, docs: list[tuple[Document, float]]) -> list[Document]:

    top_n = min(3, len(docs))
    fallback = [doc for doc, _ in docs[:top_n]]

    if len(docs) <= 2:
        return fallback

    def warn_and_fallback(reason: str) -> list[Document]:
        logger.warning(
            "Reranking with %s failed (%s). Using vector search ranking.",
            settings.RERANKING_MODEL,
            reason,
        )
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
            },
        )

        if not isinstance(data, dict):
            return warn_and_fallback("expected a response object")

        run = get_current_run_tree()
        usage = data.get("usage")

        if run is not None and isinstance(usage, dict):
            metadata: ExtractedUsageMetadata = {}

            if usage.get("total_tokens") is not None:
                metadata["total_tokens"] = usage["total_tokens"]

            if usage.get("cost") is not None:
                metadata["total_cost"] = usage["cost"]

            if metadata:
                run.set(usage_metadata=metadata)

    except OpenAIError as error:
        return warn_and_fallback(f"request raised {type(error).__name__}")

    results = data.get("results")

    if not isinstance(results, list):
        return warn_and_fallback("missing or invalid results list")

    if not 2 <= len(results) <= top_n:
        return warn_and_fallback(
            f"received {len(results)} results, expected 2 to {top_n}"
        )

    indices = []

    for item in results:
        index = item.get("index") if isinstance(item, dict) else None

        if type(index) is not int:
            return warn_and_fallback("missing or non-integer document index")

        if not 0 <= index < len(docs):
            return warn_and_fallback(
                f"document index {index} out of bounds for {len(docs)} documents"
            )

        if index in indices:
            return warn_and_fallback(f"duplicate document index {index}")

        indices.append(index)

    return [docs[index][0] for index in indices]
