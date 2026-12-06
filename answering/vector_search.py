from threading import Lock

from langchain_core.documents import Document
from langchain_openai.embeddings import OpenAIEmbeddings
from langchain_qdrant import QdrantVectorStore
from langsmith import traceable

import settings

_store: QdrantVectorStore | None = None
_store_lock = Lock()


def _embedding_usage(response):
    usage = getattr(response, "usage", None)
    if usage is None:
        return {}

    metrics = {
        "input_tokens": usage.prompt_tokens,
        "output_tokens": 0,
        "total_tokens": usage.total_tokens,
    }
    cost = (usage.model_extra or {}).get("cost")
    if cost is not None:
        metrics["total_cost"] = cost
    return {"usage_metadata": metrics}


@traceable(
    enabled=True,
    name="Vector Search",
    run_type="tool",
    metadata={"ls_provider": "openai", "ls_model_name": "text-embedding-3-small"},
)
def _get_store() -> QdrantVectorStore:
    global _store

    with _store_lock:
        if _store is None:
            embeddings = OpenAIEmbeddings(
                api_key=settings.openrouter_api_key(),
                base_url=settings.OPENROUTER_BASE_URL,
                model=settings.embedding_model(),
                check_embedding_ctx_length=False,
            )

            embeddings.client.create = traceable(
                enabled=True,
                name="OpenRouter Embedding",
                run_type="embedding",
                process_outputs=_embedding_usage,
            )(embeddings.client.create)

            _store = QdrantVectorStore.from_existing_collection(
                embedding=embeddings,
                collection_name=settings.QDRANT_COLLECTION,
                url=settings.QDRANT_ENDPOINT,
                api_key=settings.QDRANT_API_KEY,
            )
        return _store


def vector_search(question: str, k: int = 12) -> list[tuple[Document, float]]:
    return _get_store().similarity_search_with_score(question, k=k)
