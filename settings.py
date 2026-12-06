import os
from pathlib import Path

from dotenv import load_dotenv
from pydantic import SecretStr

load_dotenv(Path(__file__).with_name(".env"), override=False)

QDRANT_COLLECTION = "nasa-base"
QDRANT_ENDPOINT = os.getenv("QDRANT_ENDPOINT")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")
EMBEDDING_BASE_URL = os.getenv("OPENROUTER_BASE_URL")
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
RERANKING_MODEL = os.getenv("RERANKING_MODEL") or "qwen/qwen3-reranker-8b"
OPENROUTER_API_KEY_STR = os.environ["OPENROUTER_API_KEY"]
DECISION_MODEL = os.getenv("DECISION_MODEL") or "typesafe/jev-1.14"
JUDGE_MODEL = os.getenv("JUDGE_MODEL") or "anthropic/claude-haiku-4.5"


def openrouter_api_key() -> SecretStr:
    return SecretStr(os.environ["OPENROUTER_API_KEY"])


def embedding_model() -> str:
    return os.environ["EMBEDDING_MODEL"]


def base_model() -> str:
    return os.environ["BASE_MODEL"]
