import os
from pathlib import Path

from dotenv import load_dotenv
from pydantic import SecretStr

load_dotenv(Path(__file__).with_name(".env"), override=False)

QDRANT_COLLECTION = "nasa-base"
QDRANT_ENDPOINT = os.getenv("QDRANT_ENDPOINT")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")
POSTGRES_DB = os.getenv("POSTGRES_DB")
POSTGRES_USER = os.getenv("POSTGRES_USER")
POSTGRES_HOST = os.getenv("POSTGRES_HOST")
POSTGRES_PORT = int(os.getenv("POSTGRES_PORT") or "5432")
POSTGRES_APP_USER = os.getenv("POSTGRES_APP_USER")


EMBEDDING_BASE_URL = os.getenv("OPENROUTER_BASE_URL")
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
RERANKING_MODEL = os.getenv("RERANKING_MODEL") or "mongodb/rerank-2.5"
OPENROUTER_API_KEY_STR = os.environ["OPENROUTER_API_KEY"]
DECISION_MODEL = os.getenv("DECISION_MODEL") or "typesafe/jev-1.14"
JUDGE_MODEL = os.getenv("JUDGE_MODEL") or "openai/gpt-5.6-terra"


def openrouter_api_key() -> SecretStr:
    return SecretStr(os.environ["OPENROUTER_API_KEY"])


def postgres_password() -> SecretStr:
    return SecretStr(os.environ["POSTGRES_PASSWORD"])


def postgres_app_password() -> SecretStr:
    return SecretStr(os.environ["POSTGRES_APP_PASSWORD"])


def embedding_model() -> str:
    return os.environ["EMBEDDING_MODEL"]


def base_model() -> str:
    return os.environ["BASE_MODEL"]
