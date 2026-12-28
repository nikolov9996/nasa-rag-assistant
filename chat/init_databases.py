import subprocess
import time

import httpx
import psycopg
from langchain_postgres import PostgresChatMessageHistory

import settings
from chat.database import get_connection

CHAT_HISTORY_TABLE = "chat_history"


def start_databases() -> None:
    subprocess.run(
        [
            "docker",
            "compose",
            "up",
            "-d",
            "--wait",
            "--wait-timeout",
            "60",
            "postgres",
            "qdrant",
        ],
        check=True,
    )


def wait_for_databases() -> None:
    max_attempts = 5

    for attempt in range(1, max_attempts + 1):
        try:
            # POSTGRES
            with get_connection() as conn:
                conn.execute("SELECT 1").fetchone()

            # QDRANT
            with httpx.Client(
                base_url=str(settings.QDRANT_ENDPOINT),
                headers={"api-key": str(settings.QDRANT_API_KEY)},
                timeout=2.0,
            ) as client:
                client.get("/readyz").raise_for_status()
                client.get("/collections").raise_for_status()
                return
        except (
            psycopg.OperationalError,
            httpx.NetworkError,
            httpx.TimeoutException,
            httpx.HTTPStatusError,
        ) as exc:
            if (
                isinstance(exc, httpx.HTTPStatusError)
                and exc.response.status_code != 503
            ):
                raise

            if attempt == max_attempts:
                raise

            time.sleep(1)


def initialize_postgres() -> None:
    with get_connection() as conn:
        PostgresChatMessageHistory.create_tables(conn, CHAT_HISTORY_TABLE)

    print(f"PostgreSQL table '{CHAT_HISTORY_TABLE}' is ready.")


def main() -> None:
    start_databases()
    wait_for_databases()

    initialize_postgres()
