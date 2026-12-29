import subprocess
import time

import httpx
import psycopg
from langchain_postgres import PostgresChatMessageHistory
from psycopg import sql

import settings
from chat.database import CHAT_HISTORY_TABLE, get_admin_connection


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
            with get_admin_connection() as conn:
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


def ensure_app_role(conn: psycopg.Connection) -> None:
    role = settings.POSTGRES_APP_USER

    if not role or not role.strip() or role == settings.POSTGRES_USER:
        raise ValueError("Invalid PostgreSQL application role")

    existing_role = conn.execute(
        """
        SELECT rolcanlogin, rolsuper, rolcreatedb,
            rolcreaterole, rolreplication, rolbypassrls
        FROM pg_roles
        WHERE rolname = %s
        """,
        (role,),
    ).fetchone()

    if existing_role is not None:
        if existing_role != (True, False, False, False, False, False):
            raise RuntimeError("Unexpected application role privileges")

        return

    conn.execute(sql.SQL("CREATE ROLE {} LOGIN").format(sql.Identifier(role)))

    password = settings.postgres_app_password().get_secret_value()

    if not password or not password.strip():
        raise ValueError("Application password is required")

    conn.pgconn.change_password(
        role.encode(),
        password.encode(),
    )


def initialize_postgres() -> None:
    with get_admin_connection() as admin_conn:
        PostgresChatMessageHistory.create_tables(admin_conn, CHAT_HISTORY_TABLE)

        ensure_app_role(admin_conn)

        admin_conn.execute(
            sql.SQL("GRANT SELECT, INSERT ON TABLE {} TO {}").format(
                sql.Identifier("public", CHAT_HISTORY_TABLE),
                sql.Identifier(str(settings.POSTGRES_APP_USER)),
            )
        )

        admin_conn.execute(
            sql.SQL("GRANT USAGE ON SEQUENCE {} TO {}").format(
                sql.Identifier("public", f"{CHAT_HISTORY_TABLE}_id_seq"),
                sql.Identifier(str(settings.POSTGRES_APP_USER)),
            )
        )

    print(f"PostgreSQL table '{CHAT_HISTORY_TABLE}' is ready.")


def main() -> None:
    start_databases()
    wait_for_databases()

    initialize_postgres()
