import psycopg

import settings

CHAT_HISTORY_TABLE = "chat_history"


def get_admin_connection() -> psycopg.Connection:

    role = settings.POSTGRES_USER
    password = settings.postgres_password().get_secret_value()

    if not role or not role.strip():
        raise ValueError("Invalid PostgreSQL application role [Admin]!")

    if not password or not password.strip():
        raise ValueError("Application password is required!")

    return psycopg.connect(
        host=settings.POSTGRES_HOST,
        port=settings.POSTGRES_PORT,
        dbname=settings.POSTGRES_DB,
        user=role,
        password=password,
        connect_timeout=5,
    )


def get_app_connection() -> psycopg.Connection:
    role = settings.POSTGRES_APP_USER
    password = settings.postgres_app_password().get_secret_value()

    if not role or not role.strip() or role == settings.POSTGRES_USER:
        raise ValueError("Invalid PostgreSQL application role! [App]")

    if not password or not password.strip():
        raise ValueError("Application password is required!")

    return psycopg.connect(
        host=settings.POSTGRES_HOST,
        port=settings.POSTGRES_PORT,
        dbname=settings.POSTGRES_DB,
        user=role,
        password=password,
        connect_timeout=5,
    )
