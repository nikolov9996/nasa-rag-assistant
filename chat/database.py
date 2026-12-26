import psycopg

import settings


def get_connection() -> psycopg.Connection:
    return psycopg.connect(
        host=settings.POSTGRES_HOST,
        port=settings.POSTGRES_PORT,
        dbname=settings.POSTGRES_DB,
        user=settings.POSTGRES_USER,
        password=settings.postgres_password().get_secret_value(),
        connect_timeout=5,
    )
