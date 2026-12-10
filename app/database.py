
from contextlib import contextmanager

import psycopg
from psycopg.rows import dict_row

from app.config import (
    DB_HOST,
    DB_PORT,
    DB_NAME,
    DB_USER,
    DB_PASSWORD,
)


def get_connection():
    """Create a PostgreSQL database connection."""

    if not DB_PASSWORD:
        raise ValueError("DB_PASSWORD is missing from the .env file.")

    return psycopg.connect(
        host=DB_HOST,
        port=DB_PORT,
        dbname=DB_NAME,
        user=DB_USER,
        password=DB_PASSWORD,
        row_factory=dict_row,
    )



@contextmanager
def get_db_connection():
    """Provide a connection and close it automatically."""


    connection = get_connection()

    try:
        yield connection
        connection.commit()

    except Exception:
        connection.rollback()
        raise

    finally:
        connection.close()


def test_connection():
    """Check whether PostgreSQL is accessible."""

    with get_db_connection() as connection:
        result = connection.execute(
            "SELECT current_database() AS database, "
            "current_user AS user;"
        ).fetchone()

        return result


def initialize_database():
    """Create the application's persistent database tables."""

    statements = [
        """
        CREATE TABLE IF NOT EXISTS conversations (
            conversation_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
            title TEXT NOT NULL DEFAULT 'New Conversation',
            details JSONB NOT NULL DEFAULT '{}'::jsonb,
            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
            updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
        );
        """,
        """
        CREATE TABLE IF NOT EXISTS messages (
            message_id BIGSERIAL PRIMARY KEY,
            conversation_id UUID NOT NULL
                REFERENCES conversations(conversation_id)
                ON DELETE CASCADE,
            role VARCHAR(30) NOT NULL,
            content TEXT NOT NULL,
            evidence JSONB NOT NULL DEFAULT '[]'::jsonb,
            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
        );
        """,
        """
        CREATE TABLE IF NOT EXISTS human_reviews (
            review_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
            conversation_id UUID
                REFERENCES conversations(conversation_id)
                ON DELETE SET NULL,
            review_type VARCHAR(50) NOT NULL,
            status VARCHAR(30) NOT NULL DEFAULT 'pending',
            request_data JSONB NOT NULL DEFAULT '{}'::jsonb,
            decision_data JSONB,
            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
            resolved_at TIMESTAMPTZ
        );
        """,
        """
        CREATE INDEX IF NOT EXISTS idx_messages_conversation
        ON messages(conversation_id, created_at);
        """,
        """
        CREATE INDEX IF NOT EXISTS idx_reviews_status
        ON human_reviews(status);
        """,
    ]

    with get_db_connection() as connection:
        for statement in statements:
            connection.execute(statement)

    print("Database tables initialized successfully.")
