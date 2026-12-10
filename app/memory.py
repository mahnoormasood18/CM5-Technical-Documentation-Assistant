
import json
from contextlib import contextmanager
from uuid import uuid4

from psycopg.conninfo import make_conninfo
from psycopg.types.json import Jsonb
from langgraph.checkpoint.postgres import PostgresSaver

from app.config import (
    DB_HOST,
    DB_PORT,
    DB_NAME,
    DB_USER,
    DB_PASSWORD,
)
from app.database import get_db_connection


# ============================================================
# LANGGRAPH CHECKPOINT PERSISTENCE
# ============================================================

def get_database_uri():
    if not DB_PASSWORD:
        raise ValueError("DB_PASSWORD is missing from the .env file.")

    return make_conninfo(
        host=DB_HOST,
        port=DB_PORT,
        dbname=DB_NAME,
        user=DB_USER,
        password=DB_PASSWORD,
    )


@contextmanager
def get_checkpointer():
    database_uri = get_database_uri()

    with PostgresSaver.from_conn_string(database_uri) as checkpointer:
        checkpointer.setup()
        yield checkpointer


# ============================================================
# CONVERSATION MANAGEMENT
# ============================================================

def create_conversation(
    title="New Conversation",
    user_id="default_user",
):
    if not user_id:
        raise ValueError("user_id cannot be empty.")

    conversation_id = uuid4()

    with get_db_connection() as connection:
        connection.execute(
            """
            INSERT INTO conversations (
                conversation_id,
                title,
                details
            )
            VALUES (%s, %s, %s);
            """,
            (
                conversation_id,
                title,
                Jsonb({"user_id": user_id}),
            ),
        )

    return str(conversation_id)


def list_conversations(user_id="default_user"):
    with get_db_connection() as connection:
        rows = connection.execute(
            """
            SELECT
                c.conversation_id,
                c.title,
                c.created_at,
                c.updated_at,
                COUNT(m.message_id) AS message_count
            FROM conversations c
            LEFT JOIN messages m
                ON c.conversation_id = m.conversation_id
            WHERE c.details->>'user_id' = %s
            GROUP BY c.conversation_id
            ORDER BY c.updated_at DESC;
            """,
            (user_id,),
        ).fetchall()

    return rows


def get_conversation_history(
    conversation_id,
    user_id="default_user",
):
    with get_db_connection() as connection:
        rows = connection.execute(
            """
            SELECT
                m.message_id,
                m.role,
                m.content,
                m.evidence,
                m.created_at
            FROM messages m
            INNER JOIN conversations c
                ON m.conversation_id = c.conversation_id
            WHERE
                c.conversation_id = %s
                AND c.details->>'user_id' = %s
            ORDER BY m.created_at ASC, m.message_id ASC;
            """,
            (conversation_id, user_id),
        ).fetchall()

    return rows


def save_message(
    conversation_id,
    role,
    content,
    evidence=None,
    user_id="default_user",
):
    allowed_roles = {
        "user",
        "assistant",
        "system",
        "tool",
    }

    if role not in allowed_roles:
        raise ValueError("Invalid message role.")

    if not isinstance(content, str) or not content.strip():
        raise ValueError("Message content cannot be empty.")

    with get_db_connection() as connection:

        conversation = connection.execute(
            """
            SELECT conversation_id
            FROM conversations
            WHERE
                conversation_id = %s
                AND details->>'user_id' = %s;
            """,
            (conversation_id, user_id),
        ).fetchone()

        if not conversation:
            raise ValueError(
                "Conversation not found or access denied."
            )

        result = connection.execute(
            """
            INSERT INTO messages (
                conversation_id,
                role,
                content,
                evidence
            )
            VALUES (%s, %s, %s, %s)
            RETURNING message_id;
            """,
            (
                conversation_id,
                role,
                content,
                Jsonb(evidence or []),
            ),
        ).fetchone()

        connection.execute(
            """
            UPDATE conversations
            SET updated_at = NOW()
            WHERE conversation_id = %s;
            """,
            (conversation_id,),
        )

    return result["message_id"]


def update_conversation_title(
    conversation_id,
    title,
    user_id="default_user",
):
    if not title or not title.strip():
        raise ValueError("Conversation title cannot be empty.")

    with get_db_connection() as connection:
        result = connection.execute(
            """
            UPDATE conversations
            SET
                title = %s,
                updated_at = NOW()
            WHERE
                conversation_id = %s
                AND details->>'user_id' = %s
            RETURNING conversation_id;
            """,
            (title.strip(), conversation_id, user_id),
        ).fetchone()

    if not result:
        raise ValueError(
            "Conversation not found or access denied."
        )

    return True


def delete_conversation(
    conversation_id,
    confirmation,
    user_id="default_user",
):
    expected_confirmation = f"DELETE {conversation_id}"

    if confirmation != expected_confirmation:
        raise ValueError(
            f"Confirmation required: {expected_confirmation}"
        )

    with get_db_connection() as connection:
        result = connection.execute(
            """
            DELETE FROM conversations
            WHERE
                conversation_id = %s
                AND details->>'user_id' = %s
            RETURNING conversation_id;
            """,
            (conversation_id, user_id),
        ).fetchone()

    if not result:
        raise ValueError(
            "Conversation not found or access denied."
        )

    return True


# ============================================================
# HUMAN REVIEW MANAGEMENT
# ============================================================

VALID_REVIEW_TYPES = {
    "table",
    "figure",
    "evidence",
    "answer",
    "clarification",
    "manual_verification",
}

VALID_REVIEW_DECISIONS = {
    "approved",
    "rejected",
    "changes_requested",
}


def create_review_request(
    conversation_id,
    review_type,
    request_data,
    user_id="default_user",
):
    if review_type not in VALID_REVIEW_TYPES:
        review_type = "evidence"

    if not isinstance(request_data, dict) or not request_data:
        raise ValueError(
            "Review request data must be a non-empty dictionary."
        )

    with get_db_connection() as connection:

        conversation = connection.execute(
            """
            SELECT conversation_id
            FROM conversations
            WHERE
                conversation_id = %s
                AND details->>'user_id' = %s;
            """,
            (conversation_id, user_id),
        ).fetchone()

        if not conversation:
            raise ValueError(
                "Conversation not found or access denied."
            )

        result = connection.execute(
            """
            INSERT INTO human_reviews (
                review_id,
                conversation_id,
                review_type,
                status,
                request_data
            )
            VALUES (%s, %s, %s, 'pending', %s)
            RETURNING review_id;
            """,
            (
                uuid4(),
                conversation_id,
                review_type,
                Jsonb(request_data),
            ),
        ).fetchone()

    return str(result["review_id"])


def get_review_request(
    review_id,
    user_id="default_user",
):
    with get_db_connection() as connection:
        review = connection.execute(
            """
            SELECT
                r.review_id,
                r.conversation_id,
                r.review_type,
                r.status,
                r.request_data,
                r.decision_data,
                r.created_at,
                r.resolved_at
            FROM human_reviews r
            INNER JOIN conversations c
                ON r.conversation_id = c.conversation_id
            WHERE
                r.review_id = %s
                AND c.details->>'user_id' = %s;
            """,
            (review_id, user_id),
        ).fetchone()

    if not review:
        raise ValueError(
            "Review not found or access denied."
        )

    return review


def list_review_requests(
    user_id="default_user",
    status=None,
):
    allowed_statuses = {
        None,
        "pending",
        "approved",
        "rejected",
        "changes_requested",
    }

    if status not in allowed_statuses:
        raise ValueError("Invalid review status.")

    with get_db_connection() as connection:

        query = """
            SELECT
                r.review_id,
                r.conversation_id,
                r.review_type,
                r.status,
                r.request_data,
                r.decision_data,
                r.created_at,
                r.resolved_at
            FROM human_reviews r
            INNER JOIN conversations c
                ON r.conversation_id = c.conversation_id
            WHERE c.details->>'user_id' = %s
        """

        arguments = [user_id]

        if status:
            query += " AND r.status = %s"
            arguments.append(status)

        query += " ORDER BY r.created_at DESC;"

        reviews = connection.execute(
            query,
            tuple(arguments),
        ).fetchall()

    return reviews


def resolve_review_request(
    review_id,
    decision,
    feedback="",
    user_id="default_user",
):
    if decision not in VALID_REVIEW_DECISIONS:
        raise ValueError(
            f"Decision must be one of: {VALID_REVIEW_DECISIONS}"
        )

    if not isinstance(feedback, str):
        raise ValueError("Feedback must be text.")

    decision_data = {
        "decision": decision,
        "feedback": feedback.strip(),
        "reviewer_user_id": user_id,
    }

    with get_db_connection() as connection:
        result = connection.execute(
            """
            UPDATE human_reviews AS r
            SET
                status = %s,
                decision_data = %s,
                resolved_at = NOW()
            FROM conversations AS c
            WHERE
                r.conversation_id = c.conversation_id
                AND r.review_id = %s
                AND r.status = 'pending'
                AND c.details->>'user_id' = %s
            RETURNING r.review_id, r.status, r.resolved_at;
            """,
            (
                decision,
                Jsonb(decision_data),
                review_id,
                user_id,
            ),
        ).fetchone()

    if not result:
        raise ValueError(
            "Pending review not found, already resolved, "
            "or access denied."
        )

    return result


# ============================================================
# CHECKPOINT ADMINISTRATION
# ============================================================

def _safe_json(value):
    try:
        return json.loads(
            json.dumps(value, default=str)
        )
    except Exception:
        return str(value)


def list_checkpoints(
    limit=50,
    thread_id=None,
):
    """
    List PostgreSQL LangGraph checkpoints.

    This is read-only. It does not modify or delete checkpoints.
    """

    limit = max(1, min(int(limit), 200))

    config = None

    if thread_id:
        config = {
            "configurable": {
                "thread_id": str(thread_id),
            }
        }

    checkpoints = []

    with get_checkpointer() as saver:

        for item in saver.list(
            config,
            limit=limit,
        ):
            checkpoint_config = item.config or {}
            configurable = checkpoint_config.get(
                "configurable",
                {},
            )

            checkpoint = item.checkpoint or {}
            metadata = item.metadata or {}

            parent_config = item.parent_config or {}

            checkpoints.append({
                "thread_id": configurable.get("thread_id"),
                "checkpoint_id": configurable.get("checkpoint_id"),
                "parent_checkpoint_id": (
                    parent_config
                    .get("configurable", {})
                    .get("checkpoint_id")
                ),
                "checkpoint_ts": checkpoint.get("ts"),
                "step": metadata.get("step"),
                "source": metadata.get("source"),
                "writes": _safe_json(
                    metadata.get("writes", {})
                ),
                "metadata": _safe_json(metadata),
            })

    return checkpoints


def get_checkpoint_details(
    thread_id,
    checkpoint_id=None,
):
    """
    Inspect one checkpoint and its saved graph state.
    Does not change the checkpoint.
    """

    config = {
        "configurable": {
            "thread_id": str(thread_id),
        }
    }

    if checkpoint_id:
        config["configurable"]["checkpoint_id"] = str(
            checkpoint_id
        )

    with get_checkpointer() as saver:
        item = saver.get_tuple(config)

    if item is None:
        return None

    checkpoint_config = item.config or {}
    configurable = checkpoint_config.get(
        "configurable",
        {},
    )

    checkpoint = item.checkpoint or {}

    return {
        "thread_id": configurable.get(
            "thread_id",
            str(thread_id),
        ),
        "checkpoint_id": configurable.get(
            "checkpoint_id"
        ),
        "checkpoint": _safe_json(checkpoint),
        "metadata": _safe_json(
            item.metadata or {}
        ),
        "parent_config": _safe_json(
            item.parent_config
        ),
        "pending_writes": _safe_json(
            item.pending_writes or []
        ),
        "state_values": _safe_json(
            checkpoint.get("channel_values", {})
        ),
    }
