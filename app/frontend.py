
import json

import pandas as pd
import streamlit as st

from app.agent import (
    run_agent,
    resume_agent_review,
    replay_checkpoint,
    fork_checkpoint,
)

from app.memory import (
    create_conversation,
    list_conversations,
    get_conversation_history,
    list_review_requests,
    list_checkpoints,
    get_checkpoint_details,
)

from app.retrieval import resolve_local_asset


USER_ID = "default_user"


# ============================================================
# PAGE CONFIGURATION
# ============================================================

def configure_page():

    st.set_page_config(
        page_title="CM5 Technical Documentation Assistant",
        page_icon="🔧",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    st.title("CM5 Technical Documentation Assistant")

    st.caption(
        "Ask questions about the Raspberry Pi Compute Module 5 datasheet."
    )


# ============================================================
# GENERAL HELPERS
# ============================================================

def parse_json_value(value, default):

    if isinstance(value, str):
        try:
            return json.loads(value)

        except json.JSONDecodeError:
            return default

    return value if value is not None else default


# ============================================================
# CONVERSATION MANAGEMENT
# ============================================================

def load_conversations():

    return list_conversations(
        user_id=USER_ID
    )


def load_history(conversation_id):

    return get_conversation_history(
        conversation_id,
        user_id=USER_ID,
    )


def initialize_session():

    defaults = {
        "conversation_id": None,
        "messages": [],
        "last_error": None,
        "last_activity": [],
        "last_execution": "normal",
        "pending_execution_type": "normal",
        "selected_checkpoint": None,
    }

    for key, value in defaults.items():

        if key not in st.session_state:
            st.session_state[key] = value


def open_conversation(conversation_id):

    st.session_state.conversation_id = str(
        conversation_id
    )

    st.session_state.messages = load_history(
        conversation_id
    )

    st.session_state.last_error = None
    st.session_state.pending_execution_type = "normal"


def start_new_conversation():

    st.session_state.conversation_id = None
    st.session_state.messages = []
    st.session_state.last_error = None
    st.session_state.last_activity = []
    st.session_state.last_execution = "normal"
    st.session_state.pending_execution_type = "normal"


# ============================================================
# STRUCTURED TABLE DISPLAY
# ============================================================

def rows_to_dataframe(table):

    headers = (
        table.get("headers")
        or table.get("columns")
        or []
    )

    rows = (
        table.get("rows")
        or table.get("raw_rows")
        or table.get("data")
        or []
    )

    normalized = []

    for row in rows:

        if isinstance(row, dict):
            normalized.append(row)

        elif isinstance(row, (list, tuple)):

            normalized.append({
                str(headers[index])
                if index < len(headers)
                else f"Column {index + 1}": value

                for index, value in enumerate(row)
            })

        else:
            normalized.append({
                "Value": row
            })

    return pd.DataFrame(
        normalized,
        columns=headers or None,
    )


def display_structured_table(table):

    if not isinstance(table, dict):
        return

    title = (
        table.get("title")
        or table.get("table_title")
        or "Datasheet table"
    )

    page = table.get(
        "page",
        table.get("page_number", "Unknown"),
    )

    table_id = (
        table.get("table_id")
        or table.get("table_number")
        or "Not provided"
    )

    status = str(
        table.get(
            "status",
            table.get("table_status", "unknown"),
        )
    ).lower()

    needs_review = (
        bool(table.get("needs_review"))
        or status.replace(" ", "_") == "needs_review"
    )

    st.markdown(f"**{title}**")

    st.caption(
        f"Table ID: {table_id} · "
        f"Page: {page} · "
        f"{table.get('row_count', len(table.get('rows') or []))} rows"
    )

    if needs_review:
        st.warning(
            "Extraction marked this table as needing review. "
            "Verify its values against the original PDF."
        )

    dataframe = rows_to_dataframe(table)

    if dataframe.empty:

        st.warning(
            "No structured rows were extracted for this table."
        )

    else:

        st.dataframe(
            dataframe,
            use_container_width=True,
            hide_index=True,
        )

    if table.get("caption"):
        st.caption(
            f"Caption: {table['caption']}"
        )


def display_table_rows(record):

    rows = record.get("matching_rows") or []

    if not rows:
        return

    st.markdown(
        "**Matching original table rows**"
    )

    for item in rows:

        st.markdown(
            f"**{item.get('table_title', 'Table')}** · "
            f"Page {item.get('page', 'Unknown')} · "
            f"Row {item.get('row_number', '?')}"
        )

        row = item.get("row") or {}

        if isinstance(row, dict):

            st.dataframe(
                pd.DataFrame([row]),
                use_container_width=True,
                hide_index=True,
            )

        if (
            item.get("needs_review")
            or str(
                item.get("table_status", "")
            ).lower().replace(" ", "_") == "needs_review"
        ):

            st.warning(
                "This row belongs to a table marked "
                "as needing extraction review."
            )


# ============================================================
# ORIGINAL FIGURE DISPLAY
# ============================================================

def display_original_figure(record):

    figure = record.get("original_figure") or {}

    number = (
        record.get("figure_number")
        or figure.get("figure_number")
        or figure.get("number")
        or "Unknown"
    )

    caption = (
        record.get("figure_caption")
        or record.get("caption")
        or figure.get("caption")
        or figure.get("description")
        or ""
    )

    page = record.get(
        "page_number",
        record.get(
            "page",
            figure.get(
                "page",
                figure.get("page_number", "Unknown"),
            ),
        ),
    )

    image_path = (
        record.get("image_path")
        or figure.get("image_path")
        or figure.get("crop_path")
        or figure.get("page_image_path")
    )

    warning = (
        record.get("extraction_warning")
        or figure.get("extraction_warning")
        or figure.get("warning")
        or figure.get("warnings")
    )

    st.markdown(
        f"**Figure {number}**"
    )

    if caption:
        st.write(caption)

    st.caption(
        f"Page: {page}"
    )

    if image_path:

        resolved = resolve_local_asset(
            image_path
        )

        if resolved:

            st.image(
                str(resolved),
                caption=(
                    f"Original datasheet figure — "
                    f"Figure {number}, page {page}"
                ),
                use_container_width=True,
            )

        else:

            st.warning(
                "Original figure image could not be found: "
                f"{image_path}"
            )

    else:

        st.warning(
            "No original image path was recorded for this figure."
        )

    if warning:

        warning_text = (
            warning
            if isinstance(warning, str)
            else json.dumps(
                warning,
                ensure_ascii=False,
            )
        )

        st.warning(
            f"Figure extraction warning: {warning_text}"
        )


# ============================================================
# AGENT ACTIVITY LOG
# ============================================================

def display_activity_log(activity):

    if not activity:
        return

    with st.expander(
        "Agent activity",
        expanded=False,
    ):

        for item in activity:

            if not isinstance(item, dict):
                st.write(str(item))
                continue

            event = item.get(
                "event",
                "activity",
            ).replace("_", " ").title()

            detail = (
                item.get("tool")
                or item.get("detail")
                or ""
            )

            st.markdown(
                f"- **{event}:** {detail}"
            )


# ============================================================
# EVIDENCE DISPLAY
# ============================================================

def display_evidence(
    evidence,
    show_expander=True,
):

    evidence = parse_json_value(
        evidence,
        [],
    )

    if not isinstance(evidence, list) or not evidence:
        return

    execution = next(
        (
            item
            for item in evidence
            if (
                isinstance(item, dict)
                and item.get("source_type") == "execution_metadata"
            )
        ),
        {},
    )

    visible = [
        item
        for item in evidence
        if (
            isinstance(item, dict)
            and item.get("source_type") != "execution_metadata"
        )
    ]

    def render():

        if execution.get("execution_type") in {
            "replayed",
            "forked",
        }:

            st.info(
                f"Execution: "
                f"{execution['execution_type'].title()}"
                + (
                    f" · Source checkpoint: "
                    f"{execution.get('source_checkpoint_id')}"
                    if execution.get("source_checkpoint_id")
                    else ""
                )
            )

        if execution.get("activity_log"):

            st.caption("Saved agent activity")

            for activity_item in execution.get(
                "activity_log",
                [],
            ):

                if isinstance(activity_item, dict):

                    event = activity_item.get(
                        "event",
                        "activity",
                    ).replace("_", " ").title()

                    detail = (
                        activity_item.get("tool")
                        or activity_item.get("detail")
                        or ""
                    )

                    st.markdown(
                        f"- **{event}:** {detail}"
                    )

        st.caption(
            f"{len(visible)} evidence record(s)"
        )

        for index, item in enumerate(
            visible,
            start=1,
        ):

            source_type = item.get(
                "source_type",
                "source",
            )

            metadata = item.get("metadata") or {}

            page = item.get(
                "page_number",
                item.get(
                    "page",
                    metadata.get("page_number", "Unknown"),
                ),
            )

            st.markdown(
                f"**Evidence {index} — {source_type}**"
            )

            structured_table = item.get(
                "structured_table"
            )

            if isinstance(structured_table, dict):

                display_structured_table(
                    structured_table
                )

            elif item.get("matching_rows"):

                display_table_rows(item)

            elif (
                source_type == "table"
                and (
                    item.get("headers") is not None
                    or metadata.get("headers") is not None
                )
            ):

                display_structured_table(item)

            if (
                source_type == "figure"
                or item.get("figure_number") is not None
                or item.get("original_figure")
            ):

                display_original_figure(item)

            content = (
                item.get("content")
                or item.get("search_text")
                or ""
            )

            if (
                content
                and not structured_table
                and not item.get("matching_rows")
            ):

                st.caption(
                    f"Page: {page}"
                )

                st.write(content)

            if (
                item.get("needs_review")
                or str(
                    item.get(
                        "table_status",
                        item.get("status", ""),
                    )
                ).lower().replace(" ", "_") == "needs_review"
            ):

                st.warning(
                    "This evidence requires manual verification."
                )

            if item.get("human_verified"):

                st.success(
                    "Human verification recorded."
                )

            if item.get("excluded_from_answer"):

                st.error(
                    "This evidence was excluded after human review."
                )

            st.divider()

    has_figure = any(
        item.get("source_type") == "figure"
        or item.get("figure_number") is not None
        or item.get("original_figure")
        for item in visible
    )

    if show_expander:

        with st.expander(
            "Retrieved evidence",
            expanded=has_figure,
        ):
            render()

    else:
        render()


# ============================================================
# CHAT MESSAGE DISPLAY
# ============================================================


def display_message(message):

    role = message.get(
        "role",
        "assistant",
    )

    if role not in {
        "user",
        "assistant",
    }:
        return

    content = message.get(
        "content",
        "",
    )

    evidence = parse_json_value(
        message.get("evidence"),
        [],
    )

    with st.chat_message(role):

        # Display the assistant's answer.
        st.markdown(
            content or ""
        )

        if (
            role == "assistant"
            and isinstance(evidence, list)
        ):

            # Display original figures directly below the answer.
            for item in evidence:

                if not isinstance(item, dict):
                    continue

                if (
                    item.get("source_type") == "figure"
                    or item.get("figure_number") is not None
                    or item.get("original_figure")
                ):

                    display_original_figure(item)

            # Keep the complete evidence section.
            display_evidence(evidence)


def display_chat_history():

    for message in st.session_state.messages:
        display_message(message)


# ============================================================
# CONVERSATION SIDEBAR
# ============================================================

def render_conversation_sidebar():

    with st.sidebar:

        st.header("Conversations")

        if st.button(
            "＋ New conversation",
            use_container_width=True,
        ):

            start_new_conversation()
            st.rerun()

        conversations = load_conversations()

        if not conversations:

            st.info(
                "No previous conversations."
            )

        for conversation in conversations:

            conversation_id = str(
                conversation["conversation_id"]
            )

            title = (
                conversation.get("title")
                or "New Conversation"
            )

            count = conversation.get(
                "message_count",
                0,
            )

            active = (
                conversation_id
                == st.session_state.conversation_id
            )

            label = (
                f"{'● ' if active else ''}"
                f"{title} · {count}"
            )

            if st.button(
                label,
                key=f"conversation_{conversation_id}",
                use_container_width=True,
            ):

                open_conversation(
                    conversation_id
                )

                st.rerun()

        st.divider()

        st.caption(
            "Persistent conversations and LangGraph checkpoints: PostgreSQL"
        )

        st.caption(
            "Datasheet embeddings and retrieval: ChromaDB"
        )


# ============================================================
# CHAT INPUT
# ============================================================

def render_chat_input():

    if st.session_state.last_error:

        with st.expander("Previous request error"):
            st.error(
                st.session_state.last_error
            )

    question = st.chat_input(
        "Ask a question about the CM5 datasheet..."
    )

    if not question:
        return

    try:

        if not st.session_state.conversation_id:

            st.session_state.conversation_id = (
                create_conversation(
                    title=question[:60],
                    user_id=USER_ID,
                )
            )

        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):

            with st.spinner(
                "Searching the datasheet and preparing an answer..."
            ):

                execution_type = st.session_state.get(
                    "pending_execution_type",
                    "normal",
                )

                result = run_agent(
                    question,
                    st.session_state.conversation_id,
                    USER_ID,
                    execution_type=execution_type,
                )

                st.session_state.pending_execution_type = "normal"

            st.markdown(
                result.get("answer", "")
            )
                        # Display original figure images directly in the response.
                        # Parse evidence before displaying original figures.
            evidence_records = parse_json_value(
                result.get("evidence"),
                [],
            )

            figure_records = [
                item
                for item in evidence_records
                if isinstance(item, dict)
                and (
                    item.get("source_type") == "figure"
                    or item.get("figure_number") is not None
                    or item.get("original_figure")
                )
            ]

            # Display figures directly below the answer.
            for figure_record in figure_records:
                display_original_figure(figure_record)

            if result.get("awaiting_human"):

                st.warning(
                    "Human verification is required. "
                    "Open the Human Review tab."
                )

                display_activity_log(
                    result.get("activity_log", [])
                )

            display_evidence(
                result.get("evidence", [])
            )

            if result.get("execution_type") in {
                "replayed",
                "forked",
            }:

                st.info(
                    f"This is a {result['execution_type']} execution."
                )

        st.session_state.last_error = None

        st.session_state.last_activity = (
            result.get("activity_log", [])
        )

        st.session_state.last_execution = (
            result.get("execution_type", "normal")
        )

    except Exception as exc:

        st.session_state.last_error = (
            f"{type(exc).__name__}: {exc}"
        )

        st.error(
            "The request could not be completed. "
            "Your conversation remains saved where possible."
        )

        with st.expander("Technical error details"):
            st.code(
                st.session_state.last_error
            )

    if st.session_state.conversation_id:

        try:

            st.session_state.messages = load_history(
                st.session_state.conversation_id
            )

        except Exception as exc:

            st.warning(
                f"Could not reload conversation history: {exc}"
            )

    st.rerun()


# ============================================================
# HUMAN REVIEW
# ============================================================

def render_human_review():

    st.header("Human Review")

    pending = list_review_requests(
        user_id=USER_ID,
        status="pending",
    )

    if not pending:

        st.info(
            "There are no pending review requests."
        )

        return

    st.write(
        f"Pending review requests: **{len(pending)}**"
    )

    for review in pending:

        review_id = str(
            review["review_id"]
        )

        conversation_id = str(
            review["conversation_id"]
        )

        request_data = parse_json_value(
            review.get("request_data"),
            {},
        )

        if not isinstance(request_data, dict):
            request_data = {}

        with st.expander(
            f"{review.get('review_type', 'Evidence').title()} "
            f"review · {review_id[:8]}",
            expanded=True,
        ):

            st.write(
                request_data.get(
                    "reason",
                    "Manual verification requested.",
                )
            )

            st.write(
                "**Question:**",
                request_data.get(
                    "question",
                    "Not provided",
                ),
            )

            if request_data.get("evidence"):

                display_evidence(
                    request_data["evidence"],
                    show_expander=False,
                )

            with st.form(
                f"review_form_{review_id}"
            ):

                decision = st.selectbox(
                    "Review decision",
                    [
                        "approved",
                        "rejected",
                        "changes_requested",
                    ],
                    key=f"decision_{review_id}",
                )

                feedback = st.text_area(
                    "Review feedback",
                    key=f"feedback_{review_id}",
                    placeholder=(
                        "Explain your decision or "
                        "requested changes..."
                    ),
                )

                submitted = st.form_submit_button(
                    "Submit review decision",
                    use_container_width=True,
                )

            if submitted:

                try:

                    result = resume_agent_review(
                        review_id,
                        decision,
                        feedback,
                        USER_ID,
                    )

                    st.success(
                        f"Review completed: {decision}"
                    )

                    st.markdown(
                        result.get("answer", "")
                    )

                    st.session_state.conversation_id = (
                        conversation_id
                    )

                    st.session_state.messages = load_history(
                        conversation_id
                    )

                    st.rerun()

                except Exception as exc:

                    st.error(
                        "Could not complete the review workflow."
                    )

                    st.code(
                        f"{type(exc).__name__}: {exc}"
                    )


# ============================================================
# DEVELOPER CHECKPOINT ADMINISTRATION
# ============================================================

def render_checkpoint_admin():

    st.header("PostgreSQL LangGraph Checkpoints")

    st.caption(
        "Inspect saved checkpoints. Replay creates a new conversation. "
        "Fork creates a separate conversation from the selected "
        "checkpoint's conversation history. The original thread "
        "is not overwritten."
    )

    conversations = load_conversations()

    owned_threads = {
        str(item["conversation_id"])
        for item in conversations
    }

    try:

        checkpoints = [
            item
            for item in list_checkpoints(limit=200)
            if item.get("thread_id") in owned_threads
        ]

    except Exception as exc:

        st.error(
            f"Could not load checkpoints: {exc}"
        )

        return

    if not checkpoints:

        st.info(
            "No checkpoints are available for your saved conversations yet."
        )

        return

    labels = []
    lookup = {}

    for item in checkpoints:

        thread_id = item.get("thread_id") or "unknown thread"
        checkpoint_id = item.get("checkpoint_id") or "unknown checkpoint"

        label = (
            f"{thread_id[:8]} · "
            f"{checkpoint_id[:18]} · "
            f"step {item.get('step', '?')}"
        )

        labels.append(label)
        lookup[label] = item

    selected = st.selectbox(
        "Select a checkpoint",
        labels,
        key="checkpoint_selector",
    )

    chosen = lookup[selected]

    thread_id = chosen.get("thread_id")
    checkpoint_id = chosen.get("checkpoint_id")

    try:

        details = get_checkpoint_details(
            thread_id,
            checkpoint_id,
        )

        if details:

            st.markdown("**Checkpoint metadata**")

            st.json({
                key: value
                for key, value in details.items()
                if key not in {
                    "state_values",
                    "checkpoint",
                }
            })

            with st.expander(
                "Inspect saved graph state",
                expanded=False,
            ):

                st.json(
                    details.get("state_values", {})
                )

            with st.expander(
                "Inspect full checkpoint payload",
                expanded=False,
            ):

                st.json(
                    details.get("checkpoint", {})
                )

        col1, col2 = st.columns(2)

        with col1:

            if st.button(
                "Replay this checkpoint",
                use_container_width=True,
            ):

                try:

                    with st.spinner(
                        "Replaying the checkpoint request "
                        "in a new conversation..."
                    ):

                        result = replay_checkpoint(
                            thread_id,
                            checkpoint_id,
                            USER_ID,
                        )

                    st.success(
                        "Replay started in a new conversation."
                    )

                    st.session_state.conversation_id = (
                        result["conversation_id"]
                    )

                    st.session_state.messages = load_history(
                        result["conversation_id"]
                    )

                    st.session_state.last_execution = "replayed"

                    st.session_state.last_activity = (
                        result.get("activity_log", [])
                    )

                    st.rerun()

                except Exception as exc:

                    st.error(
                        f"Replay failed: {type(exc).__name__}: {exc}"
                    )

        with col2:

            if st.button(
                "Fork from this checkpoint",
                use_container_width=True,
            ):

                try:

                    result = fork_checkpoint(
                        thread_id,
                        checkpoint_id,
                        USER_ID,
                    )

                    st.success(
                        "A separate forked conversation was created."
                    )

                    st.session_state.conversation_id = (
                        result["conversation_id"]
                    )

                    st.session_state.messages = load_history(
                        result["conversation_id"]
                    )

                    st.session_state.last_execution = "forked"
                    st.session_state.pending_execution_type = "forked"

                    st.rerun()

                except Exception as exc:

                    st.error(
                        f"Fork failed: {type(exc).__name__}: {exc}"
                    )

    except Exception as exc:

        st.error(
            f"Could not inspect selected checkpoint: "
            f"{type(exc).__name__}: {exc}"
        )


# ============================================================
# MAIN APPLICATION
# ============================================================

def main():

    configure_page()
    initialize_session()

    try:

        render_conversation_sidebar()

        chat_tab, review_tab, checkpoint_tab = st.tabs([
            "Chat",
            "Human Review",
            "Developer / Checkpoints",
        ])

        with chat_tab:

            if st.session_state.conversation_id:

                st.caption(
                    f"Conversation: "
                    f"{st.session_state.conversation_id}"
                )

            display_chat_history()
            render_chat_input()

        with review_tab:
            render_human_review()

        with checkpoint_tab:
            render_checkpoint_admin()

    except Exception as exc:

        st.error(
            "The application encountered an error."
        )

        st.exception(exc)


if __name__ == "__main__":
    main()
