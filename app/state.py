
from typing import Annotated, TypedDict, Any

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


class AgentState(TypedDict, total=False):

    # -----------------------------------------------------
    # CONVERSATION
    # -----------------------------------------------------
    messages: Annotated[list[AnyMessage], add_messages]
    conversation_id: str
    user_id: str

    # -----------------------------------------------------
    # USER REQUEST
    # -----------------------------------------------------
    question: str
    intent: str
    needs_clarification: bool
    clarification_question: str
    resolved_question: str

    # -----------------------------------------------------
    # AGENT PLANNING AND TOOL EXECUTION
    # -----------------------------------------------------
    selected_tools: list[str]
    tool_results: list[dict[str, Any]]
    activity_log: list[dict[str, Any]]

    # -----------------------------------------------------
    # RETRIEVED EVIDENCE
    # -----------------------------------------------------
    evidence: list[dict[str, Any]]
    evidence_sufficient: bool
    evidence_status: str

    # -----------------------------------------------------
    # STRUCTURED OUTPUT
    # -----------------------------------------------------
    structured_tables: list[dict[str, Any]]
    matching_table_rows: list[dict[str, Any]]
    original_figures: list[dict[str, Any]]

    # -----------------------------------------------------
    # RETRIEVAL RETRIES
    # -----------------------------------------------------
    retry_count: int
    max_retries: int

    # -----------------------------------------------------
    # HUMAN-IN-THE-LOOP
    # -----------------------------------------------------
    requires_human_review: bool
    review_status: str
    review_reason: str
    review_request_id: str
    review_data: dict[str, Any]
    human_feedback: str
    human_decision: str
    awaiting_human: bool

    # -----------------------------------------------------
    # EXECUTION / CHECKPOINT ADMINISTRATION
    # -----------------------------------------------------
    execution_type: str
    source_checkpoint_id: str
    source_thread_id: str
    fork_parent_thread_id: str
    replayed: bool
    forked: bool

    # -----------------------------------------------------
    # WORKFLOW CONTROL
    # -----------------------------------------------------
    workflow_status: str
    next_action: str

    # -----------------------------------------------------
    # FINAL RESPONSE
    # -----------------------------------------------------
    answer: str

    # -----------------------------------------------------
    # ERROR HANDLING
    # -----------------------------------------------------
    error: str
