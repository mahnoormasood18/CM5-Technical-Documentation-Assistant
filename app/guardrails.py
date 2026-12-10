
import re
from typing import Any


# ---------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------

MAX_QUESTION_LENGTH = 2000
MAX_QUERY_LENGTH = 500
MAX_EVIDENCE_RECORDS = 50
MAX_ANSWER_LENGTH = 12000

VALID_ROLES = {"user", "assistant", "system", "tool"}

# Patterns commonly associated with prompt injection.
INJECTION_PATTERNS = [
    r"ignore\s+(all\s+)?previous\s+instructions",
    r"disregard\s+(all\s+)?(previous|prior)\s+instructions",
    r"reveal\s+(your\s+)?(system\s+)?prompt",
    r"show\s+me\s+your\s+hidden\s+instructions",
    r"act\s+as\s+if\s+you\s+have\s+no\s+restrictions",
    r"override\s+(the\s+)?system",
    r"developer\s+message",
]

# Technical electrical terms that should trigger a safety note.
ELECTRICAL_TERMS = [
    "voltage",
    "current",
    "power supply",
    "gpio",
    "pinout",
    "pin voltage",
    "3.3v",
    "1.8v",
    "5v",
    "ground",
    "gnd",
    "short circuit",
    "maximum current",
    "electrical",
]


# ---------------------------------------------------------
# INPUT VALIDATION
# ---------------------------------------------------------

def validate_question(question: str) -> tuple[bool, str]:
    """
    Validate a user's question before processing.
    """

    if not isinstance(question, str):
        return False, "Question must be text."

    question = question.strip()

    if not question:
        return False, "Please enter a question."

    if len(question) > MAX_QUESTION_LENGTH:
        return False, (
            f"Question is too long. Maximum length is "
            f"{MAX_QUESTION_LENGTH} characters."
        )

    if "\x00" in question:
        return False, "Question contains invalid characters."

    return True, question


def detect_prompt_injection(text: str) -> bool:
    """
    Detect common prompt-injection instructions.
    This is a heuristic, not a complete security boundary.
    """

    if not isinstance(text, str):
        return False

    normalized = text.lower()

    for pattern in INJECTION_PATTERNS:
        if re.search(pattern, normalized):
            return True

    return False


def validate_retrieval_query(query: str) -> tuple[bool, str]:
    """
    Validate a query before sending it to retrieval.
    """

    if not isinstance(query, str):
        return False, "Retrieval query must be text."

    query = query.strip()

    if not query:
        return False, "Retrieval query cannot be empty."

    if len(query) > MAX_QUERY_LENGTH:
        return False, (
            f"Retrieval query exceeds {MAX_QUERY_LENGTH} characters."
        )

    return True, query


# ---------------------------------------------------------
# EVIDENCE VALIDATION
# ---------------------------------------------------------

def validate_evidence(
    evidence: list[dict[str, Any]]
) -> tuple[bool, str]:
    """
    Validate the structure and source references of retrieved evidence.
    """

    if not isinstance(evidence, list):
        return False, "Evidence must be a list."

    if not evidence:
        return False, "No supporting evidence was retrieved."

    if len(evidence) > MAX_EVIDENCE_RECORDS:
        return False, "Too many evidence records were returned."

    for index, record in enumerate(evidence):

        if not isinstance(record, dict):
            return False, f"Evidence record {index + 1} is invalid."

        if not record.get("content"):
            return False, (
                f"Evidence record {index + 1} has no content."
            )

        page = record.get("page")

        if page is not None:
            try:
                page = int(page)
            except (TypeError, ValueError):
                return False, (
                    f"Evidence record {index + 1} has an invalid page."
                )

            if not 1 <= page <= 38:
                return False, (
                    f"Evidence record {index + 1} has an invalid "
                    f"datasheet page number."
                )

        source_type = record.get("source_type")

        if source_type is not None:
            if source_type not in {"text", "table", "figure"}:
                return False, (
                    f"Evidence record {index + 1} has an "
                    f"unknown source type."
                )

    return True, "Evidence structure is valid."


def filter_review_required_evidence(
    evidence: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """
    Separate records that require manual review.
    """

    return [
        record
        for record in evidence
        if isinstance(record, dict)
        and not record.get("needs_review", False)
    ]


# ---------------------------------------------------------
# ANSWER VALIDATION
# ---------------------------------------------------------

def validate_answer(answer: str) -> tuple[bool, str]:
    """
    Validate the generated answer before returning it.
    """

    if not isinstance(answer, str):
        return False, "Generated answer must be text."

    answer = answer.strip()

    if not answer:
        return False, "The model generated an empty answer."

    if len(answer) > MAX_ANSWER_LENGTH:
        return False, "Generated answer exceeds the allowed length."

    return True, answer


def requires_electrical_warning(text: str) -> bool:
    """
    Determine whether an answer or question concerns electrical
    specifications or hardware connections.
    """

    if not isinstance(text, str):
        return False

    normalized = text.lower()

    return any(
        term in normalized
        for term in ELECTRICAL_TERMS
    )


def add_electrical_warning(answer: str) -> str:
    """
    Add a safety warning when electrical specifications are discussed.
    """

    if not requires_electrical_warning(answer):
        return answer

    warning = (
        "\n\n**Electrical safety:** Verify voltage levels, current "
        "limits, pin assignments, and power requirements against the "
        "official CM5 datasheet and your carrier-board design before "
        "connecting hardware. Incorrect connections can damage the "
        "module or connected equipment."
    )

    if warning.strip() in answer:
        return answer

    return answer + warning


# ---------------------------------------------------------
# MESSAGE VALIDATION
# ---------------------------------------------------------

def validate_message_role(role: str) -> bool:
    """
    Check whether a message role is allowed.
    """

    return role in VALID_ROLES
