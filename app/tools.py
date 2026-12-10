
import json

from langchain_core.tools import tool

from app.retrieval import (
    search_text,
    search_tables,
    search_figures,
    search_knowledge,
    get_chroma_collection,
    get_complete_table,
    search_structured_table_rows,
    load_ingestion_data,
    get_original_figure,
)


# --------------------------------------------------
# HELPERS
# --------------------------------------------------

def validate_top_k(top_k, maximum=10):
    try:
        return max(1, min(int(top_k), maximum))
    except (TypeError, ValueError):
        return 5


def format_results(results):
    if not results:
        return "No matching information was found in the datasheet."

    formatted = []

    for index, result in enumerate(results, start=1):
        metadata = result.get("metadata", {}) or {}

        formatted.append({
            "evidence_number": index,
            "record_id": result.get("id"),
            "source_type": metadata.get("source_type"),
            "page_number": metadata.get("page_number"),
            "section": metadata.get("section"),
            "table_number": metadata.get("table_number"),
            "table_id": metadata.get("table_id"),
            "table_title": metadata.get("title"),
            "table_status": metadata.get("status"),
            "needs_review": metadata.get("needs_review"),
            "figure_number": metadata.get("figure_number"),
            "figure_caption": metadata.get("caption"),
            "image_path": metadata.get("image_path"),
            "extraction_warning": metadata.get("extraction_warning"),
            "content": result.get("content"),
            "hybrid_score": result.get("hybrid_score"),
            "semantic_rank": result.get("semantic_rank"),
            "keyword_rank": result.get("keyword_rank"),
            "semantic_distance": result.get("semantic_distance"),
            "bm25_score": result.get("bm25_score"),
        })

    return json.dumps(
        formatted,
        indent=2,
        ensure_ascii=False,
        default=str,
    )


# --------------------------------------------------
# TEXT SEARCH
# --------------------------------------------------

@tool
def search_datasheet_text(query: str, top_k: int = 5) -> str:
    """
    Search technical explanations, descriptions,
    specifications, and other datasheet text.
    """

    if not query or not query.strip():
        return "Please provide a search query."

    results = search_text(
        query.strip(),
        validate_top_k(top_k),
    )

    return format_results(results)


# --------------------------------------------------
# TABLE SEARCH
# --------------------------------------------------

@tool
def search_datasheet_tables(query: str, top_k: int = 5) -> str:
    """
    Find datasheet tables by number, title, content,
    values, units, or column names.

    Use this tool to identify a table before retrieving
    its complete structured contents.
    """

    if not query or not query.strip():
        return "Please provide a table search query."

    results = search_tables(
        query.strip(),
        validate_top_k(top_k),
    )

    return format_results(results)


@tool
def get_complete_datasheet_table(identifier: str) -> str:
    """
    Retrieve every row and column of a datasheet table.

    The identifier may be a table ID, table number,
    title, or distinctive title text.

    Use this tool when the user asks to show, display,
    retrieve, or inspect a complete table.
    """

    if not identifier or not identifier.strip():
        return "Please provide a table number, ID, or title."

    table = get_complete_table(identifier.strip())

    if not table:
        return (
            f"No structured table matched '{identifier}'. "
            "Search for the table first."
        )

    payload = {
        "source_type": "table",
        "page_number": table.get("page"),
        "table_number": table.get("table_id"),
        "table_title": table.get("title"),
        "table_status": table.get("status"),
        "needs_review": table.get("needs_review"),
        "structured_table": table,
        "content": (
            table.get("search_text")
            or table.get("title")
        ),
    }

    return json.dumps(
        payload,
        indent=2,
        ensure_ascii=False,
        default=str,
    )


@tool
def search_datasheet_table_rows(
    question: str,
    table_identifier: str = "",
    top_k: int = 5,
) -> str:
    """
    Find matching original rows in structured tables.

    Use for questions about individual values, signals,
    specifications, or entries.

    Optionally restrict the search to a table ID,
    table number, or title.
    """

    if not question or not question.strip():
        return "Please provide a question about the table."

    results = search_structured_table_rows(
        question.strip(),
        table_identifier=table_identifier.strip() or None,
        top_k=validate_top_k(
            top_k,
            maximum=20,
        ),
    )

    if not results:
        return (
            "No matching table rows were found. "
            "Try specifying a table number or title."
        )

    payload = {
        "source_type": "table_rows",
        "question": question,
        "table_identifier": table_identifier or None,
        "matching_rows": results,
        "result_count": len(results),
    }

    return json.dumps(
        payload,
        indent=2,
        ensure_ascii=False,
        default=str,
    )


# --------------------------------------------------
# FIGURE SEARCH
# --------------------------------------------------
@tool
def search_datasheet_figures(query: str, top_k: int = 5) -> str:
    """
    Find original figures by searching relevant datasheet text
    and matching the resulting page numbers to figure pages.
    """

    if not query or not query.strip():
        return "Please provide a figure search query."

    top_k = validate_top_k(top_k)

    # Search actual datasheet content, not generic figure captions.
    text_results = search_text(query.strip(), top_k=10)

    if not text_results:
        return "No relevant datasheet pages were found."

    # Collect relevant page numbers in retrieval order.
    relevant_pages = []

    for result in text_results:
        metadata = result.get("metadata", {}) or {}

        page = (
            metadata.get("page_number")
            or metadata.get("page")
        )

        if page is not None and page not in relevant_pages:
            relevant_pages.append(page)

    # Load original figure metadata.
    ingestion_data = load_ingestion_data()

    figures = (
        ingestion_data.get("figures")
        or ingestion_data.get("figure_records")
        or []
    )

    enriched = []

    # Match relevant text pages to original figure pages.
    for page in relevant_pages:

        for figure in figures:

            figure_page = (
                figure.get("page")
                or figure.get("page_number")
            )

            if str(figure_page) != str(page):
                continue

            identifier = (
                figure.get("figure_number")
                or figure.get("number")
                or figure.get("figure_id")
            )

            original = get_original_figure(identifier)

            if not original:
                continue

            matching_text = next(
                (
                    item for item in text_results
                    if str(
                        (item.get("metadata", {}) or {}).get(
                            "page_number",
                            (item.get("metadata", {}) or {}).get("page")
                        )
                    ) == str(page)
                ),
                {}
            )

            figure_number = (
                figure.get("figure_number")
                or figure.get("number")
            )

            caption = (
                figure.get("caption")
                or figure.get("description")
                or f"Figure {figure_number}"
            )

            item = {
                "source_type": "figure",
                "figure_number": figure_number,
                "figure_caption": caption,
                "page_number": figure_page,
                "image_path": original.get("image_path"),
                "display_mode": original.get("display_mode"),
                "original_figure": original,
                "content": (
                    matching_text.get("content")
                    or matching_text.get("search_text")
                    or caption
                ),
                "metadata": {
                    "source_type": "figure",
                    "figure_number": figure_number,
                    "page_number": figure_page,
                },
            }

            enriched.append(item)

            if len(enriched) >= top_k:
                break

        if len(enriched) >= top_k:
            break

    if not enriched:
        return (
            "Relevant datasheet pages were found, but no original "
            "figure is registered on those pages."
        )

        # Preserve original figure metadata instead of passing it
    # through format_results(), which removes image information.
    import re
    import json

    final_results = []

    for item in enriched:
        original = item.get("original_figure") or {}

        if not original:
            number = (
                item.get("figure_number")
                or item.get("metadata", {}).get("figure_number")
            )

            if number is not None:
                original = get_original_figure(number) or {}

        if original:
            original = dict(original)

            # Get the actual descriptive caption from the page text.
            number = original.get("figure_number")
            content = item.get("content", "")

            if number is not None and content:
                pattern = (
                    rf"Figure\s*{number}\s*\.\s*\n+([^\n]+)"
                )
                match = re.search(pattern, content, re.IGNORECASE)

                if match:
                    original["caption"] = match.group(1).strip()

            item["original_figure"] = original
            item["image_path"] = original.get("image_path")
            item["figure_caption"] = original.get("caption")
            item["page_number"] = original.get("page")
            item["figure_number"] = original.get("figure_number")

        final_results.append(item)

    return json.dumps(final_results, ensure_ascii=False, indent=2)


@tool
def get_original_datasheet_figure(identifier: str) -> str:
    """
    Retrieve original extracted figure metadata,
    image path, caption, page, and extraction warnings.

    The identifier may be a figure number or
    distinctive caption text.
    """

    if not identifier or not identifier.strip():
        return "Please provide a figure number or caption."

    figure = get_original_figure(identifier.strip())

    if not figure:
        return (
            f"No original figure matched '{identifier}'. "
            "Search figures first."
        )

    payload = {
        "source_type": "figure",
        "figure_number": figure.get(
            "figure_number",
            figure.get("number"),
        ),
        "figure_caption": figure.get(
            "caption",
            figure.get("description", ""),
        ),
        "page_number": figure.get(
            "page",
            figure.get("page_number"),
        ),
        "image_path": figure.get(
            "image_path",
            figure.get(
                "crop_path",
                figure.get("page_image_path", ""),
            ),
        ),
        "display_mode": figure.get(
            "display_mode",
            "",
        ),
        "extraction_warning": figure.get(
            "extraction_warning",
            figure.get(
                "warning",
                figure.get("warnings", ""),
            ),
        ),
        "original_figure": figure,
        "content": figure.get(
            "caption",
            figure.get("description", ""),
        ),
    }

    return json.dumps(
        payload,
        indent=2,
        ensure_ascii=False,
        default=str,
    )


# --------------------------------------------------
# PAGE SEARCH
# --------------------------------------------------

@tool
def search_datasheet_page(page_number: int) -> str:
    """
    Retrieve all indexed text, table, and figure records
    for a one-based PDF page number.
    """

    if (
        not isinstance(page_number, int)
        or isinstance(page_number, bool)
    ):
        return "Page number must be an integer."

    if page_number < 1 or page_number > 38:
        return (
            "Invalid page number. "
            "The CM5 datasheet has 38 pages."
        )

    _, collection = get_chroma_collection()

    result = collection.get(
        where={
            "page_number": page_number
        },
        include=[
            "documents",
            "metadatas",
        ],
    )

    evidence = []

    for record_id, document, metadata in zip(
        result.get("ids", []),
        result.get("documents", []),
        result.get("metadatas", []),
    ):
        metadata = metadata or {}

        evidence.append({
            "record_id": record_id,
            "source_type": metadata.get("source_type"),
            "page_number": metadata.get("page_number"),
            "metadata": metadata,
            "content": document,
        })

    return json.dumps(
        evidence,
        indent=2,
        ensure_ascii=False,
        default=str,
    )


# --------------------------------------------------
# SECTION SEARCH
# --------------------------------------------------

@tool
def search_datasheet_section(
    section_name: str,
    top_k: int = 5,
) -> str:
    """
    Search technical information belonging to a named
    datasheet section or heading.
    """

    if not section_name or not section_name.strip():
        return "Please provide a section name."

    results = search_text(
        section_name.strip(),
        top_k=10,
    )

    matching = [
        item
        for item in results
        if section_name.casefold()
        in str(
            (item.get("metadata") or {}).get(
                "section",
                "",
            )
        ).casefold()
    ]

    if matching:
        return format_results(
            matching[:validate_top_k(top_k)]
        )

    if results:
        return (
            "No exact section metadata match was found. "
            "Closest results:\n\n"
            + format_results(
                results[:validate_top_k(top_k)]
            )
        )

    return "No matching section information was found."


# --------------------------------------------------
# GLOBAL KNOWLEDGE SEARCH
# --------------------------------------------------

@tool
def search_all_datasheet_knowledge(
    query: str,
    top_k: int = 5,
) -> str:
    """
    Search datasheet text, tables, and figure captions
    together for questions requiring multiple evidence types.
    """

    if not query or not query.strip():
        return "Please provide a search query."

    results = search_knowledge(
        query.strip(),
        validate_top_k(top_k),
    )

    return format_results(results)


# --------------------------------------------------
# TOOL REGISTRY
# --------------------------------------------------

CM5_TOOLS = [
    search_datasheet_text,
    search_datasheet_tables,
    get_complete_datasheet_table,
    search_datasheet_table_rows,
    search_datasheet_figures,
    get_original_datasheet_figure,
    search_datasheet_page,
    search_datasheet_section,
    search_all_datasheet_knowledge,
]


def get_tools():
    return CM5_TOOLS


# --------------------------------------------------
# DIRECT EXECUTION
# --------------------------------------------------

if __name__ == "__main__":
    print("CM5 retrieval tools loaded successfully.")

    for item in CM5_TOOLS:
        print(f"- {item.name}: {item.description}")

    print("Total tools:", len(CM5_TOOLS))
