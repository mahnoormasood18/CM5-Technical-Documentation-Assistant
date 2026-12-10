
import json
import re
from pathlib import Path

import chromadb
from rank_bm25 import BM25Okapi
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

from app.config import (
    BASE_DIR,
    CHROMA_PATH,
    STORAGE_PATH,
    FIGURES_PATH,
)


# ============================================================
# CONFIGURATION
# ============================================================

COLLECTION_NAME = "cm5_knowledge"
INGESTION_FILE = STORAGE_PATH / "ingestion" / "ingestion_data.json"

EMBEDDING_MODEL = "all-MiniLM-L6-v2"

SEMANTIC_WEIGHT = 0.6
KEYWORD_WEIGHT = 0.4
RRF_K = 60
CANDIDATE_MULTIPLIER = 3


# ============================================================
# GENERAL HELPERS
# ============================================================

def load_ingestion_data():
    if not INGESTION_FILE.exists():
        raise FileNotFoundError(
            f"Ingestion data not found: {INGESTION_FILE}"
        )

    with open(INGESTION_FILE, "r", encoding="utf-8") as file:
        return json.load(file)


def get_list(data, *possible_keys):
    if isinstance(data, list):
        return data

    if not isinstance(data, dict):
        return []

    for key in possible_keys:
        value = data.get(key)
        if isinstance(value, list):
            return value

    for value in data.values():
        if isinstance(value, dict):
            result = get_list(value, *possible_keys)
            if result:
                return result

    return []


def get_value(record, *possible_keys, default=None):
    if not isinstance(record, dict):
        return default

    for key in possible_keys:
        value = record.get(key)
        if value is not None and value != "":
            return value

    return default


def normalize_text(value):
    if value is None:
        return ""

    if isinstance(value, str):
        return value

    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, ensure_ascii=False, default=str)

    return str(value)


def normalize_identifier(value):
    return re.sub(
        r"\s+",
        " ",
        str(value or ""),
    ).strip().lower()


def get_page_number(record):
    value = get_value(
        record,
        "page_number",
        "page",
        "page_num",
        "pdf_page",
        default=None,
    )

    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def normalize_review_status(record):
    """
    Treat either an explicit needs_review flag or a status
    value of needs_review as requiring manual verification.
    """
    if not isinstance(record, dict):
        return False

    metadata = record.get("metadata", {})
    if not isinstance(metadata, dict):
        metadata = {}

    status_values = [
        record.get("status"),
        record.get("table_status"),
        metadata.get("status"),
        metadata.get("table_status"),
        metadata.get("extraction_status"),
    ]

    has_review_status = any(
        normalize_identifier(value) in {
            "needs_review",
            "needs review",
            "review_required",
            "review required",
        }
        for value in status_values
        if value is not None
    )

    explicit_flag = (
        record.get("needs_review") is True
        or metadata.get("needs_review") is True
    )

    if record.get("human_verified") is True:
        return False

    if record.get("excluded_from_answer") is True:
        return False

    return explicit_flag or has_review_status


def normalize_result_metadata(metadata):
    metadata = dict(metadata or {})

    metadata["needs_review"] = normalize_review_status(
        {"metadata": metadata}
    )

    return metadata


def make_record(source_type, index, document, metadata):
    clean_metadata = {}

    for key, value in metadata.items():
        if value is None:
            continue

        if isinstance(value, (dict, list, tuple)):
            value = json.dumps(value, ensure_ascii=False, default=str)

        elif isinstance(value, bool):
            value = bool(value)

        elif isinstance(value, (int, float, str)):
            pass

        else:
            value = str(value)

        clean_metadata[key] = value

    clean_metadata["source_type"] = source_type

    if source_type == "table":
        clean_metadata["needs_review"] = normalize_review_status(
            clean_metadata
        )

    return {
        "id": f"{source_type}_{index}",
        "document": normalize_text(document),
        "metadata": clean_metadata,
    }


# ============================================================
# DATASET PREPARATION
# ============================================================

def prepare_text_records(data):
    records = []

    text_items = get_list(
        data,
        "text_chunks",
        "chunks",
        "text_records",
        "sections",
    )

    for index, item in enumerate(text_items):
        if not isinstance(item, dict):
            continue

        content = get_value(
            item,
            "content",
            "text",
            "chunk",
            "page_content",
            "description",
            default="",
        )

        if not content:
            continue

        metadata = {
            "page_number": get_page_number(item),
            "section": get_value(
                item,
                "section",
                "section_title",
                "heading",
                "title",
                default="",
            ),
            "chunk_index": index,
        }

        records.append(
            make_record("text", index, content, metadata)
        )

    return records


def prepare_table_records(data):
    records = []

    tables = get_list(data, "tables", "table_records")

    for index, table in enumerate(tables):
        if not isinstance(table, dict):
            continue

        table_number = get_value(
            table,
            "table_number",
            "number",
            "table_id",
            "id",
            default=f"table_{index + 1}",
        )

        title = get_value(
            table,
            "title",
            "caption",
            "table_title",
            default="",
        )

        headers = get_value(
            table,
            "headers",
            "columns",
            default=[],
        )

        rows = get_value(
            table,
            "rows",
            "raw_rows",
            "data",
            default=[],
        )

        status = get_value(
            table,
            "table_status",
            "status",
            "extraction_status",
            default="extracted",
        )

        needs_review = normalize_review_status({
            **table,
            "status": status,
        })

        document = "\n".join([
            f"Table number: {table_number}",
            f"Title: {title}",
            f"Headers: {normalize_text(headers)}",
            f"Rows: {normalize_text(rows)}",
        ])

        metadata = {
            "page_number": get_page_number(table),
            "table_number": str(table_number),
            "table_id": str(get_value(
                table,
                "table_id",
                "id",
                default=table_number,
            )),
            "table_title": str(title),
            "status": str(status),
            "needs_review": needs_review,
            "headers": headers,
        }

        records.append(
            make_record("table", index, document, metadata)
        )

    return records


def prepare_figure_records(data):
    records = []

    figures = get_list(data, "figures", "figure_records")

    for index, figure in enumerate(figures):
        if not isinstance(figure, dict):
            continue

        figure_number = get_value(
            figure,
            "figure_number",
            "number",
            "figure_id",
            "id",
            default=f"figure_{index + 1}",
        )

        caption = get_value(
            figure,
            "caption",
            "title",
            "description",
            "figure_caption",
            default="",
        )

        image_path = get_value(
            figure,
            "image_path",
            "path",
            "file_path",
            "crop_path",
            default="",
        )

        document = "\n".join([
            f"Figure number: {figure_number}",
            f"Caption: {caption}",
            f"Description: {get_value(figure, 'description', default='')}",
        ])

        metadata = {
            "page_number": get_page_number(figure),
            "figure_number": str(figure_number),
            "caption": str(caption),
            "image_path": str(image_path),
            "display_mode": str(
                get_value(figure, "display_mode", default="")
            ),
            "extraction_warning": normalize_text(
                get_value(
                    figure,
                    "extraction_warning",
                    "warning",
                    "warnings",
                    default="",
                )
            ),
        }

        records.append(
            make_record("figure", index, document, metadata)
        )

    return records


def prepare_knowledge_records(data):
    return (
        prepare_text_records(data)
        + prepare_table_records(data)
        + prepare_figure_records(data)
    )


# ============================================================
# CHROMA DATABASE
# ============================================================

def get_chroma_collection(reset=False):
    """
    Connect to the existing persistent Chroma collection.

    reset defaults to False so normal application startup
    cannot delete the existing collection.
    """
    client = chromadb.PersistentClient(
        path=str(CHROMA_PATH)
    )

    if reset:
        try:
            client.delete_collection(COLLECTION_NAME)
        except Exception:
            pass

    embedding_function = SentenceTransformerEmbeddingFunction(
        model_name=EMBEDDING_MODEL
    )

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=embedding_function,
        metadata={"hnsw:space": "cosine"},
    )

    return client, collection


def index_knowledge_base(reset=False):
    """
    Index extracted datasheet records.

    Existing collection records are preserved by default.
    This function is not required to launch Streamlit.
    """
    data = load_ingestion_data()
    records = prepare_knowledge_records(data)

    if not records:
        raise ValueError("No searchable records were found.")

    _, collection = get_chroma_collection(reset=reset)

    batch_size = 50

    for start in range(0, len(records), batch_size):
        batch = records[start:start + batch_size]

        collection.upsert(
            ids=[record["id"] for record in batch],
            documents=[record["document"] for record in batch],
            metadatas=[record["metadata"] for record in batch],
        )

    print("Knowledge base indexing completed.")
    print(f"Records indexed: {len(records)}")

    return len(records)


# ============================================================
# HYBRID SEARCH
# ============================================================

def tokenize(text):
    return re.findall(
        r"[a-zA-Z0-9_]+(?:[.+-][a-zA-Z0-9_]+)*",
        normalize_text(text).lower(),
    )


def get_search_corpus(source_type=None):
    _, collection = get_chroma_collection()

    stored = collection.get(
        include=["documents", "metadatas"]
    )

    corpus = []

    ids = stored.get("ids", [])
    documents = stored.get("documents", [])
    metadatas = stored.get("metadatas", [])

    for index, record_id in enumerate(ids):
        document = documents[index] or ""
        metadata = normalize_result_metadata(
            metadatas[index] or {}
        )

        if source_type and metadata.get("source_type") != source_type:
            continue

        searchable_text = (
            document + " " + normalize_text(metadata)
        )

        corpus.append({
            "id": record_id,
            "content": document,
            "metadata": metadata,
            "tokens": tokenize(searchable_text),
        })

    return corpus


def semantic_search(query, top_k=5, source_type=None):
    if not normalize_text(query).strip():
        return []

    _, collection = get_chroma_collection()

    total = collection.count()
    if total == 0:
        return []

    search_arguments = {
        "query_texts": [query],
        "n_results": min(
            max(top_k * CANDIDATE_MULTIPLIER, top_k),
            total,
        ),
        "include": [
            "documents",
            "metadatas",
            "distances",
        ],
    }

    if source_type:
        search_arguments["where"] = {
            "source_type": source_type
        }

    response = collection.query(**search_arguments)

    results = []

    ids = response.get("ids", [[]])[0]
    documents = response.get("documents", [[]])[0]
    metadatas = response.get("metadatas", [[]])[0]
    distances = response.get("distances", [[]])[0]

    for rank, record_id in enumerate(ids):
        metadata = normalize_result_metadata(
            metadatas[rank] or {}
        )

        results.append({
            "id": record_id,
            "content": documents[rank] or "",
            "metadata": metadata,
            "semantic_rank": rank + 1,
            "semantic_distance": (
                distances[rank]
                if rank < len(distances)
                else None
            ),
        })

    return results[:top_k * CANDIDATE_MULTIPLIER]


def keyword_search(query, top_k=5, source_type=None):
    query_tokens = tokenize(query)

    if not query_tokens:
        return []

    corpus = get_search_corpus(
        source_type=source_type
    )

    if not corpus:
        return []

    tokenized_documents = [
        item["tokens"] for item in corpus
    ]

    bm25 = BM25Okapi(tokenized_documents)
    scores = bm25.get_scores(query_tokens)

    ranked = sorted(
        zip(corpus, scores),
        key=lambda item: item[1],
        reverse=True,
    )

    results = []

    for rank, (item, score) in enumerate(ranked):
        if score <= 0:
            continue

        results.append({
            "id": item["id"],
            "content": item["content"],
            "metadata": item["metadata"],
            "keyword_rank": rank + 1,
            "bm25_score": float(score),
        })

        if len(results) >= top_k * CANDIDATE_MULTIPLIER:
            break

    return results


def hybrid_search(query, top_k=5, source_type=None):
    if not normalize_text(query).strip():
        return []

    semantic_results = semantic_search(
        query,
        top_k=top_k,
        source_type=source_type,
    )

    keyword_results = keyword_search(
        query,
        top_k=top_k,
        source_type=source_type,
    )

    combined = {}

    for result in semantic_results:
        record_id = result["id"]

        combined[record_id] = {
            **result,
            "semantic_rank": result.get("semantic_rank"),
            "keyword_rank": None,
            "hybrid_score": 0.0,
        }

        rank = result.get("semantic_rank", 999)

        combined[record_id]["hybrid_score"] += (
            SEMANTIC_WEIGHT / (RRF_K + rank)
        )

    for result in keyword_results:
        record_id = result["id"]

        if record_id not in combined:
            combined[record_id] = {
                **result,
                "semantic_rank": None,
                "keyword_rank": None,
                "hybrid_score": 0.0,
            }

        rank = result.get("keyword_rank", 999)
        combined[record_id]["keyword_rank"] = rank

        combined[record_id]["hybrid_score"] += (
            KEYWORD_WEIGHT / (RRF_K + rank)
        )

    ranked_results = sorted(
        combined.values(),
        key=lambda item: item["hybrid_score"],
        reverse=True,
    )

    for item in ranked_results:
        item["metadata"] = normalize_result_metadata(
            item.get("metadata", {})
        )

    return ranked_results[:top_k]


# ============================================================
# PUBLIC SEARCH FUNCTIONS
# ============================================================

def search_knowledge(query, top_k=5):
    return hybrid_search(query, top_k=top_k)


def search_text(query, top_k=5):
    return hybrid_search(
        query,
        top_k=top_k,
        source_type="text",
    )


def search_tables(query, top_k=5):
    return hybrid_search(
        query,
        top_k=top_k,
        source_type="table",
    )


def search_figures(query, top_k=5):
    return hybrid_search(
        query,
        top_k=top_k,
        source_type="figure",
    )


# ============================================================
# COMPLETE TABLE RETRIEVAL
# ============================================================

def _get_tables_from_data(data):
    return get_list(data, "tables", "table_records")


def _table_identifiers(table):
    return [
        normalize_identifier(get_value(
            table,
            "table_id",
            "id",
            default="",
        )),
        normalize_identifier(get_value(
            table,
            "table_number",
            "number",
            default="",
        )),
        normalize_identifier(get_value(
            table,
            "title",
            "table_title",
            default="",
        )),
        normalize_identifier(get_value(
            table,
            "caption",
            default="",
        )),
    ]


def _normalize_complete_table(table):
    result = dict(table)

    table_id = get_value(
        table,
        "table_id",
        "id",
        "table_number",
        "number",
        default="",
    )

    title = get_value(
        table,
        "title",
        "table_title",
        "caption",
        default="Untitled table",
    )

    headers = get_value(
        table,
        "headers",
        "columns",
        default=[],
    )

    rows = get_value(
        table,
        "rows",
        "raw_rows",
        "data",
        default=[],
    )

    status = get_value(
        table,
        "table_status",
        "status",
        "extraction_status",
        default="extracted",
    )

    needs_review = normalize_review_status({
        **table,
        "status": status,
    })

    result.update({
        "table_id": str(table_id),
        "title": str(title),
        "page": get_page_number(table),
        "headers": headers if isinstance(headers, list) else [],
        "rows": rows if isinstance(rows, list) else [],
        "status": status,
        "table_status": status,
        "needs_review": needs_review,
        "row_count": len(rows) if isinstance(rows, list) else 0,
        "search_text": (
            f"Table: {title}\n"
            f"Table ID: {table_id}\n"
            f"Headers: {normalize_text(headers)}\n"
            f"Rows: {normalize_text(rows)}"
        ),
    })

    return result


def get_complete_table(identifier):
    """
    Retrieve the complete original structured table.

    Matching order:
    1. Exact table ID.
    2. Exact table number.
    3. Exact title/caption.
    4. Unique partial title/caption.
    """
    requested = normalize_identifier(identifier)

    if not requested:
        return None

    tables = _get_tables_from_data(
        load_ingestion_data()
    )

    for table in tables:
        if not isinstance(table, dict):
            continue

        table_id = normalize_identifier(
            get_value(table, "table_id", "id", default="")
        )

        if table_id == requested:
            return _normalize_complete_table(table)

    for table in tables:
        if not isinstance(table, dict):
            continue

        table_number = normalize_identifier(
            get_value(
                table,
                "table_number",
                "number",
                default="",
            )
        )

        if table_number == requested:
            return _normalize_complete_table(table)

    for table in tables:
        if not isinstance(table, dict):
            continue

        if requested in _table_identifiers(table):
            return _normalize_complete_table(table)

    matches = []

    for table in tables:
        if not isinstance(table, dict):
            continue

        title = normalize_identifier(
            get_value(table, "title", "table_title", default="")
        )

        caption = normalize_identifier(
            get_value(table, "caption", default="")
        )

        if (
            title and requested in title
        ) or (
            caption and requested in caption
        ):
            matches.append(table)

    if len(matches) == 1:
        return _normalize_complete_table(matches[0])

    return None


# ============================================================
# STRUCTURED TABLE ROW SEARCH
# ============================================================

def _row_to_dictionary(row, headers):
    if isinstance(row, dict):
        return row

    if isinstance(row, (list, tuple)):
        if isinstance(headers, list) and headers:
            return {
                str(headers[index]): value
                for index, value in enumerate(row)
                if index < len(headers)
            }

        return {
            f"Column {index + 1}": value
            for index, value in enumerate(row)
        }

    return {"Value": row}


def search_structured_table_rows(
    question,
    table_identifier=None,
    top_k=5,
):
    """
    Search individual original table rows.

    Supports exact table filtering and returns row numbers,
    source pages, match terms, and extraction review status.
    """
    query_tokens = set(tokenize(question))

    if not query_tokens:
        return []

    tables = _get_tables_from_data(
        load_ingestion_data()
    )

    if table_identifier:
        requested = normalize_identifier(
            table_identifier
        )

        matched_tables = [
            table
            for table in tables
            if isinstance(table, dict)
            and requested in _table_identifiers(table)
        ]

        if not matched_tables:
            matched_tables = [
                table
                for table in tables
                if isinstance(table, dict)
                and any(
                    requested in value
                    for value in _table_identifiers(table)
                    if value
                )
            ]

        tables = matched_tables

    results = []

    for table in tables:
        if not isinstance(table, dict):
            continue

        headers = get_value(
            table,
            "headers",
            "columns",
            default=[],
        )

        rows = get_value(
            table,
            "rows",
            "raw_rows",
            "data",
            default=[],
        )

        if not isinstance(rows, list):
            continue

        table_id = get_value(
            table,
            "table_id",
            "id",
            "table_number",
            "number",
            default="",
        )

        table_title = get_value(
            table,
            "title",
            "table_title",
            "caption",
            default="Untitled table",
        )

        status = get_value(
            table,
            "table_status",
            "status",
            "extraction_status",
            default="extracted",
        )

        needs_review = normalize_review_status({
            **table,
            "status": status,
        })

        for row_index, original_row in enumerate(rows):
            row_dict = _row_to_dictionary(
                original_row,
                headers,
            )

            row_tokens = set(
                tokenize(normalize_text(row_dict))
            )

            matched_terms = sorted(
                query_tokens.intersection(row_tokens)
            )

            if not matched_terms:
                continue

            score = (
                len(matched_terms)
                / max(len(query_tokens), 1)
            )

            results.append({
                "table_id": str(table_id),
                "table_title": str(table_title),
                "page": get_page_number(table),
                "row_number": row_index + 1,
                "row": row_dict,
                "needs_review": needs_review,
                "table_status": status,
                "matched_terms": matched_terms,
                "match_score": score,
            })

    results.sort(
        key=lambda item: (
            item["match_score"],
            len(item["matched_terms"]),
        ),
        reverse=True,
    )

    return results[:max(1, int(top_k))]


# ============================================================
# ORIGINAL FIGURE RETRIEVAL
# ============================================================

def _normalize_figure(figure):
    result = dict(figure)

    result["figure_number"] = get_value(
        figure,
        "figure_number",
        "number",
        "figure_id",
        "id",
        default="",
    )

    result["caption"] = get_value(
        figure,
        "caption",
        "title",
        "figure_caption",
        "description",
        default="",
    )

    result["page"] = get_page_number(figure)

    result["image_path"] = get_value(
        figure,
        "image_path",
        "path",
        "file_path",
        "crop_path",
        "page_image_path",
        default=None,
    )

    result["extraction_warning"] = get_value(
        figure,
        "extraction_warning",
        "warning",
        "warnings",
        default=None,
    )

    return result


def get_original_figure(identifier):
    requested = normalize_identifier(identifier)

    if not requested:
        return None

    figures = get_list(
        load_ingestion_data(),
        "figures",
        "figure_records",
    )

    for figure in figures:
        if not isinstance(figure, dict):
            continue

        figure_id = normalize_identifier(
            get_value(
                figure,
                "figure_id",
                "id",
                default="",
            )
        )

        figure_number = normalize_identifier(
            get_value(
                figure,
                "figure_number",
                "number",
                default="",
            )
        )

        if requested in (figure_id, figure_number):
            return _normalize_figure(figure)

    for figure in figures:
        if not isinstance(figure, dict):
            continue

        caption = normalize_identifier(
            get_value(
                figure,
                "caption",
                "title",
                "figure_caption",
                default="",
            )
        )

        if requested == caption:
            return _normalize_figure(figure)

    matches = []

    for figure in figures:
        if not isinstance(figure, dict):
            continue

        caption = normalize_identifier(
            get_value(
                figure,
                "caption",
                "title",
                "figure_caption",
                "description",
                default="",
            )
        )

        if caption and requested in caption:
            matches.append(figure)

    if len(matches) == 1:
        return _normalize_figure(matches[0])

    return None


# ============================================================
# SAFE LOCAL IMAGE RESOLUTION
# ============================================================

def resolve_local_asset(image_path):
    """
    Resolve an extracted image only when it is inside the
    project directory. Returns a Path or None.
    """
    if not image_path:
        return None

    try:
        raw_path = Path(str(image_path))
        candidates = []

        if raw_path.is_absolute():
            candidates.append(raw_path)
        else:
            candidates.extend([
                BASE_DIR / raw_path,
                STORAGE_PATH / raw_path,
                FIGURES_PATH / raw_path,
                FIGURES_PATH / raw_path.name,
            ])

        project_root = BASE_DIR.resolve()

        for candidate in candidates:
            try:
                resolved = candidate.resolve()

                if not resolved.is_relative_to(project_root):
                    continue

                if resolved.exists() and resolved.is_file():
                    return resolved

            except (OSError, RuntimeError, ValueError):
                continue

    except (TypeError, OSError, ValueError):
        return None

    return None


# ============================================================
# COLLECTION STATISTICS
# ============================================================

def get_index_statistics():
    _, collection = get_chroma_collection()

    stored = collection.get(
        include=["metadatas"]
    )

    source_counts = {
        "text": 0,
        "table": 0,
        "figure": 0,
    }

    review_count = 0

    for metadata in stored.get("metadatas", []):
        metadata = normalize_result_metadata(
            metadata or {}
        )

        source_type = metadata.get("source_type")

        if source_type in source_counts:
            source_counts[source_type] += 1

        if metadata.get("needs_review"):
            review_count += 1

    return {
        "collection_name": COLLECTION_NAME,
        "total_records": collection.count(),
        "text_records": source_counts["text"],
        "table_records": source_counts["table"],
        "figure_records": source_counts["figure"],
        "records_needing_review": review_count,
    }


if __name__ == "__main__":
    print(json.dumps(
        get_index_statistics(),
        indent=4,
        default=str,
    ))
