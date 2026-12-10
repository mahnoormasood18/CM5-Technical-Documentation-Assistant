
import hashlib
import json
import re
from pathlib import Path
from collections import Counter

import pymupdf
import pdfplumber

from app.config import PDF_PATH, STORAGE_PATH, FIGURES_PATH


# ============================================================
# CONFIGURATION
# ============================================================

CHUNK_SIZE = 1200
CHUNK_OVERLAP = 150
FIGURE_SCALE = 2

INGESTION_PATH = STORAGE_PATH / "ingestion"
EMBEDDED_IMAGES_PATH = FIGURES_PATH / "embedded"

INGESTION_PATH.mkdir(parents=True, exist_ok=True)
FIGURES_PATH.mkdir(parents=True, exist_ok=True)
EMBEDDED_IMAGES_PATH.mkdir(parents=True, exist_ok=True)


# ============================================================
# GENERAL UTILITIES
# ============================================================

def clean_text(value):
    """Normalize extracted text without changing technical values."""

    if value is None:
        return ""

    value = str(value)
    value = value.replace("\xa0", " ")
    value = value.replace("\u200b", "")
    value = value.replace("\u2060", "")
    value = re.sub(r"[ \t]+", " ", value)

    return value.strip()


def sha256_file(file_path):
    """Calculate the SHA256 checksum of the source PDF."""

    digest = hashlib.sha256()

    with open(file_path, "rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)

    return digest.hexdigest()


def safe_filename(value):
    """Create a filesystem-safe filename."""

    value = re.sub(r"[^a-zA-Z0-9_-]+", "_", str(value))
    return value.strip("_")


# ============================================================
# PDF METADATA
# ============================================================

def extract_pdf_metadata():

    if not PDF_PATH.exists():
        raise FileNotFoundError(
            f"PDF file not found: {PDF_PATH}"
        )

    document = pymupdf.open(PDF_PATH)

    metadata = {
        "filename": PDF_PATH.name,
        "file_path": str(PDF_PATH),
        "file_size_mb": round(
            PDF_PATH.stat().st_size / (1024 * 1024), 2
        ),
        "total_pages": len(document),
        "title": clean_text(
            document.metadata.get("title")
        ),
        "author": clean_text(
            document.metadata.get("author")
        ),
        "subject": clean_text(
            document.metadata.get("subject")
        ),
        "creator": clean_text(
            document.metadata.get("creator")
        ),
        "sha256": sha256_file(PDF_PATH),
    }

    document.close()

    return metadata


# ============================================================
# PAGE TEXT EXTRACTION
# ============================================================

def extract_page_text():

    document = pymupdf.open(PDF_PATH)

    pages = []
    warnings = []

    for page_number, page in enumerate(document, start=1):

        try:
            text = clean_text(
                page.get_text("text", sort=True)
            )

            pages.append({
                "page": page_number,
                "text": text,
                "word_count": len(text.split()),
                "has_text": bool(text),
            })

            if not text:
                warnings.append(
                    f"Page {page_number}: no extractable text"
                )

        except Exception as exc:

            warnings.append(
                f"Page {page_number}: text extraction failed: {exc}"
            )

            pages.append({
                "page": page_number,
                "text": "",
                "word_count": 0,
                "has_text": False,
            })

    document.close()

    return pages, warnings


# ============================================================
# SECTION AND HEADING DETECTION
# ============================================================

def detect_sections(pages):

    document = pymupdf.open(PDF_PATH)

    sections = []

    numbered_heading = re.compile(
        r"^(\d+(?:\.\d+)*\.?)\s+(.{2,120})$"
    )

    for page_number, page_record in enumerate(
        pages, start=1
    ):

        page = document[page_number - 1]

        try:
            page_dict = page.get_text("dict")
            heading_candidates = []

            font_sizes = []

            for block in page_dict.get("blocks", []):

                if "lines" not in block:
                    continue

                for line in block["lines"]:

                    spans = line.get("spans", [])

                    line_text = clean_text(
                        "".join(
                            span.get("text", "")
                            for span in spans
                        )
                    )

                    if not line_text:
                        continue

                    sizes = [
                        span.get("size", 0)
                        for span in spans
                        if span.get("text", "").strip()
                    ]

                    if not sizes:
                        continue

                    font_size = max(sizes)
                    is_bold = any(
                        "bold" in span.get("font", "").lower()
                        for span in spans
                    )

                    font_sizes.extend(sizes)

                    heading_candidates.append({
                        "text": line_text,
                        "font_size": font_size,
                        "is_bold": is_bold,
                        "bbox": line.get("bbox"),
                    })

            if not font_sizes:
                continue

            average_font = sum(font_sizes) / len(font_sizes)

            for candidate in heading_candidates:

                heading = candidate["text"]

                # Ignore table-of-contents leaders.
                if "...." in heading or "\u2060" in heading:
                    continue

                if len(heading) > 120:
                    continue

                match = numbered_heading.match(heading)

                # Numbered headings are recognized structurally.
                if match:

                    sections.append({
                        "section_number": match.group(1),
                        "title": clean_text(match.group(2)),
                        "page": page_number,
                        "bbox": candidate["bbox"],
                        "heading_type": "numbered",
                    })

                # Also preserve prominent unnumbered headings.
                elif (
                    candidate["is_bold"]
                    and candidate["font_size"] >= average_font * 1.15
                    and not heading.endswith((".", ";", ","))
                ):

                    sections.append({
                        "section_number": None,
                        "title": heading,
                        "page": page_number,
                        "bbox": candidate["bbox"],
                        "heading_type": "styled",
                    })

        except Exception as exc:

            sections.append({
                "page": page_number,
                "extraction_warning": str(exc),
            })

    document.close()

    return sections


# ============================================================
# TEXT CHUNKING
# ============================================================

def create_text_chunks(pages, sections):

    chunks = []

    valid_sections = [
        section for section in sections
        if "title" in section
    ]

    for page_record in pages:

        text = page_record["text"]

        if not text:
            continue

        page_number = page_record["page"]

        page_sections = [
            section for section in valid_sections
            if section["page"] <= page_number
        ]

        current_section = (
            page_sections[-1]["title"]
            if page_sections else "General"
        )

        start = 0
        chunk_index = 1

        while start < len(text):

            end = min(start + CHUNK_SIZE, len(text))

            # Prefer ending at a word boundary.
            if end < len(text):
                boundary = text.rfind(" ", start, end)

                if boundary > start:
                    end = boundary

            content = text[start:end].strip()

            if content:

                chunks.append({
                    "chunk_id": (
                        f"p{page_number}_chunk{chunk_index}"
                    ),
                    "content": content,
                    "search_text": (
                        f"Section: {current_section}\n"
                        f"Page: {page_number}\n"
                        f"{content}"
                    ),
                    "page": page_number,
                    "section": current_section,
                    "chunk_index": chunk_index,
                    "source": PDF_PATH.name,
                })

                chunk_index += 1

            if end >= len(text):
                break

            start = max(0, end - CHUNK_OVERLAP)

    return chunks


# ============================================================
# TABLE EXTRACTION UTILITIES
# ============================================================

def clean_table_rows(rows):

    cleaned = []

    for row in rows or []:

        cleaned_row = [
            clean_text(cell)
            for cell in (row or [])
        ]

        # Preserve empty cells and column positions.
        cleaned.append(cleaned_row)

    return cleaned


def get_table_title(page, table_bbox):

    """Find a possible table caption immediately above a table."""

    try:

        x0, y0, x1, y1 = table_bbox

        top = max(0, y0 - 90)

        crop = page.crop(
            (0, top, page.width, y0)
        )

        nearby_text = crop.extract_text() or ""

        lines = [
            clean_text(line)
            for line in nearby_text.splitlines()
            if clean_text(line)
        ]

        # Prefer explicit table captions.
        for line in reversed(lines):

            if re.match(
                r"^Table\s+\d+",
                line,
                re.IGNORECASE
            ):
                return line

        # Otherwise preserve a short nearby heading.
        for line in reversed(lines):

            if len(line) <= 120 and not line.endswith(","):
                return line

    except Exception:
        pass

    return None


def detect_table_headers(rows):

    """Determine whether the first row appears to contain headers."""

    if len(rows) < 2:
        return [], rows

    first_row = rows[0]

    nonempty = [
        cell for cell in first_row
        if cell
    ]

    if len(nonempty) < 2:
        return [], rows

    textual_cells = sum(
        1 for cell in nonempty
        if not re.fullmatch(
            r"[-+]?\d+(?:\.\d+)?",
            cell
        )
    )

    if textual_cells / len(nonempty) >= 0.5:

        return first_row, rows[1:]

    return [], rows


def classify_table_content(title, headers, rows):

    """Infer a broad table category from its extracted content."""

    content = " ".join(
        [
            title or "",
            *headers,
            *[
                cell
                for row in rows[:8]
                for cell in row
            ],
        ]
    ).lower()

    categories = {
        "GPIO": [
            "gpio", "function selection", "gpio function"
        ],
        "Pinout": [
            "pin", "signal", "connector"
        ],
        "Electrical specifications": [
            "voltage", "current", "minimum",
            "maximum", "typical", "electrical"
        ],
        "Interfaces": [
            "spi", "i2c", "uart", "ethernet",
            "controller", "interface"
        ],
        "Ordering": [
            "part number", "wireless", "ram",
            "emmc", "model"
        ],
        "Mechanical": [
            "mounting hole", "coordinate",
            "reference", "length", "width"
        ],
        "Reliability": [
            "mtbf", "failure", "reliability"
        ],
        "Compatibility": [
            "cm4", "cm5", "mapping"
        ],
        "Revision history": [
            "revision", "changes", "release"
        ],
    }

    matches = []

    for category, keywords in categories.items():

        if any(keyword in content for keyword in keywords):
            matches.append(category)

    if len(matches) == 1:
        return matches[0]

    if len(matches) > 1:
        return " / ".join(matches)

    return "Unclassified"


# ============================================================
# STRUCTURED TABLE EXTRACTION
# ============================================================

def extract_tables():

    table_records = []
    warnings = []

    with pdfplumber.open(PDF_PATH) as pdf:

        for page_number, page in enumerate(
            pdf.pages, start=1
        ):

            try:

                detected_tables = page.find_tables()

                for table_index, table in enumerate(
                    detected_tables, start=1
                ):

                    rows = clean_table_rows(
                        table.extract()
                    )

                    if not rows:
                        continue

                    column_count = max(
                        (len(row) for row in rows),
                        default=0
                    )

                    nonempty_rows = [
                        row for row in rows
                        if any(row)
                    ]

                    title = get_table_title(
                        page,
                        table.bbox
                    )

                    headers, data_rows = (
                        detect_table_headers(rows)
                    )

                    category = classify_table_content(
                        title,
                        headers,
                        data_rows
                    )

                    filled_cells = sum(
                        bool(cell)
                        for row in rows
                        for cell in row
                    )

                    total_cells = sum(
                        len(row) for row in rows
                    )

                    fill_ratio = (
                        filled_cells / total_cells
                        if total_cells else 0
                    )

                    # Keep every extracted candidate.
                    # Low-quality candidates are flagged,
                    # not silently discarded.
                    if (
                        len(nonempty_rows) < 2
                        or column_count < 2
                        or fill_ratio < 0.15
                    ):
                        status = "needs_review"
                    else:
                        status = "extracted"

                    table_id = (
                        f"table_p{page_number}_"
                        f"{table_index}"
                    )

                    effective_title = (
                        title
                        if title
                        else f"Untitled table on page {page_number}"
                    )

                    search_text = "\n".join([
                        effective_title,
                        category,
                        " ".join(headers),
                        *[
                            " | ".join(row)
                            for row in data_rows
                        ],
                    ])

                    table_records.append({
                        "table_id": table_id,
                        "page": page_number,
                        "table_index": table_index,
                        "title": effective_title,
                        "caption": title,
                        "category": category,
                        "headers": headers,
                        "rows": data_rows if headers else rows,
                        "raw_rows": rows,
                        "row_count": len(rows),
                        "column_count": column_count,
                        "bbox": list(table.bbox),
                        "fill_ratio": round(fill_ratio, 3),
                        "status": status,
                        "search_text": search_text,
                        "source": PDF_PATH.name,
                    })

            except Exception as exc:

                warnings.append(
                    f"Page {page_number}: table extraction failed: {exc}"
                )

    # Identify possible cross-page continuations.
    # These are suggestions only; tables are not merged blindly.
    for index, current in enumerate(table_records):

        current_headers = [
            clean_text(value).lower()
            for value in current["headers"]
            if value
        ]

        if not current_headers:
            continue

        for previous in table_records[:index]:

            previous_headers = [
                clean_text(value).lower()
                for value in previous["headers"]
                if value
            ]

            if (
                current["page"] == previous["page"] + 1
                and current_headers == previous_headers
            ):

                group_id = (
                    f"possible_continuation_"
                    f"{previous['table_id']}"
                )

                current["continuation_group"] = group_id
                previous["continuation_group"] = group_id
                current["possible_continuation"] = True
                previous["possible_continuation"] = True

                break

    return table_records, warnings


# ============================================================
# FIGURE CAPTION DETECTION
# ============================================================

def extract_figure_captions():

    document = pymupdf.open(PDF_PATH)

    figures = []
    warnings = []

    caption_pattern = re.compile(
        r"^\s*Figure\s+(\d+)\s*\.\s*(.*?)\s*$",
        re.IGNORECASE
    )

    for page_number, page in enumerate(
        document, start=1
    ):

        try:

            page_dict = page.get_text("dict")

            for block in page_dict.get("blocks", []):

                if "lines" not in block:
                    continue

                for line in block["lines"]:

                    spans = line.get("spans", [])

                    caption_text = clean_text(
                        "".join(
                            span.get("text", "")
                            for span in spans
                        )
                    )

                    match = caption_pattern.match(
                        caption_text
                    )

                    if not match:
                        continue

                    number = int(match.group(1))

                    bbox_values = [
                        span.get("bbox")
                        for span in spans
                        if span.get("text", "").strip()
                    ]

                    if not bbox_values:
                        continue

                    bbox = [
                        min(item[0] for item in bbox_values),
                        min(item[1] for item in bbox_values),
                        max(item[2] for item in bbox_values),
                        max(item[3] for item in bbox_values),
                    ]

                    figure_id = (
                        f"figure_{number}_page_{page_number}"
                    )

                    figures.append({
                        "figure_id": figure_id,
                        "figure_number": number,
                        "caption": caption_text,
                        "description": caption_text,
                        "page": page_number,
                        "bbox": bbox,
                        "source": PDF_PATH.name,
                    })

        except Exception as exc:

            warnings.append(
                f"Page {page_number}: figure detection failed: {exc}"
            )

    document.close()

    return figures, warnings


# ============================================================
# ORIGINAL FIGURE RENDERING
# ============================================================


# ============================================================
# FIGURE REGION DETECTION
# ============================================================

def rectangle_gap(rect_a, rect_b):

    """Calculate horizontal and vertical gaps between rectangles."""

    dx = max(
        rect_a.x0 - rect_b.x1,
        rect_b.x0 - rect_a.x1,
        0
    )

    dy = max(
        rect_a.y0 - rect_b.y1,
        rect_b.y0 - rect_a.y1,
        0
    )

    return dx, dy


def cluster_graphics(rectangles, tolerance=24):

    """
    Group nearby image and vector drawing rectangles.

    This combines separate PDF drawing objects into larger
    candidate figure regions.
    """

    clusters = [
        pymupdf.Rect(rect)
        for rect in rectangles
        if not pymupdf.Rect(rect).is_empty
    ]

    changed = True

    while changed:

        changed = False

        for i in range(len(clusters)):

            for j in range(i + 1, len(clusters)):

                dx, dy = rectangle_gap(
                    clusters[i],
                    clusters[j]
                )

                if dx <= tolerance and dy <= tolerance:

                    clusters[i].include_rect(
                        clusters[j]
                    )

                    clusters.pop(j)

                    changed = True
                    break

            if changed:
                break

    return clusters


# ============================================================
# FIGURE GRAPHIC DETECTION
# ============================================================

def get_page_graphics(page):

    """
    Detect graphic objects on a PDF page.

    Supports:
    - Embedded raster images
    - Vector drawings
    - Diagrams composed of multiple vector objects

    Excludes page-sized backgrounds and insignificant objects.
    """

    page_rect = page.rect

    page_area = page_rect.width * page_rect.height

    rectangles = []

    # --------------------------------------------------------
    # 1. Embedded image placements
    # --------------------------------------------------------

    try:

        for image_info in page.get_image_info(xrefs=True):

            rect = pymupdf.Rect(
                image_info["bbox"]
            )

            rect &= page_rect

            if rect.is_empty:
                continue

            area = rect.width * rect.height

            # Ignore page-sized images. These are commonly
            # scanned pages rather than individual figures.
            if area >= page_area * 0.80:
                continue

            if rect.width < 5 or rect.height < 5:
                continue

            rectangles.append(rect)

    except Exception as exc:

        print(
            f"Image detection warning on page "
            f"{page.number + 1}: {exc}"
        )

    # --------------------------------------------------------
    # 2. Vector drawing objects
    # --------------------------------------------------------

    try:

        for drawing in page.get_drawings():

            rect = pymupdf.Rect(
                drawing["rect"]
            )

            rect &= page_rect

            if rect.is_empty:
                continue

            area = rect.width * rect.height

            if rect.width < 1 or rect.height < 1:
                continue

            # Ignore full-page borders/backgrounds.
            if (
                rect.width >= page_rect.width * 0.95
                and rect.height >= page_rect.height * 0.95
            ):
                continue

            # Ignore insignificant fragments.
            if area < 2:
                continue

            rectangles.append(rect)

    except Exception as exc:

        print(
            f"Vector detection warning on page "
            f"{page.number + 1}: {exc}"
        )

    return rectangles


# ============================================================
# FIGURE CAPTION ASSOCIATION
# ============================================================

def select_figure_region(
    caption_rect,
    clusters,
    page_rect,
    max_distance=450
):

    """
    Select the graphic cluster most likely to belong to
    a figure caption.

    Uses:
    - Distance from caption
    - Horizontal alignment
    - Graphic area

    Checks above and below the caption.
    """

    candidates = []

    caption_center_x = (
        caption_rect.x0 + caption_rect.x1
    ) / 2

    for cluster in clusters:

        cluster_center_x = (
            cluster.x0 + cluster.x1
        ) / 2

        horizontal_gap = max(
            caption_rect.x0 - cluster.x1,
            cluster.x0 - caption_rect.x1,
            0
        )

        horizontal_center_distance = abs(
            caption_center_x - cluster_center_x
        )

        # Most technical PDF captions appear below figures.
        if cluster.y1 <= caption_rect.y0:

            vertical_gap = (
                caption_rect.y0 - cluster.y1
            )

            position_penalty = 0

        # Also support captions placed above figures.
        elif cluster.y0 >= caption_rect.y1:

            vertical_gap = (
                cluster.y0 - caption_rect.y1
            )

            position_penalty = 60

        else:
            continue

        if vertical_gap > max_distance:
            continue

        area = cluster.width * cluster.height

        # Prefer nearby, reasonably sized graphic groups.
        score = (
            vertical_gap
            + horizontal_gap * 0.35
            + horizontal_center_distance * 0.15
            + position_penalty
            - min(area ** 0.5, 150) * 0.10
        )

        candidates.append({
            "rect": cluster,
            "score": score,
            "vertical_gap": vertical_gap,
        })

    if not candidates:
        return None

    candidates.sort(
        key=lambda item: item["score"]
    )

    primary = candidates[0]["rect"]

    # --------------------------------------------------------
    # Include nearby clusters that may be separate panels
    # or components of the same diagram.
    # --------------------------------------------------------

    figure_rect = pymupdf.Rect(primary)

    for candidate in candidates[1:]:

        rect = candidate["rect"]

        dx, dy = rectangle_gap(
            figure_rect,
            rect
        )

        if dx <= 40 and dy <= 40:

            figure_rect.include_rect(rect)

    return figure_rect


# ============================================================
# FIGURE TEXT AND ANNOTATION DETECTION
# ============================================================

def include_figure_labels(page, figure_rect, caption_rect):

    """
    Include text labels and annotations located within
    or immediately around the detected graphic region.
    """

    expanded = pymupdf.Rect(figure_rect)

    expanded.x0 -= 18
    expanded.y0 -= 18
    expanded.x1 += 18
    expanded.y1 += 18

    page_dict = page.get_text("dict")

    for block in page_dict.get("blocks", []):

        if "lines" not in block:
            continue

        for line in block["lines"]:

            for span in line.get("spans", []):

                text = clean_text(
                    span.get("text", "")
                )

                if not text:
                    continue

                text_rect = pymupdf.Rect(
                    span["bbox"]
                )

                # Never include the figure caption itself.
                if text_rect.intersects(caption_rect):
                    continue

                if text_rect.intersects(expanded):

                    figure_rect.include_rect(
                        text_rect
                    )

    return figure_rect


# ============================================================
# ORIGINAL FIGURE RENDERING
# ============================================================

def render_figure_pages(figures):

    """
    Extract and render individual figures from PDF pages.

    Figure regions are identified using image and vector
    drawing clusters associated with detected captions.

    No full-page fallback is used.
    """

    document = pymupdf.open(PDF_PATH)

    rendered = []

    for figure in figures:

        try:

            page = document[
                figure["page"] - 1
            ]

            caption_rect = pymupdf.Rect(
                figure["bbox"]
            )

            # 1. Detect graphics on this page.
            graphic_rectangles = get_page_graphics(
                page
            )

            if not graphic_rectangles:

                raise ValueError(
                    "No embedded images or vector graphics detected."
                )

            # 2. Group related graphic objects.
            clusters = cluster_graphics(
                graphic_rectangles,
                tolerance=24
            )

            if not clusters:

                raise ValueError(
                    "No graphic clusters could be identified."
                )

            # 3. Associate a graphic cluster with the caption.
            figure_rect = select_figure_region(
                caption_rect,
                clusters,
                page.rect
            )

            if figure_rect is None:

                raise ValueError(
                    "No suitable graphic region found near caption."
                )

            # 4. Include diagram labels and annotations.
            figure_rect = include_figure_labels(
                page,
                figure_rect,
                caption_rect
            )

            # 5. Add a small rendering margin.
            figure_rect.x0 -= 8
            figure_rect.y0 -= 8
            figure_rect.x1 += 8
            figure_rect.y1 += 8

            figure_rect &= page.rect

            if figure_rect.is_empty:

                raise ValueError(
                    "Detected figure region is empty."
                )

            # 6. Render the actual figure region.
            output_path = (
                FIGURES_PATH /
                f"{safe_filename(figure['figure_id'])}.png"
            )

            pixmap = page.get_pixmap(
                matrix=pymupdf.Matrix(
                    FIGURE_SCALE,
                    FIGURE_SCALE
                ),
                clip=figure_rect,
                alpha=False
            )

            pixmap.save(output_path)

            # 7. Preserve figure metadata.
            figure["image_path"] = str(
                output_path.relative_to(
                    PDF_PATH.parent.parent
                )
            )

            figure["display_mode"] = (
                "extracted_graphic_region"
            )

            figure["image_extracted"] = True

            figure["image_bbox"] = [
                round(value, 2)
                for value in figure_rect
            ]

            figure["graphic_cluster_count"] = len(
                clusters
            )

            rendered.append(figure)

            print(
                f"SUCCESS: Figure {figure['figure_number']} "
                f"| Page {figure['page']} "
                f"| {pixmap.width}x{pixmap.height}"
            )

        except Exception as exc:

            figure["image_extracted"] = False

            figure["image_error"] = str(exc)

            print(
                f"REVIEW REQUIRED: {figure['figure_id']} "
                f"| {exc}"
            )

    document.close()

    return rendered



# ============================================================
# EMBEDDED IMAGE EXTRACTION
# ============================================================

def extract_embedded_images():

    document = pymupdf.open(PDF_PATH)

    images = []
    warnings = []
    extracted_xrefs = set()

    for page_number, page in enumerate(
        document, start=1
    ):

        try:

            page_images = page.get_images(full=True)

            for image_index, image_info in enumerate(
                page_images, start=1
            ):

                xref = image_info[0]

                if xref in extracted_xrefs:
                    continue

                extracted_xrefs.add(xref)

                try:

                    image_data = document.extract_image(xref)

                    extension = image_data["ext"]

                    filename = (
                        f"image_{xref}.{extension}"
                    )

                    output_path = (
                        EMBEDDED_IMAGES_PATH / filename
                    )

                    with open(output_path, "wb") as file:
                        file.write(image_data["image"])

                    images.append({
                        "image_id": f"embedded_{xref}",
                        "xref": xref,
                        "page": page_number,
                        "width": image_data.get("width"),
                        "height": image_data.get("height"),
                        "extension": extension,
                        "image_path": str(
                            output_path.relative_to(
                                PDF_PATH.parent.parent
                            )
                        ),
                    })

                except Exception as exc:

                    warnings.append(
                        f"Page {page_number}, image {xref}: {exc}"
                    )

        except Exception as exc:

            warnings.append(
                f"Page {page_number}: image extraction failed: {exc}"
            )

    document.close()

    return images, warnings


# ============================================================
# INGESTION VALIDATION
# ============================================================

def validate_ingestion(
    metadata,
    pages,
    sections,
    chunks,
    tables,
    figures,
    embedded_images,
    warnings,
):

    total_pages = metadata["total_pages"]

    processed_pages = len(pages)

    text_pages = sum(
        1 for page in pages
        if page["has_text"]
    )

    missing_pages = [
        page["page"]
        for page in pages
        if not page["has_text"]
    ]

    table_statuses = Counter(
        table["status"]
        for table in tables
    )

    figure_failures = [
        figure["figure_id"]
        for figure in figures
        if not figure.get("image_extracted", False)
    ]

    figure_review_required = [
    figure["figure_id"]
    for figure in figures
    if not figure.get("image_extracted", False)
]

    return {
        "total_pages": total_pages,
        "processed_pages": processed_pages,
        "text_pages": text_pages,
        "pages_without_text": missing_pages,
        "section_count": len(sections),
        "text_chunk_count": len(chunks),
        "table_count": len(tables),
        "table_statuses": dict(table_statuses),
        "figure_count": len(figures),
        "figure_render_failures": figure_failures,
        "embedded_image_count": len(embedded_images),
        "warning_count": len(warnings),
        "figures_requiring_review": figure_review_required,
        "warnings": warnings,
        "complete": (
            processed_pages == total_pages
            and not missing_pages
            and not figure_failures
        ),
    }


# ============================================================
# SAVE INGESTION RESULTS
# ============================================================

def save_ingestion_results(data):

    data_path = (
        INGESTION_PATH / "ingestion_data.json"
    )

    manifest_path = (
        INGESTION_PATH / "ingestion_manifest.json"
    )

    with open(
        data_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            data,
            file,
            indent=4,
            ensure_ascii=False,
        )

    with open(
        manifest_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            data["manifest"],
            file,
            indent=4,
            ensure_ascii=False,
        )

    return data_path, manifest_path


# ============================================================
# COMPLETE INGESTION PIPELINE
# ============================================================

def run_ingestion():

    print("\nStarting CM5 datasheet ingestion...")

    warnings = []

    # 1. Metadata
    print("\n[1/9] Extracting PDF metadata...")

    metadata = extract_pdf_metadata()

    # 2. Page text
    print("[2/9] Extracting page text...")

    pages, page_warnings = extract_page_text()
    warnings.extend(page_warnings)

    # 3. Sections
    print("[3/9] Detecting sections and headings...")

    sections = detect_sections(pages)

    # 4. Text chunks
    print("[4/9] Creating searchable text chunks...")

    chunks = create_text_chunks(
        pages,
        sections
    )

    # 5. Tables
    print("[5/9] Extracting structured tables...")

    tables, table_warnings = extract_tables()
    warnings.extend(table_warnings)

    # 6. Figure captions
    print("[6/9] Detecting figure captions...")

    figures, figure_warnings = extract_figure_captions()
    warnings.extend(figure_warnings)

    # 7. Original figures
    print("[7/9] Extracting and rendering original figure regions...")

    figures = render_figure_pages(figures)

    # 8. Embedded images
    print("[8/9] Extracting embedded PDF images...")

    embedded_images, image_warnings = (
        extract_embedded_images()
    )

    warnings.extend(image_warnings)

    # 9. Validation and saving
    print("[9/9] Validating and saving results...")

    summary = validate_ingestion(
        metadata,
        pages,
        sections,
        chunks,
        tables,
        figures,
        embedded_images,
        warnings,
    )

    manifest = {
        "document": metadata,
        "summary": summary,
        "extraction_version": "2.0",
    }

    ingestion_data = {
        "metadata": metadata,
        "pages": pages,
        "sections": sections,
        "text_chunks": chunks,
        "tables": tables,
        "figures": figures,
        "embedded_images": embedded_images,
        "manifest": manifest,
    }

    data_path, manifest_path = save_ingestion_results(
        ingestion_data
    )

    print("\n" + "=" * 55)
    print("CM5 INGESTION SUMMARY")
    print("=" * 55)

    print(f"Document: {PDF_PATH.name}")
    print(f"Pages processed: {summary['processed_pages']}/{summary['total_pages']}")
    print(f"Pages with text: {summary['text_pages']}")
    print(f"Sections detected: {summary['section_count']}")
    print(f"Text chunks created: {summary['text_chunk_count']}")
    print(f"Tables extracted: {summary['table_count']}")
    print(f"Table statuses: {summary['table_statuses']}")
    print(f"Figures detected: {summary['figure_count']}")
    print(f"Embedded images: {summary['embedded_image_count']}")
    print(f"Warnings: {summary['warning_count']}")

    print("\nSaved files:")
    print(data_path)
    print(manifest_path)

    if warnings:
        print("\nExtraction warnings:")

        for warning in warnings:
            print(f"- {warning}")

    print("\nIngestion pipeline completed.")

    return ingestion_data


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":
    run_ingestion()
 