from __future__ import annotations

import json
import hashlib
import os
import re
from io import BytesIO
from pathlib import Path
from typing import Any

import fitz

from manuals_rag_common.ids import deterministic_uuid
from manuals_rag_schemas.documents import LogicalNode, ParseResult
from manuals_rag_schemas.enums import DocumentKind, NodeType, ParseProfile

try:
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.base_models import DocumentStream
    from docling.datamodel.pipeline_options import PdfPipelineOptions, TableFormerMode
    from docling.document_converter import DocumentConverter, PdfFormatOption
except Exception:  # pragma: no cover - bootstrap fallback
    DocumentConverter = None
    DocumentStream = None
    InputFormat = None
    PdfPipelineOptions = None
    PdfFormatOption = None
    TableFormerMode = None


DOCLING_BATCH_SIZE_BY_PROFILE = {
    ParseProfile.fast_text: 12,
    ParseProfile.standard_manual: 6,
    ParseProfile.deep_manual: 1,
}

DOCLING_DEVICE = os.getenv("DOCLING_DEVICE", "cuda")
DOCLING_REQUIRE_GPU = os.getenv(
    "DOCLING_REQUIRE_GPU",
    "true" if os.getenv("APP_ENV", "local").strip().lower() in {"prod", "production"} else "false",
).lower() not in {"0", "false", "no"}
DOCLING_ALLOW_FALLBACK = os.getenv("DOCLING_ALLOW_FALLBACK", "false").lower() not in {"0", "false", "no"}
DOCLING_ARTIFACTS_PATH = os.getenv("DOCLING_ARTIFACTS_PATH", "/models/docling").strip()
DOCLING_NUM_THREADS = int(os.getenv("DOCLING_NUM_THREADS", "4"))
DOCLING_LAYOUT_BATCH_SIZE = int(os.getenv("DOCLING_LAYOUT_BATCH_SIZE", "1"))
DOCLING_TABLE_BATCH_SIZE = int(os.getenv("DOCLING_TABLE_BATCH_SIZE", "1"))
DOCLING_OCR_BATCH_SIZE = int(os.getenv("DOCLING_OCR_BATCH_SIZE", "1"))
DOCLING_ENABLE_OCR = os.getenv("DOCLING_ENABLE_OCR", "false").lower() not in {"0", "false", "no"}
DOCLING_FORCE_FULL_PAGE_OCR = os.getenv("DOCLING_FORCE_FULL_PAGE_OCR", "false").lower() not in {"0", "false", "no"}
DOCLING_ENABLE_TABLE_STRUCTURE = os.getenv("DOCLING_ENABLE_TABLE_STRUCTURE", "true").lower() not in {"0", "false", "no"}
DOCLING_TABLEFORMER_MODE = os.getenv("DOCLING_TABLEFORMER_MODE", "accurate").lower()


class DoclingGpuRequiredError(RuntimeError):
    """Raised when a production parser would otherwise continue on CPU."""


class DoclingPreflightError(RuntimeError):
    """Raised before parsing when the configured Docling runtime is unusable."""


def validate_docling_runtime(*, require_table_structure: bool = DOCLING_ENABLE_TABLE_STRUCTURE) -> None:
    """Fail before parsing if the required local Docling bundle is unusable."""
    if DOCLING_REQUIRE_GPU and DOCLING_DEVICE.strip().lower() == "cpu":
        raise DoclingGpuRequiredError("Docling GPU is required; refusing a CPU parser configuration")
    if DocumentConverter is None or any(item is None for item in (DocumentStream, InputFormat, PdfPipelineOptions, PdfFormatOption)):
        raise DoclingPreflightError(
            "Docling runtime is unavailable; load the managed runtime or explicitly set DOCLING_ALLOW_FALLBACK=true."
        )
    root = Path(DOCLING_ARTIFACTS_PATH)
    required = [
        root / "docling-project--docling-models" / "config.json",
        root / "docling-project--docling-layout-heron" / "config.json",
        root / "docling-project--docling-layout-heron" / "model.safetensors",
    ]
    if require_table_structure:
        required.extend(
            [
                root / "docling-project--docling-models" / "model_artifacts" / "tableformer" / "accurate" / "tm_config.json",
                root / "docling-project--docling-models" / "model_artifacts" / "tableformer" / "accurate" / "tableformer_accurate.safetensors",
            ]
        )
    missing = [str(path.name) for path in required if not path.is_file() or path.stat().st_size <= 0]
    if missing:
        raise DoclingPreflightError(
            "Docling model bundle is missing or incomplete; required artifacts are unavailable: "
            + ", ".join(missing)
            + ". Repair the managed bundle or explicitly set DOCLING_ALLOW_FALLBACK=true."
        )
    try:
        layout_config = json.loads((root / "docling-project--docling-layout-heron" / "config.json").read_text(encoding="utf-8"))
        table_config = json.loads((root / "docling-project--docling-models" / "model_artifacts" / "tableformer" / "accurate" / "tm_config.json").read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise DoclingPreflightError("Docling model configuration is unreadable or invalid JSON; repair the managed bundle.") from exc
    if not isinstance(layout_config, dict) or not layout_config.get("model_type") or not layout_config.get("architectures"):
        raise DoclingPreflightError("Docling layout model configuration is incompatible or incomplete; expected model_type and architectures.")
    if require_table_structure and (not isinstance(table_config, dict) or not table_config.get("model") or not table_config.get("predict")):
        raise DoclingPreflightError("Docling TableFormer configuration is incompatible or incomplete; expected model and predict sections.")


def detect_document_kind(filename: str) -> DocumentKind:
    return DocumentKind.manual


def select_parse_profile(kind: DocumentKind) -> ParseProfile:
    if kind == DocumentKind.brochure:
        return ParseProfile.fast_text
    if kind in {DocumentKind.datasheet, DocumentKind.spec_sheet}:
        return ParseProfile.deep_manual
    return ParseProfile.standard_manual


SPEC_PATTERNS = [
    re.compile(
        r"^(?P<name>[A-Za-z][A-Za-z0-9 /().,%+-]{1,80}?)\s*[:\-]\s*(?P<value>.+?)(?:\s+(?P<unit>V|A|mA|W|kW|mm|cm|m|ms|s|Hz|kHz|MHz|fps|kg|g|N|MPa|deg|C|°C|%))?$",
        flags=re.I,
    ),
    re.compile(
        r"^(?P<name>[A-Za-z][A-Za-z0-9 /().,%+-]{1,80}?)\s{2,}(?P<value>.+?)(?:\s+(?P<unit>V|A|mA|W|kW|mm|cm|m|ms|s|Hz|kHz|MHz|fps|kg|g|N|MPa|deg|C|°C|%))?$",
        flags=re.I,
    ),
]

LOW_INFORMATION_SPEC_PATTERNS = [
    re.compile(r"https?://|www\.", re.IGNORECASE),
    re.compile(r"\bpage\s+\d+\s+of\s+\d+\b", re.IGNORECASE),
    re.compile(r"\b(?:toll free|phone|fax)\b", re.IGNORECASE),
]
PHONE_PATTERN = re.compile(r"(?:\+?\d[\d\-\s()]{6,}\d)")
LOW_SIGNAL_HEADING_PATTERN = re.compile(r"^[^A-Za-z0-9]*$|^[A-Za-z]$|^[A-Za-z0-9]{1,2}$")


def _is_ignorable_block(text: str) -> bool:
    stripped = text.strip().replace("\\_", "_")
    if not stripped:
        return True
    if stripped.startswith("<!--") and stripped.endswith("-->"):
        return True
    return bool(re.fullmatch(r"[A-Za-z0-9_./\\:-]+\.(?:gif|png|jpe?g|svg|webp|bmp)", stripped, flags=re.I))


def _looks_like_heading(text: str) -> bool:
    stripped = text.strip().replace("\\_", "_")
    if not stripped:
        return False
    if LOW_SIGNAL_HEADING_PATTERN.fullmatch(stripped):
        return False
    if len(re.findall(r"[A-Za-z0-9]", stripped)) < 3:
        return False
    if len(stripped) < 120 and stripped == stripped.upper():
        return True
    return bool(re.match(r"^(?:\d+(?:\.\d+)*)\s+[A-Z][^\n]{0,100}$", stripped))


def _extract_table(block: str) -> dict[str, Any] | None:
    lines = [line.strip() for line in block.splitlines() if line.strip()]
    if len(lines) < 2:
        return None
    if any("|" in line for line in lines):
        rows = [[cell.strip() for cell in line.strip("|").split("|")] for line in lines if "|" in line]
    else:
        split_rows = [re.split(r"\s{2,}|\t", line) for line in lines]
        widths = {len([cell for cell in row if cell.strip()]) for row in split_rows}
        if not widths or max(widths) < 2:
            return None
        if len(widths) > 2:
            return None
        rows = [[cell.strip() for cell in row if cell.strip()] for row in split_rows]
    rows = [row for row in rows if len(row) >= 2]
    if len(rows) < 2:
        return None
    return {
        "headers": rows[0],
        "rows": rows[1:],
        "row_count": max(0, len(rows) - 1),
        "column_count": len(rows[0]),
    }


def _extract_spec(text: str) -> tuple[str, str, str | None] | None:
    stripped = text.strip().replace("\\_", "_")
    if "\n" in stripped:
        return None
    for pattern in SPEC_PATTERNS:
        match = pattern.match(stripped)
        if not match:
            continue
        name = match.group("name").strip(" :.-")
        value = match.group("value").strip()
        unit = match.groupdict().get("unit")
        if len(name.split()) > 8 or len(value) > 120:
            continue
        if name.lower() in {"warning", "caution", "note", "notice"}:
            continue
        if any(pattern.search(name) or pattern.search(value) for pattern in LOW_INFORMATION_SPEC_PATTERNS):
            continue
        if PHONE_PATTERN.search(name) or PHONE_PATTERN.search(value):
            continue
        if "/" in name and not re.search(r"\d", name):
            continue
        if re.search(r"\.(?:gif|png|jpe?g|svg|webp|bmp)$", value, flags=re.I):
            continue
        return name, value, unit
    return None


def _classify_block(block: str) -> tuple[NodeType, dict[str, Any]]:
    stripped = block.strip()
    metadata: dict[str, Any] = {}
    if _looks_like_heading(stripped):
        return NodeType.section, {"heading_text": stripped.splitlines()[0][:160]}
    if re.match(r"^(warning|danger)\b", stripped, flags=re.I):
        return NodeType.warning, {"warning_level": "warning"}
    if re.match(r"^caution\b", stripped, flags=re.I):
        return NodeType.caution, {"warning_level": "caution"}
    if re.match(r"^(note|notice)\b", stripped, flags=re.I):
        return NodeType.note, metadata
    if re.match(r"^\d+[\.\)]\s+", stripped):
        step = re.match(r"^(?P<step>\d+)[\.\)]", stripped)
        metadata["procedure_step_number"] = int(step.group("step")) if step else None
        return NodeType.procedure_step, metadata
    table = _extract_table(stripped)
    if table:
        metadata["table_json"] = table
        return NodeType.table, metadata
    spec = _extract_spec(stripped)
    if spec:
        name, value, unit = spec
        metadata.update({"spec_name": name, "spec_value": value, "spec_unit": unit})
        return NodeType.spec, metadata
    return NodeType.paragraph, metadata


def _make_logical_node(
    *,
    document_version_id: str,
    ordinal: int,
    page_num: int,
    text: str,
    current_heading: str | None,
    seed_parts: tuple[Any, ...],
    page_label: str | None = None,
    page_label_source: str = "unknown",
) -> LogicalNode:
    node_type, classified = _classify_block(text)
    heading_text = classified.get("heading_text")
    section_path = [heading_text] if node_type == NodeType.section and heading_text else ([current_heading] if current_heading else [])
    canonical_text = text.strip().replace("\\_", "_")
    if node_type == NodeType.table and classified.get("table_json"):
        table = classified["table_json"]
        header_line = " | ".join(table["headers"])
        row_lines = [" | ".join(row) for row in table["rows"]]
        canonical_text = "\n".join([header_line, *row_lines]).strip()
    elif node_type == NodeType.spec and classified.get("spec_name") and classified.get("spec_value"):
        unit = f" {classified['spec_unit']}" if classified.get("spec_unit") else ""
        canonical_text = f"{classified['spec_name']}: {classified['spec_value']}{unit}"
    return LogicalNode(
        id=deterministic_uuid(document_version_id, *seed_parts),
        document_version_id=document_version_id,
        node_type=node_type,
        ordinal=ordinal,
        depth=1 if node_type == NodeType.section else 2,
        heading_text=heading_text,
        section_path_json=section_path,
        page_from=page_num,
        page_to=page_num,
        page_label=page_label,
        page_label_source=page_label_source,
        text_raw=text.strip(),
        text_normalized=canonical_text,
        table_json=classified.get("table_json"),
        warning_level=classified.get("warning_level"),
        procedure_step_number=classified.get("procedure_step_number"),
        spec_name=classified.get("spec_name"),
        spec_value=classified.get("spec_value"),
        spec_unit=classified.get("spec_unit"),
        citability_score=0.9 if canonical_text else 0.1,
        token_count=len(canonical_text.split()),
    )


def _make_table_node(
    *,
    document_version_id: str,
    ordinal: int,
    page_num: int,
    table_json: dict[str, Any],
    current_heading: str | None,
    seed_parts: tuple[Any, ...],
    page_label: str | None = None,
    page_label_source: str = "unknown",
) -> LogicalNode:
    headers = [str(header).strip() for header in table_json.get("headers", [])]
    rows = [[str(cell).strip() for cell in row] for row in table_json.get("rows", [])]
    lines = [" | ".join(headers), *[" | ".join(row) for row in rows]]
    canonical_text = "\n".join(line for line in lines if line.strip()).strip()
    return LogicalNode(
        id=deterministic_uuid(document_version_id, *seed_parts),
        document_version_id=document_version_id,
        node_type=NodeType.table,
        ordinal=ordinal,
        depth=2,
        heading_text=None,
        section_path_json=[current_heading] if current_heading else [],
        page_from=page_num,
        page_to=page_num,
        page_label=page_label,
        page_label_source=page_label_source,
        text_raw=canonical_text,
        text_normalized=canonical_text,
        table_json=table_json,
        citability_score=0.95 if canonical_text else 0.1,
        token_count=len(canonical_text.split()),
    )


def _docling_page_batches(page_count: int, batch_size: int) -> list[tuple[int, int]]:
    if page_count <= 0:
        return []
    return [(start, min(page_count, start + batch_size - 1)) for start in range(1, page_count + 1, batch_size)]


def _resolved_page_no(raw_page_no: int, *, batch_start: int, batch_end: int) -> int:
    batch_size = batch_end - batch_start + 1
    if batch_start > 1 and 1 <= raw_page_no <= batch_size:
        return batch_start + raw_page_no - 1
    return raw_page_no


def _normalize_for_page_match(text: str) -> str:
    return re.sub(r"\s+", " ", text.replace("\\_", "_").strip().lower())


def _compact_for_page_match(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", text.lower())


def _page_texts_for_range(data: bytes, *, batch_start: int, batch_end: int) -> dict[int, str]:
    pdf = fitz.open(stream=data, filetype="pdf")
    try:
        return {
            page_num: pdf.load_page(page_num - 1).get_text("text")
            for page_num in range(batch_start, batch_end + 1)
        }
    finally:
        pdf.close()


def _page_words_for_range(data: bytes, *, batch_start: int, batch_end: int) -> tuple[dict[int, list[tuple[Any, ...]]], dict[int, float]]:
    pdf = fitz.open(stream=data, filetype="pdf")
    try:
        words_by_page: dict[int, list[tuple[Any, ...]]] = {}
        heights_by_page: dict[int, float] = {}
        for page_num in range(batch_start, batch_end + 1):
            page = pdf.load_page(page_num - 1)
            words_by_page[page_num] = page.get_text("words")
            heights_by_page[page_num] = float(page.rect.height)
        return words_by_page, heights_by_page
    finally:
        pdf.close()


def _match_block_page(text: str, page_texts: dict[int, str]) -> int | None:
    normalized_block = _normalize_for_page_match(text)
    if not normalized_block:
        return None
    normalized_pages = {page_num: _normalize_for_page_match(page_text) for page_num, page_text in page_texts.items()}
    direct_matches = [page_num for page_num, page_text in normalized_pages.items() if normalized_block in page_text]
    if len(direct_matches) == 1:
        return direct_matches[0]

    compact_block = _compact_for_page_match(normalized_block)
    if len(compact_block) < 24:
        return None
    compact_snippet = compact_block[: min(len(compact_block), 240)]
    compact_pages = {
        page_num: _compact_for_page_match(page_text)
        for page_num, page_text in normalized_pages.items()
    }
    compact_matches = [page_num for page_num, page_text in compact_pages.items() if compact_snippet in page_text]
    if len(compact_matches) == 1:
        return compact_matches[0]
    return None


def _docling_text_blocks(
    exported: dict[str, Any],
    *,
    batch_start: int,
    batch_end: int,
    page_texts: dict[int, str] | None = None,
    excluded_refs: set[str] | None = None,
) -> list[tuple[int, str]]:
    blocks: list[tuple[int, str]] = []
    for index, item in enumerate(exported.get("texts", [])):
        if excluded_refs and f"#/texts/{index}" in excluded_refs:
            continue
        text = str(item.get("text") or item.get("orig") or "").strip()
        if _is_ignorable_block(text):
            continue
        prov = item.get("prov") or []
        page_no = batch_start
        if prov:
            raw_page_no = int(prov[0].get("page_no") or batch_start)
            page_no = _resolved_page_no(raw_page_no, batch_start=batch_start, batch_end=batch_end)
        normalized_text = text.replace("\\_", "_")
        matched_page_no = _match_block_page(normalized_text, page_texts or {}) if page_texts else None
        if matched_page_no is not None:
            page_no = matched_page_no
        blocks.append((page_no, normalized_text))
    return blocks


def _docling_table_child_refs(exported: dict[str, Any]) -> set[str]:
    refs: set[str] = set()
    for table in exported.get("tables", []) or []:
        if not isinstance(table, dict):
            continue
        for item in table.get("children", []) or []:
            if isinstance(item, dict) and isinstance(item.get("$ref"), str):
                refs.add(item["$ref"])
    return refs


def _docling_table_json(table: dict[str, Any]) -> dict[str, Any] | None:
    data = table.get("data") or {}
    if not isinstance(data, dict):
        return None
    cells = [cell for cell in data.get("table_cells", []) or [] if isinstance(cell, dict)]
    if not cells:
        return None
    row_count = int(data.get("num_rows") or (max(int(cell.get("end_row_offset_idx") or 0) for cell in cells) if cells else 0))
    column_count = int(data.get("num_cols") or (max(int(cell.get("end_col_offset_idx") or 0) for cell in cells) if cells else 0))
    if row_count <= 0 or column_count <= 0:
        return None

    grid = [["" for _ in range(column_count)] for _ in range(row_count)]
    normalized_cells: list[dict[str, Any]] = []
    for cell in cells:
        text = str(cell.get("text") or "").strip().replace("\\_", "_")
        start_row = int(cell.get("start_row_offset_idx") or 0)
        start_col = int(cell.get("start_col_offset_idx") or 0)
        end_row = int(cell.get("end_row_offset_idx") or start_row + 1)
        end_col = int(cell.get("end_col_offset_idx") or start_col + 1)
        if 0 <= start_row < row_count and 0 <= start_col < column_count:
            grid[start_row][start_col] = text
        normalized_cells.append(
            {
                "row": start_row,
                "column": start_col,
                "row_span": max(1, end_row - start_row),
                "col_span": max(1, end_col - start_col),
                "text": text,
                "column_header": bool(cell.get("column_header")),
                "row_header": bool(cell.get("row_header")),
            }
        )

    headers = grid[0] if grid else []
    rows = grid[1:] if len(grid) > 1 else []
    return {
        "headers": headers,
        "rows": rows,
        "row_count": max(0, row_count - 1),
        "column_count": column_count,
        "cells": normalized_cells,
    }


def _normalize_label_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.replace("\\_", "_")).strip()


def _normalize_fallback_cell_text(text: str) -> str:
    normalized = _normalize_label_text(text)
    # Keep PDF footnote markers as distinct tokens without changing their
    # meaning.  This applies to any fallback label, not a manual-specific
    # phrase, and leaves the Docling path byte-for-byte compatible.
    return re.sub(r"(?<=[\w)])(\*\s*\d+)", r" \1", normalized)


def _compact_label_text(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", text.lower())


def _table_bbox_top_left(table_json: dict[str, Any], page_height: float) -> tuple[float, float, float, float] | None:
    bbox = table_json.get("bbox")
    if not isinstance(bbox, dict):
        return None
    try:
        left = float(bbox["l"])
        right = float(bbox["r"])
        if str(bbox.get("coord_origin", "")).upper() == "BOTTOMLEFT":
            top = page_height - float(bbox["t"])
            bottom = page_height - float(bbox["b"])
        else:
            top = float(bbox["t"])
            bottom = float(bbox["b"])
    except (KeyError, TypeError, ValueError):
        return None
    if right <= left or bottom <= top:
        return None
    return left, top, right, bottom


def _row_index_for_y(y_center: float, *, top: float, bottom: float, row_count: int) -> int:
    row_height = (bottom - top) / max(row_count, 1)
    return max(0, min(row_count - 1, int(round((y_center - top) / max(row_height, 1e-6)))))


def _enrich_table_row_group_labels(
    table_json: dict[str, Any],
    *,
    page_words: list[tuple[Any, ...]],
    page_height: float,
) -> dict[str, Any]:
    bbox = _table_bbox_top_left(table_json, page_height)
    if not bbox or not page_words:
        return table_json
    left, top, right, bottom = bbox
    table_text = _compact_label_text(
        " ".join(
            [
                *[str(item) for item in table_json.get("headers", []) or []],
                *[
                    str(cell)
                    for row in table_json.get("rows", []) or []
                    for cell in row
                ],
            ]
        )
    )
    row_count = int(table_json.get("row_count") or 0) + 1
    if row_count <= 1:
        return table_json
    row_height = (bottom - top) / max(row_count, 1)
    far_left_boundary = left + min(55.0, (right - left) * 0.14)
    secondary_label_boundary = left + min(150.0, (right - left) * 0.34)

    far_left_by_block: dict[int, list[tuple[Any, ...]]] = {}
    secondary_labels: list[tuple[float, float, int]] = []
    for word in page_words:
        x0, y0, x1, y1, text, block, line, word_no = word[:8]
        if not (left <= float(x0) <= right and top <= float(y0) <= bottom):
            continue
        x0_float = float(x0)
        if x0_float < far_left_boundary:
            far_left_by_block.setdefault(int(block), []).append(word)
        elif x0_float < secondary_label_boundary:
            label_text = _normalize_label_text(str(text))
            if not label_text or not re.search(r"[A-Za-z]", label_text) or re.match(r"^[±+\-]?\(?\d", label_text):
                continue
            y_center = (float(y0) + float(y1)) / 2.0
            secondary_labels.append(
                (
                    float(y0),
                    float(y1),
                    _row_index_for_y(y_center, top=top, bottom=bottom, row_count=row_count),
                )
            )

    inferred: list[dict[str, Any]] = []
    for block_words in far_left_by_block.values():
        block_words = sorted(block_words, key=lambda item: (int(item[6]), int(item[7]), float(item[0])))
        text = _normalize_label_text(" ".join(str(item[4]) for item in block_words))
        compact = _compact_label_text(text)
        if len(compact) < 3 or compact in table_text:
            continue
        y_min = min(float(item[1]) for item in block_words)
        y_max = max(float(item[3]) for item in block_words)
        y_center = (y_min + y_max) / 2.0
        row_label_margin = min(2.0, row_height * 0.25)
        nearby_rows = sorted(
            {
                row
                for label_y_min, label_y_max, row in secondary_labels
                if label_y_min <= y_max + row_label_margin and label_y_max >= y_min - row_label_margin
            }
        )
        if not nearby_rows:
            nearby_rows = [_row_index_for_y(y_center, top=top, bottom=bottom, row_count=row_count)]
        inferred.append(
            {
                "text": text,
                "rows": nearby_rows[:4],
                "source": "pdf_text_layer",
            }
        )
    if not inferred:
        return table_json
    existing = [item for item in table_json.get("pdf_row_group_labels", []) if isinstance(item, dict)]
    return {**table_json, "pdf_row_group_labels": [*existing, *inferred]}


def _docling_table_blocks(
    exported: dict[str, Any],
    *,
    batch_start: int,
    batch_end: int,
    page_words: dict[int, list[tuple[Any, ...]]] | None = None,
    page_heights: dict[int, float] | None = None,
) -> list[tuple[int, dict[str, Any]]]:
    blocks: list[tuple[int, dict[str, Any]]] = []
    for table in exported.get("tables", []) or []:
        if not isinstance(table, dict):
            continue
        table_json = _docling_table_json(table)
        if not table_json:
            continue
        prov = table.get("prov") or []
        page_no = batch_start
        if prov and isinstance(prov[0], dict):
            raw_page_no = int(prov[0].get("page_no") or batch_start)
            page_no = _resolved_page_no(raw_page_no, batch_start=batch_start, batch_end=batch_end)
            if isinstance(prov[0].get("bbox"), dict):
                table_json["bbox"] = prov[0]["bbox"]
        if page_words and page_heights and page_no in page_words and page_no in page_heights:
            table_json = _enrich_table_row_group_labels(
                table_json,
                page_words=page_words[page_no],
                page_height=page_heights[page_no],
            )
        blocks.append((page_no, table_json))
    return blocks


def _merge_docling_artifacts(filename: str, total_pages: int, batches: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "parser": "docling_batched",
        "source_filename": filename,
        "original_page_count": total_pages,
        "batch_count": len(batches),
        "ocr_used": DOCLING_ENABLE_OCR,
        "batches": batches,
    }


def replay_docling_artifact(
    document_version_id: str,
    filename: str,
    data: bytes,
    artifact: dict[str, Any],
    *,
    expected_source_sha256: str | None = None,
    expected_page_count: int | None = None,
    expected_logical_node_count: int | None = None,
) -> ParseResult:
    """Reconstruct parser output from retained Docling batch exports.

    This is deliberately separate from :func:`parse_document`: it performs no
    Docling inference, model loading, network access, or persistence.  The
    retained artifact contains the exported per-batch Docling documents; the
    source PDF is used only to validate page coordinates/labels and to apply
    the same page matching and table-label enrichment used by a live parse.

    ``expected_source_sha256`` and ``expected_page_count`` are optional guards
    for recovery callers.  When omitted, the source and artifact still have to
    agree internally (including a complete, non-overlapping physical page
    manifest).  A replay result records the source digest and replay contract
    in its artifact metadata so downstream code cannot mistake it for a fresh
    parse.
    """
    if not isinstance(artifact, dict):
        raise ValueError("retained Docling artifact must be an object")
    if artifact.get("parser") != "docling_batched":
        raise ValueError("retained artifact is not a Docling batched artifact")
    if not str(document_version_id).strip():
        raise ValueError("document_version_id is required for artifact replay")
    if not isinstance(data, (bytes, bytearray)) or not data:
        raise ValueError("source PDF bytes are required for artifact replay")

    source_sha256 = hashlib.sha256(bytes(data)).hexdigest()
    if expected_source_sha256 and source_sha256 != expected_source_sha256.lower():
        raise ValueError(
            "source PDF SHA-256 does not match the replay guard: "
            f"expected {expected_source_sha256}, got {source_sha256}"
        )

    pdf = fitz.open(stream=bytes(data), filetype="pdf")
    try:
        actual_page_count = pdf.page_count
        page_labels = _page_labels(pdf)
    finally:
        pdf.close()

    recorded_page_count = artifact.get("original_page_count")
    if not isinstance(recorded_page_count, int) or recorded_page_count <= 0:
        raise ValueError("retained artifact must contain a positive original_page_count")
    if recorded_page_count != actual_page_count:
        raise ValueError(
            "retained artifact page count does not match source PDF: "
            f"artifact={recorded_page_count}, source={actual_page_count}"
        )
    if expected_page_count is not None and actual_page_count != expected_page_count:
        raise ValueError(
            "source PDF page count does not match the replay guard: "
            f"expected {expected_page_count}, got {actual_page_count}"
        )

    batches = artifact.get("batches")
    if not isinstance(batches, list) or not batches:
        raise ValueError("retained artifact must contain non-empty batches")
    recorded_batch_count = artifact.get("batch_count")
    if recorded_batch_count is not None and recorded_batch_count != len(batches):
        raise ValueError(
            "retained artifact batch count does not match its batch manifest: "
            f"recorded={recorded_batch_count}, actual={len(batches)}"
        )
    recorded_filename = artifact.get("source_filename")
    if recorded_filename and Path(str(recorded_filename)).name != Path(str(filename)).name:
        raise ValueError(
            "retained artifact source filename does not match replay filename: "
            f"artifact={recorded_filename}, source={filename}"
        )
    coordinate_contract = artifact.get("page_coordinate_contract")
    if coordinate_contract is not None and coordinate_contract != "physical_1_based":
        raise ValueError("retained artifact does not use the physical_1_based page contract")
    validated_batches: list[tuple[int, int, dict[str, Any]]] = []
    seen_pages: set[int] = set()
    for index, batch in enumerate(batches):
        if not isinstance(batch, dict) or not isinstance(batch.get("page_range"), list) or len(batch["page_range"]) != 2:
            raise ValueError(f"retained artifact batch {index} has no valid page_range")
        try:
            batch_start, batch_end = (int(batch["page_range"][0]), int(batch["page_range"][1]))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"retained artifact batch {index} has non-integer page_range") from exc
        if batch_start < 1 or batch_end < batch_start or batch_end > actual_page_count:
            raise ValueError(f"retained artifact batch {index} page_range is outside the source PDF")
        overlap = seen_pages.intersection(range(batch_start, batch_end + 1))
        if overlap:
            raise ValueError(f"retained artifact batches overlap physical pages: {sorted(overlap)[:3]}")
        exported = batch.get("document")
        if not isinstance(exported, dict):
            raise ValueError(f"retained artifact batch {index} has no exported document")
        seen_pages.update(range(batch_start, batch_end + 1))
        validated_batches.append((batch_start, batch_end, exported))

    expected_pages = set(range(1, actual_page_count + 1))
    if seen_pages != expected_pages:
        missing = sorted(expected_pages - seen_pages)
        raise ValueError(f"retained artifact batch manifest is incomplete; missing pages {missing[:5]}")
    if [start for start, _, _ in validated_batches] != sorted(start for start, _, _ in validated_batches):
        raise ValueError("retained artifact batches are not in physical page order")

    logical_nodes: list[LogicalNode] = []
    current_heading = "Document"
    for batch_start, batch_end, exported in validated_batches:
        page_texts = _page_texts_for_range(bytes(data), batch_start=batch_start, batch_end=batch_end)
        page_words, page_heights = _page_words_for_range(bytes(data), batch_start=batch_start, batch_end=batch_end)
        table_child_refs = _docling_table_child_refs(exported)
        for page_num, table_json in _docling_table_blocks(
            exported,
            batch_start=batch_start,
            batch_end=batch_end,
            page_words=page_words,
            page_heights=page_heights,
        ):
            ordinal = len(logical_nodes) + 1
            logical_nodes.append(
                _make_table_node(
                    document_version_id=str(document_version_id),
                    ordinal=ordinal,
                    page_num=page_num,
                    table_json=table_json,
                    current_heading=current_heading,
                    seed_parts=(page_num, ordinal, "docling-table", table_json.get("row_count"), table_json.get("column_count")),
                    page_label=page_labels.get(page_num, (None, "unknown"))[0],
                    page_label_source=page_labels.get(page_num, (None, "unknown"))[1],
                )
            )
        for page_num, block_text in _docling_text_blocks(
            exported,
            batch_start=batch_start,
            batch_end=batch_end,
            page_texts=page_texts,
            excluded_refs=table_child_refs,
        ):
            ordinal = len(logical_nodes) + 1
            node = _make_logical_node(
                document_version_id=str(document_version_id),
                ordinal=ordinal,
                page_num=page_num,
                text=block_text,
                current_heading=current_heading,
                seed_parts=(page_num, ordinal, block_text[:80]),
                page_label=page_labels.get(page_num, (None, "unknown"))[0],
                page_label_source=page_labels.get(page_num, (None, "unknown"))[1],
            )
            if node.node_type == NodeType.section and node.heading_text:
                current_heading = node.heading_text
            logical_nodes.append(node)

    if expected_logical_node_count is not None and len(logical_nodes) != expected_logical_node_count:
        raise ValueError(
            "retained artifact replay logical-node count does not match the replay guard: "
            f"expected {expected_logical_node_count}, got {len(logical_nodes)}"
        )

    replay_artifact = {
        **artifact,
        "replay": {
            "mode": "retained_docling_artifact",
            "source_sha256": source_sha256,
            "artifact_input_sha256": hashlib.sha256(
                json.dumps(artifact, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
            ).hexdigest(),
            "source_page_count": actual_page_count,
            "batch_manifest_validated": True,
            "logical_node_count_validated": expected_logical_node_count is not None,
            "inference_performed": False,
        },
    }
    return ParseResult(
        profile=select_parse_profile(detect_document_kind(filename)),
        page_count=actual_page_count,
        docling_artifact=replay_artifact,
        logical_nodes=logical_nodes,
        parse_warnings=[],
        quality_score=0.85 if logical_nodes else 0.2,
    )


def _docling_pipeline_options(profile: ParseProfile, *, device: str) -> PdfPipelineOptions:
    pipeline_options = PdfPipelineOptions()
    pipeline_options.do_ocr = DOCLING_ENABLE_OCR
    pipeline_options.ocr_options.force_full_page_ocr = DOCLING_FORCE_FULL_PAGE_OCR
    pipeline_options.do_table_structure = DOCLING_ENABLE_TABLE_STRUCTURE and profile != ParseProfile.fast_text
    if pipeline_options.do_table_structure and TableFormerMode is not None:
        pipeline_options.table_structure_options.do_cell_matching = True
        pipeline_options.table_structure_options.mode = TableFormerMode.ACCURATE if DOCLING_TABLEFORMER_MODE == "accurate" else TableFormerMode.FAST
    pipeline_options.generate_page_images = False
    pipeline_options.generate_picture_images = False
    pipeline_options.generate_table_images = False
    pipeline_options.force_backend_text = not DOCLING_ENABLE_OCR
    pipeline_options.layout_batch_size = DOCLING_LAYOUT_BATCH_SIZE
    pipeline_options.table_batch_size = DOCLING_TABLE_BATCH_SIZE
    pipeline_options.ocr_batch_size = DOCLING_OCR_BATCH_SIZE
    pipeline_options.accelerator_options.device = device
    pipeline_options.accelerator_options.num_threads = DOCLING_NUM_THREADS
    return pipeline_options


def _is_cuda_oom_error(exc: Exception) -> bool:
    message = str(exc).lower()
    return "cuda" in message and "out of memory" in message


def _page_labels(pdf: Any) -> dict[int, tuple[str, str]]:
    """Return physical-page keyed labels without guessing printed numbering.

    PyMuPDF versions differ: some expose ``get_page_label`` while others only
    expose page-label rules.  The safe fallback is the physical one-based page
    number, explicitly marked as such; it is never presented as a printed
    label.
    """
    labels: dict[int, tuple[str, str]] = {}
    getter = getattr(pdf, "get_page_label", None)
    for index in range(getattr(pdf, "page_count", 0)):
        label: str | None = None
        if callable(getter):
            try:
                candidate = getter(index)
                if candidate not in (None, ""):
                    label = str(candidate)
            except (AttributeError, RuntimeError, TypeError, ValueError):
                label = None
        labels[index + 1] = (label or str(index + 1), "pdf_page_label" if label else "physical_fallback")
    return labels


def _fallback_parse(document_version_id: str, data: bytes) -> ParseResult:
    document_version_id = str(document_version_id)
    pdf = fitz.open(stream=data, filetype="pdf")
    page_labels = _page_labels(pdf)
    logical_nodes: list[LogicalNode] = []
    total_chars = 0
    current_heading: str | None = None
    for page_index in range(pdf.page_count):
        page = pdf.load_page(page_index)
        text = page.get_text("text")
        total_chars += len(text.strip())
        blocks = [block.strip() for block in re.split(r"\n\s*\n", text) if block.strip()]
        for block_index, block in enumerate(blocks):
            logical_nodes.append(
                _make_logical_node(
                    document_version_id=document_version_id,
                    ordinal=len(logical_nodes) + 1,
                    page_num=page_index + 1,
                    text=block,
                    current_heading=current_heading,
                    seed_parts=(page_index + 1, block_index, block[:80]),
                    page_label=page_labels.get(page_index + 1, (None, "unknown"))[0],
                    page_label_source=page_labels.get(page_index + 1, (None, "unknown"))[1],
                )
            )
            if logical_nodes[-1].node_type == NodeType.section and logical_nodes[-1].heading_text:
                current_heading = logical_nodes[-1].heading_text
        # Some selectable PDFs contain table geometry in the text layer but
        # have no Docling model available.  Preserve those tables as structured
        # nodes instead of forcing retrieval to depend on a broad paragraph.
        for table_index, table_json in enumerate(_fallback_layout_tables(page)):
            logical_nodes.append(
                _make_table_node(
                    document_version_id=document_version_id,
                    ordinal=len(logical_nodes) + 1,
                    page_num=page_index + 1,
                    table_json=table_json,
                    current_heading=current_heading,
                    seed_parts=(page_index + 1, "pymupdf-layout-table", table_index, table_json.get("row_count"), table_json.get("column_count")),
                    page_label=page_labels.get(page_index + 1, (None, "unknown"))[0],
                    page_label_source=page_labels.get(page_index + 1, (None, "unknown"))[1],
                )
            )
    quality_score = min(1.0, 0.2 + (total_chars / max(pdf.page_count, 1)) / 2000.0)
    return ParseResult(
        profile=ParseProfile.standard_manual,
        page_count=pdf.page_count,
        docling_artifact={
            "parser": "pymupdf_fallback",
            "pages": pdf.page_count,
            "page_coordinate_contract": "physical_1_based",
            "page_label_sources": sorted({source for _, source in page_labels.values()}),
        },
        logical_nodes=logical_nodes,
        parse_warnings=["Docling unavailable; used PyMuPDF fallback parser."],
        quality_score=quality_score,
    )


def _fallback_layout_tables(page: fitz.Page) -> list[dict[str, Any]]:
    """Recover tables from selectable text using PyMuPDF's table detector.

    The fallback must be conservative: it may preserve cells that the PDF
    text layer exposes, but it must never invent labels, values, or table
    boundaries from a filename or a manual-specific phrase.  Docling remains
    the production parser whenever it is available; this branch is only the
    documented degraded-mode path.
    """
    try:
        detected = page.find_tables().tables
    except (AttributeError, RuntimeError, ValueError):
        return []

    tables: list[dict[str, Any]] = []
    for table in detected:
        try:
            extracted = table.extract()
        except (AttributeError, RuntimeError, ValueError):
            continue
        rows = [
            [_normalize_fallback_cell_text(str(value)) if value is not None else "" for value in row]
            for row in extracted
            if isinstance(row, list)
        ]
        width = max((len(row) for row in rows), default=0)
        if len(rows) < 2 or width < 2:
            continue
        rows = [row + [""] * (width - len(row)) for row in rows]
        non_empty = sum(bool(value) for row in rows for value in row)
        # find_tables can mistake image annotations and sparse diagrams for
        # tables.  Require a minimum occupancy so degraded-mode retrieval does
        # not publish mostly-empty fabricated grids as table evidence.
        occupancy = non_empty / max(len(rows) * width, 1)
        if non_empty < 8 or occupancy < 0.15:
            continue

        headers = rows[0]
        first_row_data_columns = [index for index, value in enumerate(headers) if value]
        data_start = min(first_row_data_columns[1:], default=1) if first_row_data_columns else 1
        cells: list[dict[str, Any]] = []
        for row_index, row in enumerate(rows):
            for column, text in enumerate(row):
                if not text:
                    continue
                cells.append(
                    {
                        "row": row_index,
                        "column": column,
                        "row_span": 1,
                        "col_span": 1,
                        "text": text,
                        "column_header": row_index == 0,
                        "row_header": row_index > 0 and column < data_start,
                    }
                )
        table_json: dict[str, Any] = {
            "headers": headers,
            "rows": rows[1:],
            "cells": cells,
            "row_count": len(rows) - 1,
            "column_count": width,
            "provenance": {"detector": "pymupdf_find_tables", "text_layer": True},
        }
        try:
            table_json["bbox"] = {
                "l": float(table.bbox[0]),
                "t": float(table.bbox[1]),
                "r": float(table.bbox[2]),
                "b": float(table.bbox[3]),
                "coord_origin": "TOPLEFT",
            }
        except (AttributeError, IndexError, TypeError, ValueError):
            pass
        tables.append(table_json)
    return tables


def parse_document(document_version_id: str, filename: str, data: bytes) -> ParseResult:
    document_version_id = str(document_version_id)
    kind = detect_document_kind(filename)
    profile = select_parse_profile(kind)
    try:
        validate_docling_runtime(require_table_structure=DOCLING_ENABLE_TABLE_STRUCTURE and profile != ParseProfile.fast_text)
    except (DoclingGpuRequiredError, DoclingPreflightError) as exc:
        if not DOCLING_ALLOW_FALLBACK:
            raise
        result = _fallback_parse(document_version_id, data)
        return result.model_copy(
            update={
                "profile": profile,
                "parse_warnings": [f"Explicit fallback mode enabled: {exc}", *result.parse_warnings],
            }
        )

    try:
        pdf = fitz.open(stream=data, filetype="pdf")
        total_pages = pdf.page_count
        page_labels = _page_labels(pdf)
        pdf.close()
        batch_size = DOCLING_BATCH_SIZE_BY_PROFILE[profile]
        page_batches = _docling_page_batches(total_pages, batch_size)
        parse_warnings: list[str] = []
        for device in (DOCLING_DEVICE,):
            try:
                converter = DocumentConverter(
                    format_options={
                        InputFormat.PDF: PdfFormatOption(pipeline_options=_docling_pipeline_options(profile, device=device)),
                    }
                )
                logical_nodes: list[LogicalNode] = []
                current_heading = "Document"
                artifacts: list[dict[str, Any]] = []
                ordinal = 0
                for batch_start, batch_end in page_batches:
                    source = DocumentStream(name=filename, stream=BytesIO(data))
                    converted = converter.convert(source=source, page_range=(batch_start, batch_end))
                    exported = converted.document.export_to_dict()
                    page_texts = _page_texts_for_range(data, batch_start=batch_start, batch_end=batch_end)
                    page_words, page_heights = _page_words_for_range(data, batch_start=batch_start, batch_end=batch_end)
                    artifacts.append({"page_range": [batch_start, batch_end], "document": json.loads(json.dumps(exported))})
                    table_child_refs = _docling_table_child_refs(exported)
                    for page_num, table_json in _docling_table_blocks(
                        exported,
                        batch_start=batch_start,
                        batch_end=batch_end,
                        page_words=page_words,
                        page_heights=page_heights,
                    ):
                        ordinal += 1
                        logical_nodes.append(
                            _make_table_node(
                                document_version_id=document_version_id,
                                ordinal=ordinal,
                                page_num=page_num,
                                table_json=table_json,
                                current_heading=current_heading,
                                seed_parts=(page_num, ordinal, "docling-table", table_json.get("row_count"), table_json.get("column_count")),
                                page_label=page_labels.get(page_num, (None, "unknown"))[0],
                                page_label_source=page_labels.get(page_num, (None, "unknown"))[1],
                            )
                        )
                    for page_num, block_text in _docling_text_blocks(
                        exported,
                        batch_start=batch_start,
                        batch_end=batch_end,
                        page_texts=page_texts,
                        excluded_refs=table_child_refs,
                    ):
                        ordinal += 1
                        node = _make_logical_node(
                            document_version_id=document_version_id,
                            ordinal=ordinal,
                            page_num=page_num,
                            text=block_text,
                            current_heading=current_heading,
                            seed_parts=(page_num, ordinal, block_text[:80]),
                            page_label=page_labels.get(page_num, (None, "unknown"))[0],
                            page_label_source=page_labels.get(page_num, (None, "unknown"))[1],
                        )
                        if node.node_type == NodeType.section and node.heading_text:
                            current_heading = node.heading_text
                        logical_nodes.append(node)
                return ParseResult(
                    profile=profile,
                    page_count=total_pages,
                    docling_artifact={
                        **_merge_docling_artifacts(filename, total_pages, artifacts),
                        "page_coordinate_contract": "physical_1_based",
                        "page_label_sources": sorted({source for _, source in page_labels.values()}),
                    },
                    logical_nodes=logical_nodes,
                    parse_warnings=parse_warnings,
                    quality_score=0.85 if logical_nodes else 0.2,
                )
            except Exception as exc:
                raise
    except Exception as exc:  # pragma: no cover - integration path
        if DOCLING_REQUIRE_GPU:
            if isinstance(exc, DoclingGpuRequiredError):
                raise
            raise DoclingGpuRequiredError(
                "Docling GPU parsing failed; refusing CPU fallback in GPU-required mode"
            ) from exc
        if not DOCLING_ALLOW_FALLBACK:
            if isinstance(exc, DoclingPreflightError):
                raise
            raise DoclingPreflightError(
                "Docling parsing failed; refusing implicit PyMuPDF fallback. "
                "Repair the Docling runtime or explicitly set DOCLING_ALLOW_FALLBACK=true."
            ) from exc
        fallback = _fallback_parse(document_version_id, data)
        return fallback.model_copy(
            update={
                "profile": profile,
                "parse_warnings": [f"Explicit fallback mode enabled after Docling parse failure: {exc}", *fallback.parse_warnings],
            }
        )
