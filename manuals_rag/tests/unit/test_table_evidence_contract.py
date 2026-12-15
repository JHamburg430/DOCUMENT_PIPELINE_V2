"""Offline DQ-08--DQ-10 checks for real table evidence.

These checks intentionally use the saved, source-reviewed table evidence bank
and the corresponding real PDFs.  They do not invoke the parser, a model, a
database, an index, or ingestion.  This makes the assertions useful even when
the heavyweight PDF runtime is unavailable while still checking values against
the source pages that the evidence contract names.
"""

from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
import re
import shutil
import subprocess

import pytest


REPO_ROOT = Path(__file__).resolve().parents[3]
APP_ROOT = REPO_ROOT / "manuals_rag"
EVIDENCE_BANK = APP_ROOT / "tests" / "fixtures" / "heldout_retrieval_eval_pilot_v4_24.jsonl"
CORPUS_ROOT = REPO_ROOT.parent / "Document_Pipeline_V2" / "Technical_Documents" / "Keyence"


def _compact(value: object) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip().casefold()


def _alnum_tokens(value: object) -> list[str]:
    return re.findall(r"[a-z0-9]+", _compact(value))


def _source_path(filename: str) -> Path:
    candidates = [CORPUS_ROOT / filename, APP_ROOT / "tests" / "fixtures" / filename]
    for path in candidates:
        if path.exists():
            return path
    pytest.skip(f"saved table evidence source is unavailable: {filename}")


def _page_text(path: Path, page: int) -> str:
    tool = shutil.which("pdftotext")
    if tool:
        result = subprocess.run(
            [tool, "-f", str(page), "-l", str(page), "-layout", str(path), "-"],
            capture_output=True,
            text=True,
            timeout=90,
            check=False,
        )
        assert result.returncode == 0, result.stderr
        return result.stdout
    fitz = pytest.importorskip("fitz")
    with fitz.open(path) as document:
        return document[page - 1].get_text("text")


def _table_rows() -> list[dict[str, object]]:
    if not EVIDENCE_BANK.exists():
        pytest.skip("saved table evidence bank is unavailable")
    rows: list[dict[str, object]] = []
    for line_number, line in enumerate(EVIDENCE_BANK.read_text().splitlines(), 1):
        row = json.loads(line)
        metadata = row.get("source_metadata") or {}
        if row.get("chunk_type") == "table_record" or metadata.get("table_flag") is True:
            row["_line_number"] = line_number
            rows.append(row)
    assert rows, "saved evidence bank contains no table records"
    return rows


def test_saved_table_records_have_complete_version_page_and_source_contract():
    rows = _table_rows()
    for row in rows:
        assert row.get("source_document_id")
        assert row.get("document_version_id")
        assert row.get("source_filename")
        assert isinstance(row.get("page_from"), int) and row["page_from"] >= 1
        assert isinstance(row.get("page_to", row["page_from"]), int)
        assert row["page_to"] >= row["page_from"]
        assert row.get("expected_terms")
        assert row.get("expected_snippet")
        metadata = row.get("source_metadata") or {}
        assert metadata.get("table_flag") is True
        assert metadata.get("corpus_id") == "manuals_vendor_keyence"
        assert metadata.get("tenant_id") == "local-tenant"


def test_table_values_are_present_on_the_declared_source_pages():
    rows = _table_rows()
    checked = 0
    for row in rows:
        path = _source_path(str(row["source_filename"]))
        page = int(row["page_from"])
        source = _compact(_page_text(path, page))
        source_tokens = set(_alnum_tokens(source))
        # Slash-separated values and PDF line wrapping are normalized into
        # tokens, but values are never accepted from a neighboring page.
        expected_tokens = _alnum_tokens(row["expected_terms"])
        missing = [token for token in expected_tokens if token not in source_tokens]
        assert not missing, (
            f"line {row['_line_number']} has values absent from {path.name} page {page}: {missing}"
        )
        checked += 1
    assert checked >= 10


def test_multiple_tables_are_page_scoped_and_not_collapsed_into_one_record():
    rows = _table_rows()
    by_source_page: dict[tuple[str, int], list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        by_source_page[(str(row["source_filename"]), int(row["page_from"]))].append(row)

    repeated = [group for group in by_source_page.values() if len(group) >= 2]
    assert repeated, "saved table evidence has no multiple-record source page"
    for group in repeated:
        assert len({str(row["case_id"]) for row in group}) == len(group)
        assert len({str(row["expected_snippet"]) for row in group}) == len(group)
        assert len({str(row["source_document_id"]) for row in group}) == 1
        assert len({str(row["document_version_id"]) for row in group}) == 1


def test_units_wrapped_compound_values_and_footnote_markers_remain_source_grounded():
    rows = _table_rows()
    unit_rows = [
        row
        for row in rows
        if re.search(r"\b(?:msec|ms|vdc|vac|ma|mm|hz|mpa)\b", str(row["expected_snippet"]), re.I)
    ]
    wrapped_or_compound = [
        row
        for row in rows
        if len(str(row["expected_snippet"])) >= 140 or "/" in str(row["expected_snippet"])
    ]
    footnote_rows = [row for row in rows if "*" in str(row["expected_snippet"])]

    assert len(unit_rows) >= 6
    assert len(wrapped_or_compound) >= 4
    assert footnote_rows, "saved table evidence has no footnote-bearing regression"

    for row in [*unit_rows, *wrapped_or_compound, *footnote_rows]:
        path = _source_path(str(row["source_filename"]))
        source = _compact(_page_text(path, int(row["page_from"])))
        expected = _alnum_tokens(row["expected_terms"])
        assert all(token in set(_alnum_tokens(source)) for token in expected)


def test_table_provenance_never_uses_a_page_outside_the_declared_range():
    rows = _table_rows()
    for row in rows:
        path = _source_path(str(row["source_filename"]))
        info = subprocess.run(
            ["pdfinfo", str(path)], capture_output=True, text=True, timeout=90, check=False
        ) if shutil.which("pdfinfo") else None
        if info is not None:
            assert info.returncode == 0, info.stderr
            match = re.search(r"^Pages:\s+(\d+)$", info.stdout, re.MULTILINE)
            assert match
            assert 1 <= int(row["page_from"]) <= int(row["page_to"]) <= int(match.group(1))
        else:
            assert int(row["page_from"]) >= 1
