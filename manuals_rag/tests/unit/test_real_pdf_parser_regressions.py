"""Read-only regression audit against real PDF artifacts.

These tests deliberately do not ingest, write, call a service, or invoke a
model.  The corpus root is discovered from ``RAG_REAL_PDF_ROOT`` or from the
adjacent source checkout used by this workstation.  Parser-specific checks
skip cleanly when the parser runtime is not installed; the Poppler checks
still verify the actual source PDFs and their literal values.
"""

from __future__ import annotations

import os
from pathlib import Path
import re
import shutil
import subprocess

import pytest


REPO_ROOT = Path(__file__).resolve().parents[3]
APP_ROOT = REPO_ROOT / "manuals_rag"
FIXTURE_PDF = APP_ROOT / "tests" / "fixtures" / "CA-EN100U_Datasheet.pdf"


def _corpus_root() -> Path:
    configured = os.environ.get("RAG_REAL_PDF_ROOT")
    candidates = [
        Path(configured) if configured else None,
        REPO_ROOT.parent / "Document_Pipeline_V2" / "Technical_Documents" / "Keyence",
        REPO_ROOT / "Technical_Documents" / "Keyence",
    ]
    for candidate in candidates:
        if candidate and candidate.is_dir() and any(candidate.glob("*.pdf")):
            return candidate
    pytest.skip("real-PDF corpus not available; set RAG_REAL_PDF_ROOT")


def _run(command: list[str], *, timeout: int = 30) -> subprocess.CompletedProcess[str]:
    return subprocess.run(command, capture_output=True, text=True, timeout=timeout, check=False)


def _pdfinfo(path: Path) -> str:
    tool = shutil.which("pdfinfo")
    if not tool:
        pytest.skip("Poppler pdfinfo is not installed")
    result = _run([tool, str(path)])
    assert result.returncode == 0, result.stderr
    return result.stdout


def _text(path: Path, *, first_page: int | None = None, last_page: int | None = None) -> str:
    tool = shutil.which("pdftotext")
    if not tool:
        pytest.skip("Poppler pdftotext is not installed")
    command = [tool]
    if first_page is not None:
        command.extend(["-f", str(first_page), "-l", str(last_page or first_page)])
    command.extend(["-layout", str(path), "-"])
    result = _run(command, timeout=90)
    assert result.returncode == 0, result.stderr
    return result.stdout


def _image_listing(path: Path, *, first_page: int | None = None, last_page: int | None = None) -> str:
    tool = shutil.which("pdfimages")
    if not tool:
        pytest.skip("Poppler pdfimages is not installed")
    command = [tool, "-list"]
    if first_page is not None:
        command.extend(["-f", str(first_page), "-l", str(last_page or first_page)])
    command.append(str(path))
    result = _run(command, timeout=90)
    assert result.returncode == 0, result.stderr
    return result.stdout


def _parse_result(path: Path, *, document_id: str = "real-pdf-audit"):
    # Keep the import inside the check so source-only environments can still
    # execute the literal PDF audit without pretending parser coverage ran.
    pytest.importorskip("fitz")
    from manuals_rag_parsers.docling_parser import parse_document

    return parse_document(document_id, path.name, path.read_bytes())


def test_real_pdf_corpus_has_multiple_document_shapes():
    root = _corpus_root()
    pdfs = sorted(root.glob("*.pdf"))
    assert len(pdfs) >= 10
    assert any("Datasheet" in path.name for path in pdfs)
    assert any("UM" in path.name or "Manual" in path.name for path in pdfs)


def test_ca_en100u_actual_values_and_page_provenance():
    info = _pdfinfo(FIXTURE_PDF)
    content = _text(FIXTURE_PDF)
    assert re.search(r"^Pages:\s+1$", info, re.MULTILINE)
    assert "CA-EN100U" in content
    assert "Encoder relay unit" in content
    assert "KEYENCE AMERICA" in content
    assert "Page 1 of 1" in content


def test_encrypted_real_pdf_remains_extractable_with_empty_user_password():
    info = _pdfinfo(FIXTURE_PDF)
    assert re.search(r"^Encrypted:\s+yes", info, re.MULTILINE)
    content = _text(FIXTURE_PDF)
    # This is a real extraction assertion, not merely a successful open.
    assert "CA-EN100U" in content


def test_diagram_heavy_datasheet_exposes_image_objects_and_text_anchor():
    content = _text(FIXTURE_PDF)
    images = _image_listing(FIXTURE_PDF)
    image_rows = [line for line in images.splitlines()[2:] if line.strip()]
    assert "ca-en100u_dimension_01.gif" in content
    assert image_rows, "diagram-bearing source PDF has no discoverable image objects"


def test_real_manual_contains_wrapped_and_multi_column_source_text():
    root = _corpus_root()
    manual = root / "AS_130681_SR-1000_SR-2000_SR-PN1_CM_D65GB_WW_GB_2122_1.pdf"
    if not manual.exists():
        pytest.skip("wrapped-table manual is not present in the selected corpus")
    content = _text(manual, first_page=1, last_page=2)
    assert "CPU module" in content
    assert "Code Reader" in content
    assert "SR-PN1" in content
    assert "Ethernet cable" in content
    # The source contains a wrapped footnote and a second-page procedure; this
    # prevents a test from passing on a single unstructured title extraction.
    assert "OP-88776" in content and "OP-88779" in content


def test_low_information_scanned_manual_is_detected_as_low_text_high_image():
    root = _corpus_root()
    candidates = [root / "Keyence_XGX_User_Manual.pdf", root / "LuaScriptManual_en.pdf"]
    path = next((candidate for candidate in candidates if candidate.exists()), None)
    if path is None:
        pytest.skip("known low-information PDF is not present in the selected corpus")
    first_page = _text(path, first_page=1)
    images = _image_listing(path, first_page=1)
    image_rows = [line for line in images.splitlines()[2:] if line.strip()]
    assert len(first_page.strip()) < 200
    assert image_rows, "low-information PDF did not expose image content for OCR routing"


def test_fallback_parser_preserves_actual_page_and_identity_values(monkeypatch):
    import manuals_rag_parsers.docling_parser as parser

    monkeypatch.setattr(parser, "DOCLING_ALLOW_FALLBACK", True)
    result = _parse_result(FIXTURE_PDF)
    assert result.page_count == 1
    assert result.logical_nodes
    assert all(node.page_from == node.page_to == 1 for node in result.logical_nodes)
    combined = "\n".join(node.text_normalized for node in result.logical_nodes)
    assert "CA-EN100U" in combined
    assert "Encoder relay unit" in combined


def test_parser_marks_degraded_fallback_when_docling_is_unavailable(monkeypatch):
    pytest.importorskip("fitz")
    import manuals_rag_parsers.docling_parser as parser

    monkeypatch.setattr(parser, "DocumentConverter", None)
    monkeypatch.setattr(parser, "DOCLING_ALLOW_FALLBACK", True)
    result = parser.parse_document("fallback-audit", FIXTURE_PDF.name, FIXTURE_PDF.read_bytes())
    assert result.docling_artifact["parser"] == "pymupdf_fallback"
    assert any("fallback" in warning.casefold() for warning in result.parse_warnings)


def test_parser_fails_closed_without_implicit_fallback(monkeypatch):
    pytest.importorskip("fitz")
    import manuals_rag_parsers.docling_parser as parser

    monkeypatch.setattr(parser, "DocumentConverter", None)
    monkeypatch.setattr(parser, "DOCLING_ALLOW_FALLBACK", False)
    with pytest.raises(parser.DoclingPreflightError, match="explicitly set DOCLING_ALLOW_FALLBACK"):
        parser.parse_document("fail-closed-audit", FIXTURE_PDF.name, FIXTURE_PDF.read_bytes())


def test_docling_preflight_rejects_missing_bundle(monkeypatch, tmp_path):
    import manuals_rag_parsers.docling_parser as parser

    monkeypatch.setattr(parser, "DOCLING_ARTIFACTS_PATH", str(tmp_path / "missing"))
    monkeypatch.setattr(parser, "DocumentConverter", object())
    with pytest.raises(parser.DoclingPreflightError, match="runtime is unavailable|missing or incomplete"):
        parser.validate_docling_runtime()


def test_docling_preflight_rejects_incomplete_or_incompatible_bundle(monkeypatch, tmp_path):
    import json
    import manuals_rag_parsers.docling_parser as parser

    root = tmp_path / "docling"
    layout = root / "docling-project--docling-layout-heron"
    table = root / "docling-project--docling-models" / "model_artifacts" / "tableformer" / "accurate"
    models = root / "docling-project--docling-models"
    layout.mkdir(parents=True)
    table.mkdir(parents=True)
    models.mkdir(exist_ok=True)
    (models / "config.json").write_text("{}", encoding="utf-8")
    (layout / "config.json").write_text(json.dumps({"model_type": "wrong", "architectures": ["wrong"]}), encoding="utf-8")
    (layout / "model.safetensors").write_bytes(b"model")
    (table / "tm_config.json").write_text(json.dumps({"model": {}, "predict": {}}), encoding="utf-8")
    (table / "tableformer_accurate.safetensors").write_bytes(b"model")
    monkeypatch.setattr(parser, "DOCLING_ARTIFACTS_PATH", str(root))
    monkeypatch.setattr(parser, "DocumentConverter", object())
    with pytest.raises(parser.DoclingPreflightError, match="incompatible"):
        parser.validate_docling_runtime()


def test_real_manual_parser_has_table_or_reports_missing_structured_evidence():
    root = _corpus_root()
    manual = root / "AS_130681_SR-1000_SR-2000_SR-PN1_CM_D65GB_WW_GB_2122_1.pdf"
    if not manual.exists():
        pytest.skip("table-bearing manual is not present in the selected corpus")
    result = _parse_result(manual, document_id="table-audit")
    tables = [node for node in result.logical_nodes if node.table_json]
    assert tables, "real table-bearing PDF produced no structured table nodes"
    rendered = "\n".join(
        " | ".join(str(cell) for row in (node.table_json or {}).get("rows", []) for cell in row)
        for node in tables
    )
    assert "SR-PN1" in rendered or "CPU module" in rendered


def test_parser_page_provenance_is_not_defaulted_to_first_page_for_long_manual():
    root = _corpus_root()
    manual = root / "AS_149726_LJ-S8000_UM_L02US_KA_GB_2035_2.pdf"
    if not manual.exists():
        pytest.skip("long manual is not present in the selected corpus")
    result = _parse_result(manual, document_id="provenance-audit")
    pages = {node.page_from for node in result.logical_nodes}
    info = _pdfinfo(manual)
    page_count = int(re.search(r"^Pages:\s+(\d+)$", info, re.MULTILINE).group(1))
    assert page_count >= 100
    assert len(pages) > 1
    assert max(pages) <= page_count
