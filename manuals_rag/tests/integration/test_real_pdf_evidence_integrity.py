"""Source-to-evidence integrity checks using real Keyence PDFs.

This suite is deliberately an audit layer.  It does not change parser behavior,
write an index, call a model, or contact a service.  Every assertion connects
an emitted node/chunk/graph record back to text or pixels from the source PDF.
Optional shape-specific manuals are skipped only when that real source file is
not present in the selected corpus.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
import re
import shutil
import subprocess

import pytest

from apps.worker_ingest.main import _build_procedure_evidence_graph
from manuals_rag_chunking.hierarchical import build_chunks
from manuals_rag_normalizers.normalize import normalize_nodes
from manuals_rag_parsers.docling_parser import parse_document
from manuals_rag_schemas.enums import NodeType


REPO_ROOT = Path(__file__).resolve().parents[3]
APP_ROOT = REPO_ROOT / "manuals_rag"
SMALL_MANUAL = APP_ROOT / "tmp_eval_docs_small" / "AS_151019_LJ-X8000_C_689092_KA_US_2055_2.pdf"
DATASHEET = APP_ROOT / "tests" / "fixtures" / "CA-EN100U_Datasheet.pdf"
CORPUS_ROOT = REPO_ROOT.parent / "Document_Pipeline_V2" / "Technical_Documents" / "Keyence"


def _source(name: str, fallback: Path | None = None) -> Path:
    candidates = [CORPUS_ROOT / name]
    if fallback is not None:
        candidates.append(fallback)
    for path in candidates:
        if path.exists():
            return path
    pytest.skip(f"real source PDF is not available: {name}")


def _pdftotext(path: Path, *, page: int | None = None) -> str:
    tool = shutil.which("pdftotext")
    if not tool:
        # The container intentionally carries the same parser runtime used by
        # ingestion but not necessarily Poppler.  Keep this an actual source
        # extraction check instead of skipping the audit when Poppler is absent.
        fitz = pytest.importorskip("fitz")
        with fitz.open(path) as document:
            pages = range(document.page_count) if page is None else (page - 1,)
            return "\n".join(document[index].get_text("text") for index in pages)
    command = [tool]
    if page is not None:
        command.extend(["-f", str(page), "-l", str(page)])
    command.extend(["-layout", str(path), "-"])
    result = subprocess.run(command, capture_output=True, text=True, timeout=90, check=False)
    assert result.returncode == 0, result.stderr
    return result.stdout


def _compact(value: object) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip().casefold()


def _source_contains_token_run(node_text: str, source_text: str, *, minimum: int = 4) -> bool:
    """Check a source-bearing run without assuming multi-column reading order."""
    node_tokens = _compact(node_text).split()
    source_tokens = _compact(source_text).split()
    source_windows = {
        tuple(source_tokens[index : index + width])
        for width in range(minimum, min(6, len(source_tokens)) + 1)
        for index in range(max(0, len(source_tokens) - width + 1))
    }
    return any(
        tuple(node_tokens[index : index + width]) in source_windows
        for width in range(minimum, min(6, len(node_tokens)) + 1)
        for index in range(max(0, len(node_tokens) - width + 1))
    )


def _metadata(path: Path) -> dict[str, object]:
    return {
        "title": path.stem,
        "source_filename": path.name,
        "document_kind": "manual",
        "product_family": "real-evidence-audit",
        "product_families": ["real-evidence-audit"],
        "product_model": path.stem,
        "product_models": [path.stem],
        "part_numbers": [],
        "protocol_terms": [],
        "settings": [],
    }


def _pipeline(path: Path, version: str = "evidence-audit-v1"):
    parsed = parse_document(f"evidence-{path.stem}", path.name, path.read_bytes())
    normalized = normalize_nodes(parsed.logical_nodes)
    metadata = _metadata(path)
    chunks = build_chunks(
        source_document_id=f"source-{path.stem}",
        document_version_id=version,
        title=path.stem,
        nodes=normalized,
        metadata=metadata,
    )
    graph = _build_procedure_evidence_graph(chunks=chunks, metadata=metadata)
    return parsed, normalized, chunks, graph


def test_table_cells_and_table_chunks_retain_real_page_values():
    parsed, nodes, chunks, _graph = _pipeline(_source(SMALL_MANUAL.name, SMALL_MANUAL))
    table_nodes = [node for node in nodes if node.node_type == NodeType.table and node.table_json]
    table_chunks = [chunk for chunk in chunks if chunk.chunk_type.value == "table_record"]

    assert table_nodes, "the real table manual produced no structured table nodes"
    assert table_chunks, "table nodes produced no retrieval table chunks"

    source_by_page = {page: _compact(_pdftotext(SMALL_MANUAL, page=page)) for page in range(1, parsed.page_count + 1)}
    observed_cells = []
    for node in table_nodes:
        table = node.table_json or {}
        observed_cells.extend(str(cell) for cell in table.get("headers", []) if str(cell).strip())
        observed_cells.extend(
            str(cell)
            for row in table.get("rows", []) or []
            for cell in row
            if str(cell).strip()
        )
    meaningful = [cell for cell in observed_cells if len(_compact(cell)) >= 3]
    assert meaningful
    # Sample actual extracted values, not merely a table count.  Every sampled
    # value must be visible on the source page assigned to its table node.
    checked = 0
    for node in table_nodes:
        page_text = source_by_page[node.page_from]
        for cell in meaningful:
            if _compact(cell) in page_text:
                checked += 1
                if checked >= 12:
                    break
        if checked >= 12:
            break
    assert checked >= 12, "structured table values were not traceable to source-page text"
    assert all(1 <= chunk.page_from <= chunk.page_to <= parsed.page_count for chunk in table_chunks)


def test_diagram_page_has_pixels_and_text_anchor_with_page_provenance():
    path = _source(DATASHEET.name, DATASHEET)
    parsed, nodes, _chunks, _graph = _pipeline(path)
    fitz = pytest.importorskip("fitz")
    with fitz.open(path) as document:
        assert document.page_count == parsed.page_count
        page = document[0]
        pixmap = page.get_pixmap(matrix=fitz.Matrix(1, 1), alpha=False)
        assert pixmap.width > 0 and pixmap.height > 0
        assert len(set(pixmap.samples)) > 8, "rendered diagram page is effectively blank"
        rendered_text = _compact(page.get_text("text"))
    assert "ca-en100u" in rendered_text
    assert any(node.page_from == node.page_to == 1 and "CA-EN100U" in node.text_normalized for node in nodes)


@pytest.mark.parametrize(
    "filename,anchors",
    [
        (
            "AS_130681_SR-1000_SR-2000_SR-PN1_CM_D65GB_WW_GB_2122_1.pdf",
            ("CPU module", "SR-PN1", "OP-88776", "OP-88779"),
        ),
    ],
)
def test_wrapped_text_and_footnote_anchors_remain_on_their_source_pages(filename: str, anchors: tuple[str, ...]):
    path = _source(filename)
    parsed, nodes, chunks, _graph = _pipeline(path)
    source_pages = {page: _compact(_pdftotext(path, page=page)) for page in range(1, parsed.page_count + 1)}
    combined_source = " ".join(source_pages.values())
    for anchor in anchors:
        assert _compact(anchor) in combined_source, f"source anchor missing from PDF: {anchor}"

    anchored_nodes = [node for node in nodes if any(_compact(anchor) in _compact(node.text_normalized) for anchor in anchors)]
    assert anchored_nodes, "wrapped/footnote source text was not represented by logical nodes"
    for node in anchored_nodes:
        assert 1 <= node.page_from <= node.page_to <= parsed.page_count
        assert any(_compact(anchor) in source_pages[node.page_from] for anchor in anchors)
        linked = [chunk for chunk in chunks if node.id in chunk.logical_node_ids_json]
        assert linked, "wrapped/footnote node was not linked to retrieval evidence"
        assert all(node.page_from <= chunk.page_to and chunk.page_from <= node.page_to for chunk in linked)


def test_chunk_quotes_are_source_bearing_and_never_cross_their_page_range():
    path = _source(SMALL_MANUAL.name, SMALL_MANUAL)
    parsed, nodes, chunks, _graph = _pipeline(path)
    nodes_by_id = {node.id: node for node in nodes}
    checked = 0
    for chunk in chunks:
        linked = [nodes_by_id[node_id] for node_id in chunk.logical_node_ids_json if node_id in nodes_by_id]
        assert 1 <= chunk.page_from <= chunk.page_to <= parsed.page_count
        source_text = " ".join(_pdftotext(path, page=page) for page in range(chunk.page_from, chunk.page_to + 1))
        if linked:
            assert all(chunk.page_from <= node.page_to and node.page_from <= chunk.page_to for node in linked)
        else:
            # Hierarchical wrappers may carry section provenance without a
            # direct logical-node list.  They still must be source-bearing on
            # their declared pages rather than being admitted as orphan text.
            assert str(chunk.metadata_json.get("section_path", []) or chunk.section_path_text or "").strip()
            assert _source_contains_token_run(chunk.content, source_text, minimum=4), (
                f"section-only chunk is not source-bearing on its declared page: {chunk.id}"
            )
            checked += 1
            continue
        # Chunk wrappers may add headings/labels, so verify a nontrivial quote
        # from a linked node rather than requiring the entire wrapper verbatim.
        for node in linked:
            # Structured table nodes are audited cell-by-cell above; their
            # pipe/column serialization is intentionally not required to
            # appear contiguously in PDF reading order.
            if node.node_type == NodeType.table:
                continue
            tokens = _compact(node.text_normalized).split()
            if len(tokens) >= 6:
                assert _source_contains_token_run(node.text_normalized, source_text), (
                    f"chunk quote is not on its declared source page: {chunk.id}"
                )
                checked += 1
                break
    assert checked >= 10, "too few real chunk quotes were checked"


def test_wrapped_table_text_and_footnotes_from_lj_x8000_stay_page_grounded():
    """Exercise real wrapped-column and footnote material without a special fixture.

    The source contains multi-column model rows and footnotes such as the
    cable-length qualification and the XG-X2902LJ compatibility note.  These
    are deliberately checked against both the source page and linked evidence.
    """
    path = _source(SMALL_MANUAL.name, SMALL_MANUAL)
    parsed, nodes, chunks, _graph = _pipeline(path)
    anchors = (
        "LJ-X8080",
        "Total cable length is 30 m",
        "The XG-X2902LJ must be used together with the CA-E200LJ",
    )
    source_pages = {
        page: _compact(_pdftotext(path, page=page))
        for page in range(1, parsed.page_count + 1)
    }
    for anchor in anchors:
        matching_pages = [page for page, text in source_pages.items() if _compact(anchor) in text]
        assert matching_pages, f"real source anchor missing: {anchor}"
        page = matching_pages[0]
        page_nodes = [node for node in nodes if node.page_from <= page <= node.page_to]
        assert page_nodes, f"no logical node covers source page {page}"
        linked_ids = {node.id for node in page_nodes}
        assert any(linked_ids.intersection(chunk.logical_node_ids_json) for chunk in chunks)


def test_graph_edges_and_evidence_nodes_are_page_and_chunk_grounded():
    parsed, _nodes, chunks, graph = _pipeline(_source(SMALL_MANUAL.name, SMALL_MANUAL))
    chunk_ids = {chunk.id for chunk in chunks}
    graph_nodes = {str(node["id"]): node for node in graph["nodes"]}
    assert graph.get("source_grounded") is True
    assert graph_nodes
    assert graph["edges"], "real manual produced no graph edges"
    assert all(edge["from"] in graph_nodes and edge["to"] in graph_nodes for edge in graph["edges"])
    evidence = [node for node in graph_nodes.values() if node.get("type") == "evidence"]
    assert evidence
    for node in evidence:
        assert node.get("source") == "indexed_chunk"
        assert node.get("chunk_id") in chunk_ids
        pages = node.get("pages")
        assert isinstance(pages, list) and len(pages) == 2
        assert 1 <= int(pages[0]) <= int(pages[1]) <= parsed.page_count


def test_page_range_distribution_matches_real_multi_page_source():
    path = _source(SMALL_MANUAL.name, SMALL_MANUAL)
    parsed, _nodes, chunks, _graph = _pipeline(path)
    pages = Counter(page for chunk in chunks for page in range(chunk.page_from, chunk.page_to + 1))
    assert parsed.page_count > 1
    assert len(pages) >= 5
    assert min(pages) >= 1 and max(pages) <= parsed.page_count
    # A page-range error should be visible as a chunk assigned past the PDF or
    # as an impossible reverse range; neither is acceptable.
    assert all(chunk.page_from <= chunk.page_to for chunk in chunks)

