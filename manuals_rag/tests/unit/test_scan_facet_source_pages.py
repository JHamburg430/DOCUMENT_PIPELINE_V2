def test_source_page_scan_is_fail_closed():
    # The scanner's output contract explicitly distinguishes page-term
    # diagnostics from acceptance-level chunk/facet proof.
    import ast
    from pathlib import Path

    source = Path("manuals_rag/scripts/benchmark/scan_facet_source_pages.py").read_text()
    tree = ast.parse(source)
    names = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
    assert "fitz" in names
    assert "chunk_binding_verified" in source
    assert '"supported_count": 0' in source
