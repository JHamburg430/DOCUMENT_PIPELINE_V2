from pathlib import Path

from scripts.ingest.ingest_sharepoint_folder import discover_documents


def test_discover_documents_recurses_and_orders_paths(tmp_path: Path):
    (tmp_path / "z" / "nested").mkdir(parents=True)
    (tmp_path / "a").mkdir()
    for relative in ("z/nested/manual.PDF", "a/guide.pdf", "root.pdf"):
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"pdf")
    (tmp_path / "a" / "notes.docx").write_bytes(b"docx")

    documents, skipped = discover_documents(tmp_path)

    assert [path.relative_to(tmp_path).as_posix() for path in documents] == [
        "a/guide.pdf",
        "root.pdf",
        "z/nested/manual.PDF",
    ]
    assert skipped == ["a/notes.docx"]


def test_discover_documents_rejects_missing_root(tmp_path: Path):
    missing = tmp_path / "does-not-exist"

    try:
        discover_documents(missing)
    except ValueError as exc:
        assert "not a directory" in str(exc)
    else:
        raise AssertionError("missing source root should fail")
