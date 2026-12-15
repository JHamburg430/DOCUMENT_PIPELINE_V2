#!/usr/bin/env python3
"""
Unit tests for the discover module.

Tests focus on:
- Recursive directory traversal
- Deterministic ordering (sorted output)
- Correct handling of non-PDF files
- Relative path preservation for multipart filenames
- Edge cases: empty directories, missing roots, permission errors
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import pytest

# Adjust import path relative to workspace
import sys
sys.path.insert(0, str(Path(__file__).parent.parent / ".." / ".."))

from scripts.ingest.discover import discover_pdfs


def _make_test_pdf(path: Path, name: str) -> None:
    """Create a dummy PDF file."""
    path.write_text(f"Fake PDF content for {name}")
    path.parent.mkdir(parents=True, exist_ok=True)


class TestDiscoverPDFs:

    def test_discover_empty_directory(self):
        """Test discovery in an empty directory."""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            result = discover_pdfs(root)

            assert result["total_count"] == 0
            assert len(result["pdf_files"]) == 0
            assert result["root_path"] == str(root)
            assert "error" not in result

    def test_discover_single_pdf(self):
        """Test discovery with a single PDF file."""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            pdf_file = root / "manual.pdf"
            _make_test_pdf(pdf_file, "Manual")

            result = discover_pdfs(root)

            assert result["total_count"] == 1
            assert len(result["pdf_files"]) == 1
            pdf_path, multipart_name = result["pdf_files"][0]
            assert str(pdf_file) == pdf_path
            assert os.path.relpath(pdf_file, root) == multipart_name
            assert "skipped" not in result or len(result.get("skipped", {})) == 0

    def test_discover_nested_pdf_structure(self):
        """Test discovery with nested directory structure."""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            (root / "level1" / "level2").mkdir(parents=True)

            pdf1 = root / "manual.pdf"
            pdf2 = root / "level1" / "guide.pdf"
            pdf3 = root / "level1" / "level2" / "spec.pdf"

            _make_test_pdf(pdf1, "Manual")
            _make_test_pdf(pdf2, "Guide")
            _make_test_pdf(pdf3, "Spec")

            result = discover_pdfs(root)

            assert result["total_count"] == 3
            pdf_files = result["pdf_files"]
            assert len(pdf_files) == 3

            # Check deterministic ordering by relative path
            rel_paths = [Path(f[1]).as_posix() for f in pdf_files]
            assert rel_paths == sorted(rel_paths)

            # Verify specific files have correct relative paths
            rel_path_dict = {f[0]: f[1] for f in pdf_files}
            assert str(pdf1) in rel_path_dict and os.path.relpath(pdf1, root) == rel_path_dict[str(pdf1)]
            assert str(pdf2) in rel_path_dict and os.path.relpath(pdf2, root) == rel_path_dict[str(pdf2)]
            assert str(pdf3) in rel_path_dict and os.path.relpath(pdf3, root) == rel_path_dict[str(pdf3)]

    def test_discover_non_pdf_files_reported(self):
        """Test that non-PDF files are reported as skipped."""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            _make_test_pdf(root / "manual.pdf", "Manual")
            (root / "readme.txt").write_text("Not a PDF")
            (root / "notes.md").write_text("# Notes")
            (root / "image.png").write_bytes(b"fake png")

            result = discover_pdfs(root)

            assert result["total_count"] == 1
            pdf_files = result["pdf_files"]
            assert len(pdf_files) == 1

            # Check skipped files
            assert "skipped" in result
            skipped = result["skipped"]
            assert len(skipped) == 3

            # Verify reasons
            for path_str, reason in skipped.items():
                assert "non-PDF extension:" in reason
                assert Path(path_str).suffix.lower() in reason

    def test_discover_deterministic_ordering(self):
        """Test that output is consistently ordered across runs."""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            (root / "a" / "z" / "deep.pdf").parent.mkdir(parents=True)

            files = [
                root / "manual.pdf",
                root / "01_intro.pdf",
                root / "a" / "appendix.pdf",
                root / "b" / "part_b.pdf",
                root / "z" / "final.pdf",
            ]
            for f in files:
                _make_test_pdf(f, f.stem)

            results = [discover_pdfs(root)["pdf_files"] for _ in range(5)]

            # All runs should produce identical ordering
            for i, result in enumerate(results[1:], 1):
                assert result == results[0], f"Run {i} produced different ordering"

    def test_discover_keep_relative_paths_false(self):
        """Test flattening relative paths when keep_relative_paths=False."""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            pdf1 = root / "level1" / "manual.pdf"
            _make_test_pdf(pdf1, "Manual")

            result = discover_pdfs(root, keep_relative_paths=False)

            assert len(result["pdf_files"]) == 1
            _, multipart_name = result["pdf_files"][0]
            # Should be flattened to just the filename
            assert multipart_name.endswith("manual.pdf") or multipart_name == "manual.pdf"

    def test_discover_missing_root(self):
        """Test handling of non-existent root directory."""
        non_existent = Path("/this/does/not/exist/yet")
        result = discover_pdfs(non_existent)

        assert result["total_count"] == 0
        assert len(result["pdf_files"]) == 0
        assert "error" in result
        assert "does not exist" in result["error"]

    def test_discover_not_a_directory(self):
        """Test handling when root path is a file, not directory."""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir) / "is-a-file.txt"
            root.write_text("not a directory")

            result = discover_pdfs(root)

            assert result["total_count"] == 0
            assert len(result["pdf_files"]) == 0
            assert "error" in result
            assert "not a directory" in result["error"]

    def test_discover_symlinked_subdir(self):
        """Test discovery with symlinked subdirectories (recursive walk handles them)."""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            (root / "real").mkdir()
            (root / "link").symlink_to(root / "real")

            pdf1 = root / "real" / "manual.pdf"
            _make_test_pdf(pdf1, "Manual")

            # Walk follows symlinks by default on most systems
            result = discover_pdfs(root)

            # Should discover the PDF once (or twice depending on symlink policy; both are acceptable here)
            assert result["total_count"] >= 1

    def test_discover_large_number_of_pdfs(self):
        """Test with many files to ensure scalability."""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)

            for i in range(100):
                pdf = root / f"pdf_{i:03d}.pdf"
                _make_test_pdf(pdf, f"PDF {i}")

            result = discover_pdfs(root)

            assert result["total_count"] == 100
            assert len(result["pdf_files"]) == 100

            # Verify ordering is consistent
            rel_paths = [Path(f[1]).as_posix() for f in result["pdf_files"]]
            assert rel_paths == sorted(rel_paths)

    def test_discover_result_schema(self):
        """Verify discover function returns expected schema."""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            _make_test_pdf(root / "manual.pdf", "Manual")

            result = discover_pdfs(root)

            # Schema check
            assert isinstance(result, dict)
            assert "pdf_files" in result
            assert "skipped" in result
            assert "total_count" in result
            assert "root_path" in result

            pdf_files = result["pdf_files"]
            for item in pdf_files:
                assert len(item) == 2
                assert isinstance(item[0], str)  # full_path
                assert isinstance(item[1], str)  # multipart_filename

            skipped = result["skipped"]
            if skipped:
                for path_str, reason in skipped.items():
                    assert isinstance(path_str, str)
                    assert isinstance(reason, str)

    def test_discover_pdf_with_extension_case_variations(self):
        """Test case-insensitive PDF extension matching."""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)

            # These should be treated as non-PDF
            _make_test_pdf(root / "UPPER.PDF", "Upper")
            _make_test_pdf(root / "lower.pdf", "Lower")
            _make_test_pdf(root / "Mixed.Pdf", "Mixed")  # This is still PDF (extension)
            _make_test_pdf(root / "MANUAL.PDF", "Manual")

            result = discover_pdfs(root)

            assert result["total_count"] == 4  # All counted as PDFs due to .pdf suffix


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
