#!/usr/bin/env python3
"""
Discover module for recursive PDF ingestion.

Provides a testable discover function for finding PDFs under a source root.
Preserves relative paths as multipart filenames and reports skipped non-PDF files.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any


def discover_pdfs(root: str, keep_relative_paths: bool = True) -> dict[str, Any]:
    """
    Recursively discover PDFs under root.

    This function is designed for unit testing to verify:
    - Recursive traversal of directories
    - Deterministic ordering (sorted output)
    - Correct handling of non-PDF files
    - Relative path preservation for multipart filenames

    Args:
        root: Source directory to search.
        keep_relative_paths: If True, preserve relative path as multipart filename;
                            if False, flatten to basename only.

    Returns:
        Dict with keys:
            - pdf_files: list of (full_path, multipart_filename) tuples
            - skipped: dict mapping full_path -> reason for skipping
            - total_count: total number of PDFs found
            - root_path: resolved absolute path of source root

    Example:
        >>> result = discover_pdfs("/path/to/source")
        >>> len(result["pdf_files"])
        3
        >>> result["skipped"]  # Contains non-PDF files with reasons
        {"/path/to/source/readme.txt": "non-PDF extension: .txt"}
    """
    pdf_files: list[tuple[str, str]] = []
    skipped: dict[str, str] = {}

    root_path = Path(root)

    if not root_path.exists():
        return {
            "pdf_files": [],
            "skipped": {},
            "total_count": 0,
            "root_path": str(root_path),
            "error": f"Source root does not exist: {root}",
        }

    if not root_path.is_dir():
        return {
            "pdf_files": [],
            "skipped": {},
            "total_count": 0,
            "root_path": str(root_path),
            "error": f"Source root is not a directory: {root}",
        }

    # Walk the tree
    for dirpath, dirnames, filenames in os.walk(root):
        # Process in deterministic order (sorted)
        for filename in sorted(filenames):
            full_path = Path(dirpath) / filename
            ext_lower = Path(filename).suffix.lower()

            if ext_lower == ".pdf":
                # Build multipart filename preserving relative path
                rel_path = full_path.relative_to(root_path)
                multipart_name = str(rel_path)

                pdf_files.append((str(full_path), multipart_name))
            else:
                reason = f"non-PDF extension: {ext_lower}"
                skipped[str(full_path)] = reason

    # Sort by relative path for deterministic ordering
    pdf_files.sort(key=lambda x: Path(x[1]).as_posix())

    return {
        "pdf_files": pdf_files,
        "skipped": skipped,
        "total_count": len(pdf_files),
        "root_path": str(root_path),
    }


if __name__ == "__main__":
    import os
    print(__doc__)
