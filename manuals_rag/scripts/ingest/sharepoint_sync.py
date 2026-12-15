#!/usr/bin/env python3
"""
SharePoint-sync recursive PDF ingestion utility.

Recursively discovers PDFs under a supplied source root, preserves each relative
path as the multipart filename, uploads via existing POST /documents/upload,
triggers POST /documents/{id}/ingest, polls GET /ingestion-runs/{run_id} until
completed/failed with bounded timeout, and emits JSON summary including skipped
non-PDF files and failures.

Usage:
    sharepoint_sync.py \
        --api-url https://example.com/api/v1 \
        --token YOUR_API_TOKEN \
        --source-root /path/to/source \
        --output-dir /path/to/documents/output \
        [--timeout-seconds 300] [--max-retries 5]

Environment overrides:
    MANUALS_RAG_API_URL
    MANUALS_RAG_API_TOKEN
    MANUALS_RAG_SOURCE_ROOT
    MANUALS_RAG_OUTPUT_DIR
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests

DEFAULT_API_URL = os.environ.get("MANUALS_RAG_API_URL", "http://localhost:8000/api/v1")
DEFAULT_TIMEOUT = int(os.environ.get("MANUALS_RAG_INGEST_TIMEOUT", 300))
DEFAULT_MAX_RETRIES = int(os.environ.get("MANUALS_RAG_INGEST_MAX_RETRIES", 5))


class IngestionResult:
    """Container for ingestion results."""

    def __init__(self, filename: str, status: str) -> None:
        self.filename = filename
        self.status = status  # uploaded, ingested, failed, skipped

        # Store details per-file
        self.details: dict[str, Any] = {}

        if status == "uploaded":
            self.details["upload_response"] = {}
        elif status == "ingested":
            self.details["run_id"] = ""
        elif status == "failed":
            self.details["error"] = None
            self.details["retry_count"] = 0

    def to_dict(self) -> dict[str, Any]:
        """Convert result to serializable dict."""
        return {
            "filename": self.filename,
            "status": self.status,
            **self.details,
        }


def discover_pdfs(root: Path, keep_relative_paths: bool = True) -> list[tuple[Path, str]]:
    """
    Recursively discover PDFs under root.

    Args:
        root: Source directory to search.
        keep_relative_paths: If True, preserve relative path as multipart filename;
                            if False, flatten to basename only.

    Returns:
        List of (full_path, multipart_filename) tuples in sorted order for determinism.

    Also reports non-PDF files skipped with their reasons.
    """
    pdf_files: list[tuple[Path, str]] = []
    skipped: dict[str, str] = {}  # full_path -> reason

    if not root.exists():
        raise RuntimeError(f"Source root does not exist: {root}")

    if not root.is_dir():
        raise ValueError(f"Source root is not a directory: {root}")

    for dirpath, dirnames, filenames in os.walk(root):
        # Process in deterministic order (sorted)
        for filename in sorted(filenames):
            full_path = Path(dirpath) / filename
            ext_lower = Path(filename).suffix.lower()

            if ext_lower == ".pdf":
                # Build multipart filename preserving relative path
                rel_path = full_path.relative_to(root)
                multipart_name = f"{rel_path}"

                pdf_files.append((full_path, multipart_name))
            else:
                reason = f"non-PDF extension: {ext_lower}"
                skipped[str(full_path)] = reason

    # Sort by relative path for deterministic ordering
    pdf_files.sort(key=lambda x: Path(x[1]).as_posix())

    return pdf_files, skipped


def upload_document(api_url: str, token: str, multipart_filename: str, source_path: Path) -> dict[str, Any]:
    """
    Upload document via POST /documents/upload.

    Args:
        api_url: Base API URL.
        token: API bearer token.
        multipart_filename: Filename to use in multipart form (includes relative path).
        source_path: Actual file to upload.

    Returns:
        Upload result dict or error info.
    """
    headers = {"Authorization": f"Bearer {token}"}
    url = f"{api_url}/documents/upload"

    with open(source_path, "rb") as fh:
        files = {multipart_filename: fh}
        resp = requests.post(url, headers=headers, files=files)

    if resp.status_code == 200 or resp.status_code == 201:
        return {"success": True, "upload_response": resp.json()}
    else:
        error_msg = resp.text if resp.text else f"HTTP {resp.status_code}"
        return {"success": False, "error": error_msg}


def ingest_document(api_url: str, token: str, document_id: str) -> dict[str, Any]:
    """
    Trigger ingestion via POST /documents/{id}/ingest.

    Args:
        api_url: Base API URL.
        token: API bearer token.
        document_id: The ID of the uploaded document.

    Returns:
        Ingestion trigger response or error info.
    """
    url = f"{api_url}/documents/{document_id}/ingest"
    headers = {"Authorization": f"Bearer {token}"}

    resp = requests.post(url, headers=headers)

    if resp.status_code == 202:
        try:
            data = resp.json()
            return {"success": True, "run_id": data.get("run_id", ""), "response": data}
        except (json.JSONDecodeError, KeyError):
            # Fall back to text for non-JSON responses
            return {
                "success": True,
                "run_id": "",  # Will be set in poll
                "response": str(resp.text),
            }
    else:
        error_msg = resp.text if resp.text else f"HTTP {resp.status_code}"
        return {"success": False, "error": error_msg}


def poll_ingestion_run(api_url: str, token: str, run_id: str) -> dict[str, Any]:
    """
    Poll ingestion status via GET /ingestion-runs/{run_id}.

    Args:
        api_url: Base API URL.
        token: API bearer token.
        run_id: Ingestion run ID.

    Returns:
        Poll result with status and optional failure details.
    """
    url = f"{api_url}/ingestion-runs/{run_id}"
    headers = {"Authorization": f"Bearer {token}"}
    timeout = DEFAULT_TIMEOUT / 5  # Each poll is 1/10th of total timeout

    for attempt in range(int(DEFAULT_MAX_RETRIES) + 1):
        resp = requests.get(url, headers=headers, timeout=timeout)

        if resp.status_code == 200:
            try:
                data = resp.json()
                status = data.get("status", "unknown")

                if status in ("completed", "failed"):
                    return {
                        "success": True,
                        "final_status": status,
                        "response": data,
                        "poll_attempts": attempt + 1,
                    }

                # Still running
                wait = DEFAULT_TIMEOUT / max(10, attempt * 2 + 1)
                time.sleep(wait)
            except (json.JSONDecodeError, KeyError):
                return {
                    "success": False,
                    "error": f"Invalid JSON from ingestion run: {resp.text}",
                    "poll_attempts": attempt + 1,
                }

        elif resp.status_code == 404:
            # Run not found yet - still waiting
            if attempt < DEFAULT_MAX_RETRIES:
                wait = DEFAULT_TIMEOUT / max(10, (attempt + 1) * 2)
                time.sleep(wait)
            else:
                return {
                    "success": False,
                    "error": f"Ingestion run not found after {DEFAULT_MAX_RETRIES} polls",
                    "poll_attempts": attempt + 1,
                }

        elif resp.status_code == 401 or resp.status_code == 403:
            return {
                "success": False,
                "error": f"Authentication/Authorization failed for run {run_id}",
                "poll_attempts": attempt + 1,
            }
        else:
            return {
                "success": False,
                "error": f"Unexpected HTTP {resp.status_code}: {resp.text or 'No body'}",
                "poll_attempts": attempt + 1,
            }

    # Exhausted all attempts still running
    return {
        "success": False,
        "error": f"Ingestion run timed out after {DEFAULT_TIMEOUT}s",
        "poll_attempts": DEFAULT_MAX_RETRIES,
    }


def ingest_file(
    api_url: str,
    token: str,
    upload_result: dict[str, Any],
    source_path: Path,
) -> IngestionResult:
    """
    Upload and ingest a single file.

    Args:
        api_url: API URL.
        token: Auth token.
        upload_result: Result from upload_document().
        source_path: Path to the uploaded file (for removal later if needed).

    Returns:
        IngestionResult for this file.
    """
    if not upload_result.get("success"):
        # Upload failed; create empty file placeholder and skip ingesting
        return IngestionResult(
            filename=upload_result.get("error", "Unknown"),
            status="failed",
            details={"error": upload_result.get("error", "")},
        )

    upload_response = upload_result.get("upload_response", {})
    document_id = upload_response.get("id") or upload_response.get("document_id", "")

    if not document_id:
        return IngestionResult(
            filename=Path(upload_result.get("filename", "unknown")).name,
            status="failed",
            details={"error": "Upload response missing document ID"},
        )

    # Trigger ingestion
    ingest_resp = ingest_document(api_url, token, document_id)

    if not ingest_resp.get("success"):
        return IngestionResult(
            filename=Path(source_path.name),
            status="failed",
            details={"error": ingest_resp.get("error", "")},
        )

    run_id = ingest_resp.get("run_id")
    if not run_id:
        # Need to poll starting from 0; the ingestion trigger may have returned immediately with id
        run_id = document_id  # Fallback if no explicit run_id given

    # Poll until done or failed
    poll_result = poll_ingestion_run(api_url, token, run_id)

    if poll_result.get("final_status") == "completed":
        status = "ingested"
        details = {
            "run_id": run_id,
            "poll_attempts": poll_result.get("poll_attempts", 1),
            "response": poll_result.get("response", {}),
        }
    elif poll_result.get("final_status") == "failed":
        status = "failed"
        error = poll_result.get("error", poll_result.get("response", {}).get("error", ""))
        details = {"error": error}
    else:
        status = "failed"
        error = poll_result.get("error", "Unknown final status")
        details = {"error": error}

    return IngestionResult(
        filename=Path(source_path.name),
        status=status,
        details=details,
    )


def main() -> None:
    global DEFAULT_TIMEOUT, DEFAULT_MAX_RETRIES

    parser = argparse.ArgumentParser(
        description="SharePoint-sync recursive PDF ingestion utility",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Example usage:
  sharepoint_sync.py \\
      --api-url https://my-api.example.com/api/v1 \\
      --token $MANUALS_RAG_API_TOKEN \\
      --source-root /mnt/sharepoint/manuals \\
      --output-dir /storage/documents/output

Environment overrides:
  MANUALS_RAG_API_URL       Base API URL (default from env or localhost)
  MANUALS_RAG_API_TOKEN     Bearer token
  MANUALS_RAG_SOURCE_ROOT   Source directory
  MANUALS_RAG_OUTPUT_DIR    Destination output directory
  MANUALS_RAG_INGEST_TIMEOUT Total timeout per file in seconds
  MANUALS_RAG_INGEST_MAX_RETRIES Max retries before considering timed out
        """,
    )

    parser.add_argument(
        "--api-url",
        default=os.environ.get("MANUALS_RAG_API_URL", DEFAULT_API_URL),
        help=f"Base API URL (default: {DEFAULT_API_URL})",
    )
    parser.add_argument(
        "--token",
        default=os.environ.get("MANUALS_RAG_API_TOKEN"),
        help="API bearer token",
    )
    parser.add_argument(
        "--source-root",
        default=os.environ.get("MANUALS_RAG_SOURCE_ROOT"),
        help="Source directory containing PDFs to ingest (recursive)",
    )
    parser.add_argument(
        "--output-dir",
        default=os.environ.get("MANUALS_RAG_OUTPUT_DIR", "."),
        help="Output directory for ingested files (default: current dir)",
    )
    parser.add_argument(
        "--timeout-seconds",
        type=int,
        default=DEFAULT_TIMEOUT,
        help=f"Total timeout per file in seconds (default: {DEFAULT_TIMEOUT})",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=DEFAULT_MAX_RETRIES,
        help=f"Max retries before timeout (default: {DEFAULT_MAX_RETRIES})",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Don't upload or ingest; simulate only",
    )

    args = parser.parse_args()

    if not args.token or not args.source_root:
        parser.error("--token/ MANUALS_RAG_API_TOKEN and --source-root/ MANUALS_RAG_SOURCE_ROOT are required")

    # Validate inputs
    source_root = Path(args.source_root).resolve()
    output_dir = Path(args.output_dir).resolve()

    if not source_root.exists():
        print(f"Error: Source root does not exist: {source_root}", file=sys.stderr)
        sys.exit(1)

    if not source_root.is_dir():
        print(f"Error: Source root is not a directory: {source_root}", file=sys.stderr)
        sys.exit(1)

    # Create output dir if needed
    try:
        output_dir.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        print(f"Error creating output directory {output_dir}: {e}", file=sys.stderr)
        sys.exit(1)

    # Update global configs
    DEFAULT_TIMEOUT = args.timeout_seconds
    DEFAULT_MAX_RETRIES = args.max_retries

    # Discover PDFs (non-deterministic for dry-run; sorted always)
    pdf_files, skipped_files = discover_pdfs(source_root)

    if not pdf_files:
        print("No PDF files discovered.", file=sys.stderr)

    summary: dict[str, list[IngestionResult]] = {
        "uploaded": [],
        "ingested": [],
        "failed": [],
        "skipped": skipped_files,
    }

    total_count = len(pdf_files)
    processed_count = 0
    started_at = datetime.now(timezone.utc)

    print(f"Discovered {len(pdf_files)} PDF(s). Starting ingestion...", file=sys.stderr)

    for full_path, multipart_name in pdf_files:
        progress_prefix = f"[{processed_count + 1}/{total_count}]"

        # Skip non-PDF reporting (handled separately via skipped_files)

        if args.dry_run:
            result = IngestionResult(
                filename=Path(multipart_name).name,
                status="skipped-dry-run",
                details={
                    "path": str(full_path),
                    "dry_run": True,
                },
            )
            summary["failed"].append(result)  # Treat dry-run as skipped
            print(f"{progress_prefix} {result.filename}: SKIPPED (dry-run)", file=sys.stderr)
        else:
            upload_result = upload_document(args.api_url, args.token, multipart_name, full_path)
            result = ingest_file(args.api_url, args.token, upload_result, full_path)

            # Copy ingested file to output dir preserving relative path
            rel_path = Path(multipart_name).parent / Path(multipart_name).name if "." in multipart_name else multipart_name
            dest_path = output_dir / rel_path
            try:
                dest_path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(full_path, dest_path)
            except OSError as e:
                print(f"Warning: Could not copy {full_path} -> {dest_path}: {e}", file=sys.stderr)

            status_labels = {
                "ingested": "✓ INGESTED",
                "failed": "✗ FAILED",
                "skipped-dry-run": "⚪ DRY-RUN",
            }

            print(
                f"{progress_prefix} {result.filename}: {result.status} - {status_labels.get(result.status, result.status)}",
                file=sys.stderr,
            )

            if result.status == "ingested":
                summary["ingested"].append(result)
            elif result.status == "failed":
                summary["failed"].append(result)
            else:
                # Skip non-PDF already tracked; this is other failures like upload failure
                summary["failed"].append(result)

        processed_count += 1

    ended_at = datetime.now(timezone.utc)
    duration = (ended_at - started_at).total_seconds()

    summary["metadata"] = {
        "started_at": started_at.isoformat(),
        "ended_at": ended_at.isoformat(),
        "duration_seconds": duration,
        "timeout_per_file": DEFAULT_TIMEOUT,
        "max_polls": DEFAULT_MAX_RETRIES + 1,
    }

    # Output JSON summary to stdout
    print(json.dumps(summary, indent=2), file=sys.stdout)

    # Print summary stats
    print(f"\nSummary: {processed_count} processed:", file=sys.stderr)
    print(
        f"  Ingested:   {len(summary['ingested'])}",
        file=sys.stderr,
    )
    print(f"  Failed:     {len(summary['failed'])}", file=sys.stderr)
    print(f"  Skipped (non-PDF): {len(summary['skipped'])}", file=sys.stderr)

    if summary["failed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
