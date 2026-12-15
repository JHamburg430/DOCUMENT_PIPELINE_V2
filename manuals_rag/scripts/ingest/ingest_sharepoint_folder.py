"""Recursively ingest PDFs from a locally synced or mounted SharePoint folder.

The SharePoint/OneDrive client is responsible for syncing the remote folder to
the machine running this script. The Manuals RAG API remains the source of
truth for upload, deduplication, parsing, and indexing.
"""

from __future__ import annotations

import argparse
import json
import mimetypes
import os
import sys
import time
import uuid
from pathlib import Path
from typing import Any
from urllib import error, parse, request


SUPPORTED_EXTENSIONS = frozenset({".pdf"})


def _urlopen(req: request.Request, *, timeout: float):
    """Open local API requests directly, without routing through HTTP_PROXY."""
    host = parse.urlparse(req.full_url).hostname
    if host in {"127.0.0.1", "localhost", "::1"}:
        opener = request.build_opener(request.ProxyHandler({}))
        return opener.open(req, timeout=timeout)
    return request.urlopen(req, timeout=timeout)


def discover_documents(root: Path) -> tuple[list[Path], list[str]]:
    """Return supported documents and relative paths skipped by the importer."""
    root = root.expanduser().resolve()
    if not root.is_dir():
        raise ValueError(f"SharePoint source root is not a directory: {root}")

    documents: list[Path] = []
    skipped: list[str] = []
    for current, directory_names, file_names in os.walk(root, followlinks=False):
        directory_names.sort()
        file_names.sort()
        current_path = Path(current)
        for name in file_names:
            path = current_path / name
            relative = path.relative_to(root).as_posix()
            if path.suffix.lower() in SUPPORTED_EXTENSIONS:
                documents.append(path)
            else:
                skipped.append(relative)
    documents.sort(key=lambda path: path.relative_to(root).as_posix().casefold())
    skipped.sort(key=str.casefold)
    return documents, skipped


def _request_json(
    url: str,
    *,
    headers: dict[str, str],
    method: str = "GET",
    timeout: float = 120.0,
) -> Any:
    req = request.Request(url, headers={"Accept": "application/json", **headers}, method=method)
    with _urlopen(req, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def upload_document(
    api_base: str,
    path: Path,
    relative_path: str,
    *,
    corpus_id: str,
    auth_token: str,
    timeout: float,
) -> dict[str, Any]:
    boundary = f"----manualsrag{uuid.uuid4().hex}"
    mime_type = mimetypes.guess_type(path.name)[0] or "application/pdf"
    body = bytearray()
    body.extend(f"--{boundary}\r\n".encode())
    body.extend(b'Content-Disposition: form-data; name="corpus_id"\r\n\r\n')
    body.extend(corpus_id.encode())
    body.extend(b"\r\n")
    body.extend(f"--{boundary}\r\n".encode())
    body.extend(
        f'Content-Disposition: form-data; name="files"; filename="{relative_path.replace(chr(34), "")}"\r\n'.encode()
    )
    body.extend(f"Content-Type: {mime_type}\r\n\r\n".encode())
    body.extend(path.read_bytes())
    body.extend(b"\r\n")
    body.extend(f"--{boundary}--\r\n".encode())
    headers = {
        "Authorization": f"Bearer {auth_token}",
        "Content-Type": f"multipart/form-data; boundary={boundary}",
    }
    req = request.Request(
        f"{api_base.rstrip('/')}/documents/upload",
        data=bytes(body),
        headers=headers,
        method="POST",
    )
    with _urlopen(req, timeout=timeout) as response:
        payload = json.loads(response.read().decode("utf-8"))
    uploaded = payload.get("uploaded") or []
    if not uploaded:
        raise RuntimeError(f"Upload returned no document for {relative_path}")
    return uploaded[0]


def ingest_document(
    api_base: str,
    document: dict[str, Any],
    *,
    auth_token: str,
    timeout: float,
    poll_interval: float,
) -> dict[str, Any]:
    headers = {"Authorization": f"Bearer {auth_token}"}
    document_id = str(document["document_id"])
    ingest = _request_json(
        f"{api_base.rstrip('/')}/documents/{document_id}/ingest",
        headers=headers,
        method="POST",
        timeout=timeout,
    )
    run_id = str(ingest["run_id"])
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        run = _request_json(
            f"{api_base.rstrip('/')}/ingestion-runs/{run_id}",
            headers=headers,
            timeout=timeout,
        )
        status = str(run.get("status"))
        if status == "completed":
            return {"run_id": run_id, "status": status, "document_id": document_id}
        if status == "failed":
            raise RuntimeError(str(run.get("failure_reason") or f"ingestion run {run_id} failed"))
        time.sleep(poll_interval)
    raise TimeoutError(f"Ingestion timed out for {document.get('filename') or document_id}")


def run(args: argparse.Namespace) -> dict[str, Any]:
    root = Path(args.source_root)
    documents, skipped = discover_documents(root)
    summary: dict[str, Any] = {
        "source_root": str(root.expanduser().resolve()),
        "discovered": len(documents),
        "skipped_non_pdf": skipped,
        "completed": [],
        "failed": [],
    }
    if args.dry_run:
        summary["documents"] = [path.relative_to(root.expanduser().resolve()).as_posix() for path in documents]
        return summary

    for path in documents:
        relative_path = path.relative_to(root.expanduser().resolve()).as_posix()
        try:
            document = upload_document(
                args.api_base,
                path,
                relative_path,
                corpus_id=args.corpus_id,
                auth_token=args.auth_token,
                timeout=args.request_timeout,
            )
            result = ingest_document(
                args.api_base,
                document,
                auth_token=args.auth_token,
                timeout=args.ingest_timeout,
                poll_interval=args.poll_interval,
            )
            summary["completed"].append({"path": relative_path, **result})
        except (OSError, ValueError, RuntimeError, TimeoutError, error.URLError) as exc:
            summary["failed"].append({"path": relative_path, "error": f"{exc.__class__.__name__}: {exc}"})
    return summary


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_root", help="Local SharePoint/OneDrive sync root")
    parser.add_argument("--api-base", default=os.getenv("MANUALS_RAG_API_BASE", "http://127.0.0.1:8600"))
    parser.add_argument("--auth-token", default=os.getenv("MANUALS_RAG_AUTH_TOKEN", "admin-token"))
    parser.add_argument("--corpus-id", default=os.getenv("MANUALS_RAG_DEFAULT_CORPUS", "manuals_vendor_keyence"))
    parser.add_argument("--request-timeout", type=float, default=300.0)
    parser.add_argument("--ingest-timeout", type=float, default=3600.0)
    parser.add_argument("--poll-interval", type=float, default=2.0)
    parser.add_argument("--dry-run", action="store_true", help="Discover and report files without uploading")
    return parser


def main(argv: list[str] | None = None) -> int:
    try:
        summary = run(_parser().parse_args(argv))
    except (OSError, ValueError) as exc:
        print(json.dumps({"error": f"{exc.__class__.__name__}: {exc}"}, indent=2))
        return 2
    print(json.dumps(summary, indent=2))
    return 1 if summary["failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
