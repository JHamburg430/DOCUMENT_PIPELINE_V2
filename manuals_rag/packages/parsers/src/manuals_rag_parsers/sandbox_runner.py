"""One-shot parser entrypoint.  It is invoked only by ``isolated.py``."""

from __future__ import annotations

import argparse
import json
import os
import socket
from pathlib import Path


def _deny_network() -> None:
    def denied(*_args: object, **_kwargs: object) -> None:
        raise PermissionError("network disabled in parser sandbox")

    socket.create_connection = denied  # type: ignore[assignment]
    socket.getaddrinfo = denied  # type: ignore[assignment]
    socket.socket.connect = denied  # type: ignore[assignment]
    socket.socket.connect_ex = denied  # type: ignore[assignment]


def _write_envelope(path: Path, payload: dict[str, object]) -> None:
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    descriptor = os.open(path, flags, 0o600)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", closefd=False) as handle:
            json.dump(payload, handle, ensure_ascii=False, separators=(",", ":"))
            handle.flush()
            os.fsync(handle.fileno())
    finally:
        os.close(descriptor)


def main() -> int:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--document-version-id", required=True)
    parser.add_argument("--filename", required=True)
    args = parser.parse_args()

    if os.getenv("MANUALS_RAG_PARSER_DENY_NETWORK", "1") != "0":
        _deny_network()

    output = Path(args.output)
    try:
        from manuals_rag_parsers.docling_parser import parse_document

        data = Path(args.input).read_bytes()
        result = parse_document(args.document_version_id, args.filename, data)
        _write_envelope(output, {"ok": True, "result": result.model_dump(mode="json")})
        return 0
    except BaseException:
        # Details can include source text, local model/cache paths, library
        # versions, or parser internals.  They stay out of the durable status
        # record and API response.
        try:
            _write_envelope(
                output,
                {
                    "ok": False,
                    "code": "PARSER_FAILED",
                    "message": "Document parser failed in an isolated process.",
                },
            )
        except BaseException:
            pass
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
