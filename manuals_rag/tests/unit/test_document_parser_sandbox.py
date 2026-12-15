from __future__ import annotations

import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import fitz
import pytest
from fastapi.testclient import TestClient

from apps.api import main as api
import apps.worker_ingest.main as ingest_worker
from manuals_rag_parsers.admission import (
    AdmissionPolicy,
    DocumentAdmissionError,
    safe_failure_text,
    validate_pdf_admission,
)
from manuals_rag_parsers.isolated import (
    ParserIsolationError,
    ParserIsolationPolicy,
    _sanitized_environment,
    parse_document_isolated,
)


def _pdf_bytes(*, width: float = 612, height: float = 792, encrypted: bool = False) -> bytes:
    document = fitz.open()
    page = document.new_page(width=width, height=height)
    page.insert_text((72, 72), "Safe source document")
    if encrypted:
        payload = document.tobytes(
            encryption=fitz.PDF_ENCRYPT_AES_256,
            owner_pw="owner",
            user_pw="secret",
        )
    else:
        payload = document.tobytes()
    document.close()
    return payload


def test_valid_pdf_passes_bounded_structural_admission():
    payload = _pdf_bytes()
    result = validate_pdf_admission("manual.pdf", "application/pdf", payload)

    assert result.media_type == "application/pdf"
    assert result.page_count == 1
    assert result.file_size_bytes == len(payload)


@pytest.mark.parametrize(
    ("filename", "content_type", "payload", "code"),
    [
        ("../manual.pdf", "application/pdf", b"%PDF-1.7\n%%EOF", "DOCUMENT_FILENAME_INVALID"),
        ("manual.zip", "application/pdf", b"PK\x03\x04", "DOCUMENT_TYPE_UNSUPPORTED"),
        ("manual.pdf", "application/zip", b"%PDF-1.7\n%%EOF", "DOCUMENT_TYPE_UNSUPPORTED"),
        ("manual.pdf", "application/pdf", b"PK\x03\x04", "DOCUMENT_ARCHIVE_REJECTED"),
        ("manual.pdf", "application/pdf", b"not a pdf", "DOCUMENT_SIGNATURE_INVALID"),
    ],
)
def test_admission_rejects_type_confusion_and_paths(filename, content_type, payload, code):
    with pytest.raises(DocumentAdmissionError) as error:
        validate_pdf_admission(filename, content_type, payload)
    assert error.value.code == code


def test_admission_rejects_size_before_parser_open():
    with pytest.raises(DocumentAdmissionError) as error:
        validate_pdf_admission(
            "manual.pdf",
            "application/pdf",
            b"%PDF-1.7\n%%EOF",
            policy=AdmissionPolicy(max_file_bytes=8),
        )
    assert error.value.code == "DOCUMENT_TOO_LARGE"
    assert error.value.http_status == 413


def test_admission_rejects_encryption_and_pathological_page_geometry():
    with pytest.raises(DocumentAdmissionError) as encrypted:
        validate_pdf_admission("manual.pdf", "application/pdf", _pdf_bytes(encrypted=True))
    assert encrypted.value.code == "DOCUMENT_PDF_ENCRYPTED"

    with pytest.raises(DocumentAdmissionError) as geometry:
        validate_pdf_admission(
            "manual.pdf",
            "application/pdf",
            _pdf_bytes(width=5_000, height=5_000),
            policy=AdmissionPolicy(max_page_area_points=1_000_000),
        )
    assert geometry.value.code == "DOCUMENT_PAGE_GEOMETRY_LIMIT"


def test_admission_rejects_embedded_files():
    document = fitz.open()
    document.new_page()
    document.embfile_add("payload.txt", b"untrusted")
    payload = document.tobytes()
    document.close()

    with pytest.raises(DocumentAdmissionError) as error:
        validate_pdf_admission("manual.pdf", "application/pdf", payload)
    assert error.value.code == "DOCUMENT_EMBEDDED_FILE_REJECTED"


def test_admission_rejects_pdf_active_content():
    document = fitz.open()
    document.new_page()
    document.xref_set_key(
        document.pdf_catalog(),
        "OpenAction",
        "<</S/JavaScript/JS(app.alert(1))>>",
    )
    payload = document.tobytes()
    document.close()

    with pytest.raises(DocumentAdmissionError) as error:
        validate_pdf_admission("manual.pdf", "application/pdf", payload)
    assert error.value.code == "DOCUMENT_ACTIVE_CONTENT_REJECTED"


def test_object_store_read_is_tenant_scoped_and_bounded(monkeypatch):
    class Response:
        def __init__(self, payload: bytes):
            self.payload = payload

        def read(self, amount: int) -> bytes:
            return self.payload[:amount]

        def close(self) -> None:
            pass

        def release_conn(self) -> None:
            pass

    response = Response(b"12345")
    store = SimpleNamespace(client=SimpleNamespace(get_object=lambda *_args: response))
    monkeypatch.setattr(ingest_worker, "ObjectStore", lambda: store)
    monkeypatch.setattr(
        ingest_worker,
        "settings",
        SimpleNamespace(minio_bucket_originals="manuals-originals"),
    )

    with pytest.raises(DocumentAdmissionError, match="DOCUMENT_TOO_LARGE"):
        ingest_worker._read_minio_uri(
            "s3://manuals-originals/tenant-a/sha256/source.pdf",
            tenant_id="tenant-a",
            max_bytes=4,
        )
    with pytest.raises(DocumentAdmissionError, match="DOCUMENT_STORAGE_SCOPE_INVALID"):
        ingest_worker._read_minio_uri(
            "s3://manuals-originals/tenant-b/sha256/source.pdf",
            tenant_id="tenant-a",
            max_bytes=10,
        )


def test_upload_rejects_before_object_store_or_database_mutation(monkeypatch):
    def forbidden_store():
        raise AssertionError("object store must not be initialized for a rejected upload")

    monkeypatch.setattr(api, "ObjectStore", forbidden_store)
    client = TestClient(api.app)
    response = client.post(
        "/documents/upload",
        headers={"Authorization": "Bearer admin-token"},
        files={"files": ("manual.pdf", b"PK\x03\x04archive", "application/pdf")},
    )

    assert response.status_code == 415
    assert response.json()["detail"]["code"] == "DOCUMENT_ARCHIVE_REJECTED"


def test_parser_environment_is_offline_and_drops_service_credentials(monkeypatch):
    monkeypatch.setenv("POSTGRES_DSN", "postgresql://secret")
    monkeypatch.setenv("MINIO_SECRET_KEY", "secret")
    monkeypatch.setenv("FUTURE_SERVICE_CREDENTIAL", "must-not-cross-boundary")
    environment = _sanitized_environment(ParserIsolationPolicy())

    assert environment["HF_HUB_OFFLINE"] == "1"
    assert environment["TRANSFORMERS_OFFLINE"] == "1"
    assert environment["MANUALS_RAG_PARSER_DENY_NETWORK"] == "1"
    assert "POSTGRES_DSN" not in environment
    assert "MINIO_SECRET_KEY" not in environment
    assert "FUTURE_SERVICE_CREDENTIAL" not in environment


def test_isolated_parser_uses_private_workspace_and_validates_protocol(monkeypatch, tmp_path):
    workspaces: list[Path] = []

    class FakeProcess:
        pid = 12345

        def __init__(self, command, **kwargs):
            workspace = Path(kwargs["cwd"])
            workspaces.append(workspace)
            output = Path(command[command.index("--output") + 1])
            output.write_text(
                json.dumps(
                    {
                        "ok": True,
                        "result": {
                            "profile": "standard_manual",
                            "page_count": 1,
                            "docling_artifact": {},
                            "logical_nodes": [],
                            "parse_warnings": [],
                            "quality_score": 0.2,
                        },
                    }
                ),
                encoding="utf-8",
            )

        def wait(self, timeout=None):
            return 0

    monkeypatch.setattr("manuals_rag_parsers.isolated.subprocess.Popen", FakeProcess)
    result = parse_document_isolated(
        "version-1",
        "manual.pdf",
        _pdf_bytes(),
        policy=ParserIsolationPolicy(temp_root=str(tmp_path)),
    )

    assert result.page_count == 1
    assert workspaces and not workspaces[0].exists()


def test_isolated_parser_kills_process_group_on_timeout(monkeypatch, tmp_path):
    killed: list[tuple[int, int]] = []

    class TimedOutProcess:
        pid = 4321

        def __init__(self, *_args, **_kwargs):
            self.waits = 0

        def wait(self, timeout=None):
            self.waits += 1
            if self.waits == 1:
                raise subprocess.TimeoutExpired("parser", timeout)
            return -9

    monkeypatch.setattr("manuals_rag_parsers.isolated.subprocess.Popen", TimedOutProcess)
    monkeypatch.setattr(
        "manuals_rag_parsers.isolated.os.killpg",
        lambda pid, sig: killed.append((pid, sig)),
    )

    with pytest.raises(ParserIsolationError, match="PARSER_TIMEOUT"):
        parse_document_isolated(
            "version-1",
            "manual.pdf",
            _pdf_bytes(),
            policy=ParserIsolationPolicy(temp_root=str(tmp_path), timeout_seconds=0.01),
        )
    assert killed == [(4321, 9)]
    assert not list(tmp_path.iterdir())


def test_unexpected_parser_errors_are_audit_safe():
    secret_error = RuntimeError("source text and /sensitive/cache/path")
    assert safe_failure_text(secret_error) == (
        "DOCUMENT_PROCESSING_FAILED: Document processing failed in an isolated parser."
    )
    isolated = ParserIsolationError("PARSER_TIMEOUT", "Isolated parser exceeded its wall-clock deadline.")
    assert safe_failure_text(isolated) == str(isolated)
