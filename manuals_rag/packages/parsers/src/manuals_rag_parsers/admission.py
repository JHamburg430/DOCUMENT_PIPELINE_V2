"""Fail-closed admission checks for untrusted ingestion inputs.

The checks in this module deliberately run both before object persistence and
again in the ingestion worker.  Object-store metadata and browser-provided MIME
types are hints, never authority.  Expensive content extraction remains in the
resource-limited parser child process.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import PurePath

import fitz


PDF_CONTENT_TYPES = frozenset({"application/pdf", "application/x-pdf", "application/octet-stream"})
ARCHIVE_SIGNATURES = (
    b"PK\x03\x04",  # zip / OOXML
    b"PK\x05\x06",
    b"PK\x07\x08",
    b"\x1f\x8b",  # gzip
    b"Rar!\x1a\x07",  # rar
    b"7z\xbc\xaf\x27\x1c",  # 7zip
)
ACTIVE_PDF_TOKENS = (
    b"/JavaScript",
    b"/JS",
    b"/Launch",
    b"/EmbeddedFile",
    b"/RichMedia",
    b"/XFA",
)


@dataclass(frozen=True)
class AdmissionPolicy:
    max_file_bytes: int = 100 * 1024 * 1024
    max_pages: int = 2_000
    max_pdf_objects: int = 250_000
    max_page_dimension_points: float = 20_000.0
    max_page_area_points: float = 100_000_000.0
    max_images_per_page: int = 1_000
    max_total_images: int = 25_000
    max_filename_bytes: int = 255
    reject_active_content: bool = True


@dataclass(frozen=True)
class AdmissionReport:
    media_type: str
    page_count: int
    pdf_objects: int
    image_references: int
    file_size_bytes: int


class DocumentAdmissionError(ValueError):
    """Expected rejection whose text is safe to persist and return to callers."""

    def __init__(self, code: str, public_message: str, *, http_status: int = 422) -> None:
        self.code = code
        self.public_message = public_message
        self.http_status = http_status
        super().__init__(f"{code}: {public_message}")


def _reject(code: str, message: str, *, http_status: int = 422) -> None:
    raise DocumentAdmissionError(code, message, http_status=http_status)


def _validate_filename(filename: str, policy: AdmissionPolicy) -> None:
    if not filename or "\x00" in filename:
        _reject("DOCUMENT_FILENAME_INVALID", "Document filename is invalid.", http_status=400)
    if len(filename.encode("utf-8", errors="replace")) > policy.max_filename_bytes:
        _reject("DOCUMENT_FILENAME_TOO_LONG", "Document filename exceeds the configured limit.", http_status=400)
    # Reject rather than normalize path components: a filename is a label, not
    # a path.  This also covers Windows separators on Linux.
    if filename != PurePath(filename).name or "/" in filename or "\\" in filename:
        _reject("DOCUMENT_FILENAME_INVALID", "Document filename must not contain path components.", http_status=400)
    if os.path.splitext(filename)[1].casefold() != ".pdf":
        _reject("DOCUMENT_TYPE_UNSUPPORTED", "Only PDF documents are accepted.", http_status=415)


def _validate_declared_type(content_type: str | None) -> None:
    normalized = (content_type or "application/octet-stream").split(";", 1)[0].strip().casefold()
    if normalized not in PDF_CONTENT_TYPES:
        _reject("DOCUMENT_TYPE_UNSUPPORTED", "Declared media type is not an accepted PDF type.", http_status=415)


def _looks_like_pdf(data: bytes) -> bool:
    # A PDF header is required at byte zero.  Permitting an arbitrary prefix is
    # useful for damaged legacy files but creates a polyglot-admission gap.
    return data.startswith(b"%PDF-")


def validate_pdf_admission(
    filename: str,
    content_type: str | None,
    data: bytes,
    *,
    policy: AdmissionPolicy | None = None,
) -> AdmissionReport:
    """Validate an untrusted PDF without extracting or rendering its content."""

    policy = policy or AdmissionPolicy()
    _validate_filename(filename, policy)
    _validate_declared_type(content_type)
    if not data:
        _reject("DOCUMENT_EMPTY", "Document is empty.", http_status=400)
    if len(data) > policy.max_file_bytes:
        _reject("DOCUMENT_TOO_LARGE", "Document exceeds the configured byte limit.", http_status=413)
    if any(data.startswith(signature) for signature in ARCHIVE_SIGNATURES):
        _reject("DOCUMENT_ARCHIVE_REJECTED", "Archive inputs are not accepted.", http_status=415)
    if not _looks_like_pdf(data):
        _reject("DOCUMENT_SIGNATURE_INVALID", "Document does not have a valid PDF signature.", http_status=415)
    if b"%%EOF" not in data[-4096:]:
        _reject("DOCUMENT_PDF_TRUNCATED", "PDF end marker is missing.")

    try:
        pdf = fitz.open(stream=data, filetype="pdf")
    except Exception as exc:
        raise DocumentAdmissionError(
            "DOCUMENT_PDF_INVALID",
            "Document could not be opened as a valid PDF.",
        ) from exc

    try:
        if pdf.needs_pass or pdf.is_encrypted:
            _reject("DOCUMENT_PDF_ENCRYPTED", "Encrypted or password-protected PDFs are not accepted.")
        page_count = int(pdf.page_count)
        if page_count < 1:
            _reject("DOCUMENT_PDF_NO_PAGES", "PDF contains no pages.")
        if page_count > policy.max_pages:
            _reject("DOCUMENT_PAGE_LIMIT", "PDF exceeds the configured page limit.", http_status=413)

        object_count = int(pdf.xref_length())
        if object_count > policy.max_pdf_objects:
            _reject("DOCUMENT_OBJECT_LIMIT", "PDF exceeds the configured object limit.", http_status=413)

        total_images = 0
        for page_index in range(page_count):
            page = pdf.load_page(page_index)
            width = float(page.rect.width)
            height = float(page.rect.height)
            if (
                width <= 0
                or height <= 0
                or width > policy.max_page_dimension_points
                or height > policy.max_page_dimension_points
                or width * height > policy.max_page_area_points
            ):
                _reject("DOCUMENT_PAGE_GEOMETRY_LIMIT", "PDF page geometry exceeds configured limits.", http_status=413)
            image_count = len(page.get_images(full=True))
            if image_count > policy.max_images_per_page:
                _reject("DOCUMENT_PAGE_RESOURCE_LIMIT", "PDF page contains too many image resources.", http_status=413)
            total_images += image_count
            if total_images > policy.max_total_images:
                _reject("DOCUMENT_IMAGE_LIMIT", "PDF contains too many image resources.", http_status=413)

        if pdf.embfile_count() > 0:
            _reject("DOCUMENT_EMBEDDED_FILE_REJECTED", "PDF embedded files are not accepted.")
        if policy.reject_active_content:
            # xref_object returns object dictionaries without inflating stream
            # payloads.  The object-count gate bounds this metadata scan.
            for xref in range(1, object_count):
                try:
                    object_text = pdf.xref_object(xref, compressed=False).encode("latin-1", errors="ignore")
                except Exception:
                    continue
                if any(re.search(rb"(?<![A-Za-z])" + re.escape(token) + rb"(?![A-Za-z])", object_text) for token in ACTIVE_PDF_TOKENS):
                    _reject("DOCUMENT_ACTIVE_CONTENT_REJECTED", "PDF active content is not accepted.")
    finally:
        pdf.close()

    return AdmissionReport(
        media_type="application/pdf",
        page_count=page_count,
        pdf_objects=object_count,
        image_references=total_images,
        file_size_bytes=len(data),
    )


def safe_failure_text(exc: BaseException) -> str:
    """Return a bounded, non-sensitive failure suitable for status storage."""

    if isinstance(exc, DocumentAdmissionError):
        return str(exc)
    code = getattr(exc, "public_code", None)
    message = getattr(exc, "public_message", None)
    if isinstance(code, str) and isinstance(message, str):
        return f"{code}: {message}"
    return "DOCUMENT_PROCESSING_FAILED: Document processing failed in an isolated parser."


def admission_policy_from_settings(settings: object) -> AdmissionPolicy:
    return AdmissionPolicy(
        max_file_bytes=int(getattr(settings, "ingestion_max_file_bytes", 100 * 1024 * 1024)),
        max_pages=int(getattr(settings, "ingestion_max_pages", 2_000)),
        max_pdf_objects=int(getattr(settings, "ingestion_max_pdf_objects", 250_000)),
        max_page_dimension_points=float(
            getattr(settings, "ingestion_max_page_dimension_points", 20_000.0)
        ),
        max_page_area_points=float(
            getattr(settings, "ingestion_max_page_area_points", 100_000_000.0)
        ),
        max_images_per_page=int(getattr(settings, "ingestion_max_images_per_page", 1_000)),
        max_total_images=int(getattr(settings, "ingestion_max_total_images", 25_000)),
    )
