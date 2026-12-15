"""Pre-admission safeguards for UI-triggered ingestion targets."""

from __future__ import annotations


EXISTING_DOCUMENT_REINGEST = "existing_document_reingest"
ISOLATED_CANARY = "isolated_canary"
NEW_DOCUMENT_UPLOAD = "new_document_upload"


class IngestionTargetError(ValueError):
    """Raised when an ingestion request does not identify a safe target."""


def validate_ui_ingestion_target(*, document_ids: list[str], target_intent: str | None) -> str:
    """Validate the target contract before any upstream run is queued.

    Existing-document workflows remain supported, but must say so explicitly.
    An isolated canary cannot select an existing document ID: it must first use
    an upload/versioning workflow that creates an isolated identity.
    """
    intent = str(target_intent or "").strip()
    ids = [str(value).strip() for value in document_ids if str(value).strip()]
    if intent not in {EXISTING_DOCUMENT_REINGEST, ISOLATED_CANARY}:
        raise IngestionTargetError(
            "target_intent is required and must be existing_document_reingest or isolated_canary"
        )
    if intent == ISOLATED_CANARY and ids:
        raise IngestionTargetError(
            "isolated_canary cannot select an existing document_id; create an isolated document/version first"
        )
    if intent == EXISTING_DOCUMENT_REINGEST and not ids:
        raise IngestionTargetError("existing_document_reingest requires at least one document_id")
    return intent


def validate_upload_target(
    *,
    corpus_id: str,
    target_intent: str | None,
    corpus_exists: bool,
    duplicate_source_in_corpus: bool = False,
) -> str:
    """Validate upload identity before object or database writes."""
    intent = str(target_intent or "").strip()
    if intent not in {NEW_DOCUMENT_UPLOAD, ISOLATED_CANARY}:
        raise IngestionTargetError(
            "target_intent is required and must be new_document_upload or isolated_canary"
        )
    if not str(corpus_id or "").strip():
        raise IngestionTargetError("corpus_id is required before upload admission")
    if intent == ISOLATED_CANARY and (corpus_exists or duplicate_source_in_corpus):
        raise IngestionTargetError(
            "isolated_canary requires a new corpus and source identity; existing corpus/document/version targets are rejected"
        )
    return intent
