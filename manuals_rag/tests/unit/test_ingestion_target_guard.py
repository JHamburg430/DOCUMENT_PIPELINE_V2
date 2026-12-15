from __future__ import annotations

import pytest

from manuals_rag_common.ingestion_target import (
    EXISTING_DOCUMENT_REINGEST,
    ISOLATED_CANARY,
    NEW_DOCUMENT_UPLOAD,
    IngestionTargetError,
    validate_ui_ingestion_target,
)


def test_existing_document_workflow_requires_explicit_intent():
    assert validate_ui_ingestion_target(
        document_ids=["existing-doc"],
        target_intent=EXISTING_DOCUMENT_REINGEST,
    ) == EXISTING_DOCUMENT_REINGEST

    with pytest.raises(IngestionTargetError, match="target_intent is required"):
        validate_ui_ingestion_target(document_ids=["existing-doc"], target_intent=None)


def test_isolated_canary_rejects_existing_document_selection_before_queueing():
    with pytest.raises(IngestionTargetError, match="cannot select an existing document_id"):
        validate_ui_ingestion_target(
            document_ids=["existing-doc"],
            target_intent=ISOLATED_CANARY,
        )


def test_existing_document_intent_requires_a_document_id():
    with pytest.raises(IngestionTargetError, match="requires at least one document_id"):
        validate_ui_ingestion_target(document_ids=[], target_intent=EXISTING_DOCUMENT_REINGEST)


def test_isolated_upload_rejects_existing_corpus_before_any_write():
    from manuals_rag_common.ingestion_target import validate_upload_target

    with pytest.raises(IngestionTargetError, match="existing corpus/document/version"):
        validate_upload_target(
            corpus_id="manuals_prod_smoke",
            target_intent=ISOLATED_CANARY,
            corpus_exists=True,
        )


def test_isolated_upload_rejects_duplicate_source_identity_before_any_write():
    from manuals_rag_common.ingestion_target import validate_upload_target

    with pytest.raises(IngestionTargetError, match="existing corpus/document/version"):
        validate_upload_target(
            corpus_id="new-canary-corpus",
            target_intent=ISOLATED_CANARY,
            corpus_exists=False,
            duplicate_source_in_corpus=True,
        )


def test_new_document_upload_remains_explicitly_supported():
    from manuals_rag_common.ingestion_target import validate_upload_target

    assert validate_upload_target(
        corpus_id="new-corpus",
        target_intent=NEW_DOCUMENT_UPLOAD,
        corpus_exists=False,
    ) == NEW_DOCUMENT_UPLOAD
