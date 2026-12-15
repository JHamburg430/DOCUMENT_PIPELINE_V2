from __future__ import annotations

import hashlib
import json

import fitz
import pytest

from manuals_rag_parsers.docling_parser import replay_docling_artifact


def _pdf_bytes() -> bytes:
    document = fitz.open()
    for page_number, text in enumerate(("INTRODUCTION\nAlpha", "SPECIFICATIONS\nVoltage: 24 V"), start=1):
        page = document.new_page()
        page.insert_text((72, 72), text)
    try:
        return document.tobytes()
    finally:
        document.close()


def _artifact() -> dict:
    return {
        "parser": "docling_batched",
        "source_filename": "sample.pdf",
        "original_page_count": 2,
        "batch_count": 2,
        "batches": [
            {
                "page_range": [1, 1],
                "document": {
                    "texts": [
                        {"text": "INTRODUCTION", "prov": [{"page_no": 1}]},
                        {"text": "Alpha", "prov": [{"page_no": 1}]},
                    ],
                    "tables": [],
                },
            },
            {
                "page_range": [2, 2],
                "document": {
                    "texts": [
                        {"text": "SPECIFICATIONS", "prov": [{"page_no": 1}]},
                        {"text": "Voltage: 24 V", "prov": [{"page_no": 1}]},
                    ],
                    "tables": [],
                },
            },
        ],
    }


def test_replay_reconstructs_logical_nodes_and_records_provenance():
    data = _pdf_bytes()
    result = replay_docling_artifact(
        "version-1",
        "sample.pdf",
        data,
        _artifact(),
        expected_source_sha256=hashlib.sha256(data).hexdigest(),
        expected_page_count=2,
    )

    assert result.page_count == 2
    assert [node.page_from for node in result.logical_nodes] == [1, 1, 2, 2]
    assert all(node.document_version_id == "version-1" for node in result.logical_nodes)
    assert result.docling_artifact["replay"] == {
        "mode": "retained_docling_artifact",
        "source_sha256": hashlib.sha256(data).hexdigest(),
        "artifact_input_sha256": hashlib.sha256(
            json.dumps(_artifact(), sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        ).hexdigest(),
        "source_page_count": 2,
        "batch_manifest_validated": True,
        "logical_node_count_validated": False,
        "inference_performed": False,
    }


@pytest.mark.parametrize(
    "mutator, expected",
    [
        (lambda artifact: artifact["batches"].__setitem__(1, {**artifact["batches"][1], "page_range": [1, 2]}), "overlap"),
        (lambda artifact: artifact["batches"].__setitem__(1, {**artifact["batches"][1], "page_range": [3, 3]}), "outside"),
        (lambda artifact: (artifact["batches"].pop(), artifact.__setitem__("batch_count", 1)), "incomplete"),
    ],
)
def test_replay_rejects_invalid_page_manifest(mutator, expected):
    data = _pdf_bytes()
    artifact = _artifact()
    mutator(artifact)

    with pytest.raises(ValueError, match=expected):
        replay_docling_artifact("version-1", "sample.pdf", data, artifact)


def test_replay_rejects_source_hash_mismatch():
    with pytest.raises(ValueError, match="SHA-256"):
        replay_docling_artifact(
            "version-1",
            "sample.pdf",
            _pdf_bytes(),
            _artifact(),
            expected_source_sha256="0" * 64,
        )


def test_replay_rejects_logical_node_count_drift():
    data = _pdf_bytes()
    with pytest.raises(ValueError, match="logical-node count"):
        replay_docling_artifact(
            "version-1",
            "sample.pdf",
            data,
            _artifact(),
            expected_logical_node_count=1,
        )


def test_replay_rejects_non_docling_artifact():
    with pytest.raises(ValueError, match="not a Docling"):
        replay_docling_artifact("version-1", "sample.pdf", _pdf_bytes(), {"parser": "pymupdf_fallback"})
