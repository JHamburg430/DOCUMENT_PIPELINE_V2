from __future__ import annotations

import pytest


def test_haystack_pipeline_metadata_builds_and_round_trips():
    pytest.importorskip("haystack")
    from haystack import Pipeline

    from manuals_rag_retrieval.haystack_pipeline import pipeline_metadata

    payload = pipeline_metadata()

    assert payload["id"] == "manuals-rag-haystack-retrieval-v1"
    assert payload["haystack_available"] is True
    assert len(payload["nodes"]) == 9
    assert payload["serialization"]["status"] == "available"
    assert payload["serialization"]["yaml"]
    assert Pipeline.loads(payload["serialization"]["yaml"])


def test_studio_yaml_metadata_is_validated_without_execution():
    pytest.importorskip("haystack")
    from manuals_rag_retrieval.haystack_pipeline import imported_pipeline_metadata

    payload = imported_pipeline_metadata(
        "components: {}\nconnections: []\n",
        "studio-export.yaml",
    )

    assert payload["source"] == "deepset_studio"
    assert payload["filename"] == "studio-export.yaml"
    assert payload["validation"] == {
        "status": "valid",
        "component_count": 0,
        "connection_count": 0,
    }
    assert payload["serialization"]["yaml"].startswith("components:")
