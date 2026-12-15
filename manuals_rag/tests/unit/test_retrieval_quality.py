from types import SimpleNamespace

from manuals_rag_evals.retrieval_quality import content_quality_flags, summarize_result_quality


def test_content_quality_flags_preserves_technical_values_and_scores_signal():
    result = content_quality_flags(
        title="Output voltage",
        section_path=["Specifications"],
        content="The controller accepts 24 VDC at 2 A and supports the field wiring procedure.",
        chunk_type="spec_record",
    )

    assert result["has_value"] is True
    assert result["low_information"] is False
    assert result["structured_low_information"] is False
    assert result["technical_signal_score"] > 0.8
    assert result["text_sample"].startswith("Output voltage Specifications")


def test_content_quality_flags_rejects_contact_and_asset_noise():
    result = content_quality_flags(
        content="Visit https://example.invalid/manual.gif or call toll free 1-800-555-0100.",
        chunk_type="atomic_text",
    )

    assert result["url_like"] is True
    assert result["asset_like"] is True
    assert result["contact_like"] is True
    assert result["low_information"] is True
    assert result["technical_signal_score"] < 0


def test_summarize_result_quality_reads_result_metadata_and_section_path():
    result = SimpleNamespace(
        content="Do not connect cables while power is applied.",
        title="Safety",
        section_path=["Installation"],
        metadata={"chunk_type": "warning_record"},
    )

    summary = summarize_result_quality(result)

    assert summary["structured_low_information"] is False
    assert summary["technical_signal_score"] > 0
