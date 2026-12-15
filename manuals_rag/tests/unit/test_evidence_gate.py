from manuals_rag_answering import evidence_gate


def _input(answer_text: str, passage: str, *, chunk_id: str = "source-1"):
    citation = {"chunk_id": chunk_id, "document_id": "manual-1", "pages": [1], "quote_span": None}
    answer = {
        "answer": answer_text, "confidence": "high", "citations": [citation],
        "used_documents": [{"document_id": "manual-1"}], "warnings": [],
        "insufficient_evidence": False,
    }
    observations = [{"tool": "manuals_rag", "result": {
        "answer": answer_text, "insufficient_evidence": False, "citations": [citation],
        "evidence_results": [{"chunk_id": chunk_id, "source_document_id": "manual-1", "content": passage, "pages": [1]}],
    }}]
    return answer, observations


def test_gate_rejects_wrong_torque_from_cited_manual(monkeypatch):
    answer, observations = _input(
        "The IV4-400CA M3 mounting torque is 0.2 to 0.3 N·m.",
        "IV4-400CA M3 mounting hole tightening torque: 0.5 to 0.7 N·m.",
    )
    monkeypatch.setattr(evidence_gate, "chat_json", lambda **_kw: (_ for _ in ()).throw(AssertionError("must not call model")))
    result = evidence_gate.gate_agent_answer("What is the mounting torque?", answer, observations)
    assert result["insufficient_evidence"] is True
    assert result["citations"] == []
    assert "0.2" not in result["answer"]


def test_gate_rejects_wrong_per_unit_scope_even_when_total_appears(monkeypatch):
    answer, observations = _input(
        "One CA-E100 unit connects four cameras per CA-E100.",
        "2 color/monochrome cameras per CA-E100, up to 4 cameras via a maximum of 2 units.",
    )
    monkeypatch.setattr(evidence_gate, "chat_json", lambda **_kw: (_ for _ in ()).throw(AssertionError("must not call model")))
    result = evidence_gate.gate_agent_answer("How many cameras can one CA-E100 connect?", answer, observations)
    assert result["insufficient_evidence"] is True
    assert result["evidence_gate"]["reason"] == "per-unit quantity is absent from cited passages"


def test_gate_rejects_one_unit_wording_when_two_units_make_the_total(monkeypatch):
    answer, observations = _input(
        "In the XG-X2802, one optional CA-E100 unit can connect four cameras.",
        "XG-X2802: 2 color/monochrome cameras per CA-E100, up to 4 cameras via a maximum of 2 units.",
    )
    monkeypatch.setattr(evidence_gate, "chat_json", lambda **_kw: (_ for _ in ()).throw(AssertionError("must not call model")))
    result = evidence_gate.gate_agent_answer("How many cameras can one CA-E100 connect in XG-X2802?", answer, observations)
    assert result["insufficient_evidence"] is True
    assert result["evidence_gate"]["reason"] == "per-unit quantity is absent from cited passages"


def test_gate_accepts_correct_one_unit_count_with_scoped_table_row(monkeypatch):
    passage = "XG-X2802: 2 color/monochrome cameras per CA-E100, up to 4 cameras via a maximum of 2 units."
    answer, observations = _input("In the XG-X2802, one CA-E100 unit can connect 2 cameras.", passage)
    monkeypatch.setattr(evidence_gate, "chat_json", lambda **_kw: ({
        "supported": True, "complete": True, "unsupported_claims": [], "missing_requirements": [],
        "evidence_quotes": [{"chunk_id": "source-1", "quote": passage}],
    }, ""))
    result = evidence_gate.gate_agent_answer("How many cameras can one CA-E100 connect in XG-X2802?", answer, observations)
    assert result["evidence_gate"]["status"] == "accepted"


def test_gate_rejects_incomplete_answer_despite_exact_passage(monkeypatch):
    passage = "Rated input voltage: 85 to 264 VAC, 47 to 63 Hz, 110 to 370 VDC. Rated output voltage: 24 VDC."
    answer, observations = _input("CA-U5 output voltage is 24 VDC.", passage)
    monkeypatch.setattr(evidence_gate, "chat_json", lambda **_kw: ({
        "supported": True, "complete": False, "unsupported_claims": [],
        "missing_requirements": ["AC and DC input ranges"],
        "evidence_quotes": [{"chunk_id": "source-1", "quote": "Rated output voltage: 24 VDC"}],
    }, ""))
    result = evidence_gate.gate_agent_answer("What are the input ranges and output voltage?", answer, observations)
    assert result["insufficient_evidence"] is True
    assert result["citations"] == []


def test_gate_accepts_cited_complete_answer(monkeypatch):
    passage = "The 24 VDC supply connects to terminals 1 and 2."
    answer, observations = _input("Connect the 24 VDC supply to terminals 1 and 2.", passage)
    monkeypatch.setattr(evidence_gate, "chat_json", lambda **_kw: ({
        "supported": True, "complete": True, "unsupported_claims": [], "missing_requirements": [],
        "evidence_quotes": [{"chunk_id": "source-1", "quote": passage}],
    }, ""))
    result = evidence_gate.gate_agent_answer("Where does the 24 VDC supply connect?", answer, observations)
    assert result["evidence_gate"]["status"] == "accepted"
    assert result["evidence_gate"]["verifier"]["status"] == "checked"
    assert result["evidence_gate"]["verifier"]["normalized_verdict"]["supported"] is True
    assert len(result["evidence_gate"]["verifier"]["passage_sha256"]["source-1"]) == 64
    assert result["insufficient_evidence"] is False
    assert result["citations"] == answer["citations"]


def test_gate_normalizes_single_object_verdict_array(monkeypatch):
    passage = "Use a wire with 80°C or higher temperature rating."
    answer, observations = _input("Use a wire rated 80°C or higher.", passage)
    monkeypatch.setattr(evidence_gate, "chat_json", lambda **_kw: ([{
        "supported": True, "complete": True, "unsupported_claims": [], "missing_requirements": [],
        "evidence_quotes": [{"chunk_id": "source-1", "quote": passage}],
    }], ""))
    result = evidence_gate.gate_agent_answer("What temperature rating is required?", answer, observations)
    assert result["evidence_gate"]["status"] == "accepted"
    assert result["evidence_gate"]["verifier"]["verdict_shape_recovery"] == "single_object_array"


def test_gate_recovers_scope_only_verifier_false_negative(monkeypatch):
    passage = "Use a wire with 80°C or higher temperature rating."
    answer, observations = _input("Use a wire with an 80°C or higher temperature rating.", passage)
    monkeypatch.setattr(evidence_gate, "chat_json", lambda **_kw: ({
        "supported": False, "complete": False, "unsupported_claims": [],
        "missing_requirements": ["Confirm whether this applies to the selected product series."],
        "evidence_quotes": [{"chunk_id": "source-1", "quote": passage}],
    }, ""))
    result = evidence_gate.gate_agent_answer("What temperature rating is required for the selected product?", answer, observations)
    assert result["evidence_gate"]["status"] == "accepted"
    assert result["evidence_gate"]["verifier"]["semantic_recovery"] == "scope_only_gap"


def test_gate_does_not_recover_missing_compound_requirement(monkeypatch):
    passage = "Rated input voltage: 85 to 264 VAC. Rated output voltage: 24 VDC."
    answer, observations = _input("The output voltage is 24 VDC.", passage)
    monkeypatch.setattr(evidence_gate, "chat_json", lambda **_kw: ({
        "supported": True, "complete": False, "unsupported_claims": [],
        "missing_requirements": ["The AC input range is missing."],
        "evidence_quotes": [{"chunk_id": "source-1", "quote": passage}],
    }, ""))
    result = evidence_gate.gate_agent_answer("What are the input range and output voltage?", answer, observations)
    assert result["insufficient_evidence"] is True
    assert result["evidence_gate"]["reason"] == "unsupported claim or unanswered requirement"


def test_gate_recovers_verifier_paraphrase_from_controller_exact_quote(monkeypatch):
    passage = "Remedy: Check the PLC connection and settings. Disable PLC-Link if it is not used."
    answer, observations = _input("Check the PLC connection and settings; disable PLC-Link if unused.", passage)
    observations[0]["result"]["retrieval_trace"] = {
        "sufficient": True,
        "verification_facets": [{
            "facet_id": "corrective_action",
            "required": True,
            "status": "confirmed",
            "evidence_chunk_ids": ["source-1"],
            "evidence": [{"chunk_id": "source-1", "quote": passage}],
        }],
    }
    monkeypatch.setattr(evidence_gate, "chat_json", lambda **_kw: ({
        "supported": True, "complete": True, "unsupported_claims": [], "missing_requirements": [],
        # Deliberately paraphrased: the semantic verdict is positive but the
        # evaluator did not obey the verbatim-quote contract.
        "evidence_quotes": [{"chunk_id": "source-1", "quote": "The remedy is to check PLC settings and turn off PLC-Link."}],
    }, ""))
    result = evidence_gate.gate_agent_answer("What should I check for the PLC error?", answer, observations)
    assert result["evidence_gate"]["status"] == "accepted"
    assert result["evidence_gate"]["verifier"]["quote_recovery"]["status"] == "controller_exact_quote"


def test_gate_normalizes_extracted_control_glyphs_and_passes_source_context(monkeypatch):
    passage = "W500 master addition calibration: press and hold the [SET] and [\uf071] buttons."
    answer, observations = _input("Press and hold the [SET] and [symbol] buttons.", passage)
    observations[0]["result"]["evidence_results"][0].update({
        "title": "LR-W500 instruction manual",
        "metadata": {"source_filename": "LR-W500_manual.pdf", "product_model": "W500"},
        "section_path": ["950"],
        "pages": [2],
    })
    answer["citations"][0]["pages"] = [2]
    observations[0]["result"]["citations"][0]["pages"] = [2]
    captured = {}
    def verify(**kwargs):
        captured["messages"] = kwargs["messages"]
        return ({
            "supported": True, "complete": True, "unsupported_claims": [], "missing_requirements": [],
            "evidence_quotes": [{"chunk_id": "source-1", "quote": "press and hold the [SET] and [\ufffd] buttons"}],
        }, "")
    monkeypatch.setattr(evidence_gate, "chat_json", verify)
    result = evidence_gate.gate_agent_answer("How do I perform master addition calibration on the W500 sensor?", answer, observations)
    assert result["evidence_gate"]["status"] == "accepted"
    assert "LR-W500_manual.pdf" in captured["messages"][1]["content"]


def test_normalized_quote_accepts_pdf_delimiter_spacing():
    assert evidence_gate._normalized("EXW (When 'Currently Valid Execute No.' is '1'") in evidence_gate._normalized(
        "EXW (When 'Currently Valid Execute No.' is '1' )"
    )


def test_gate_never_accepts_a_pooled_citation_without_a_passage(monkeypatch):
    answer, observations = _input("Connect to terminal 1.", "Connect to terminal 1.")
    answer["citations"].append({"chunk_id": "unseen", "document_id": "manual-1"})
    monkeypatch.setattr(evidence_gate, "chat_json", lambda **_kw: (_ for _ in ()).throw(AssertionError("must not call model")))
    result = evidence_gate.gate_agent_answer("Where does it connect?", answer, observations)
    assert result["insufficient_evidence"] is True
    assert result["evidence_gate"]["reason"] == "citation has no matching retrieved passage"


def test_gate_fails_closed_when_verifier_unavailable(monkeypatch):
    answer, observations = _input("Connect to terminal 1.", "Connect to terminal 1.")
    monkeypatch.setattr(evidence_gate, "chat_json", lambda **_kw: (_ for _ in ()).throw(TimeoutError()))
    result = evidence_gate.gate_agent_answer("Where does it connect?", answer, observations)
    assert result["insufficient_evidence"] is True
    assert result["evidence_gate"]["reason"] == "verifier unavailable or malformed"
    assert result["evidence_gate"]["verifier"]["status"] == "unchecked"
    assert result["evidence_gate"]["verifier"]["error"].startswith("TimeoutError:")


def test_gate_rejects_passage_for_different_model(monkeypatch):
    # Exact class of the live case-018 miss: XG-X2702/2502/2202 table row
    # cited for a question explicitly scoped to XG-X2802.
    answer, observations = _input(
        "One CA-E100 in the XG-X2802 connects up to four cameras.",
        "Column headers: XG-X2702 > XG-X2502 > XG-X2202 > 2 color/monochrome cameras; "
        "a maximum of four are connectable by connecting one optional CA-E100.",
    )
    monkeypatch.setattr(evidence_gate, "chat_json", lambda **_kw: (_ for _ in ()).throw(AssertionError("must not call model")))
    result = evidence_gate.gate_agent_answer("How many cameras does one CA-E100 support in XG-X2802?", answer, observations)
    assert result["insufficient_evidence"] is True
    assert result["evidence_gate"]["reason"] == "requested model is absent from cited passages"
