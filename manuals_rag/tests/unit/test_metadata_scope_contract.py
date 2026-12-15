from manuals_rag_parsers.metadata_scope_contract import applicability_state, validate_metadata_scope


def _metadata(**overrides):
    value = {
        "metadata_claims": [],
        "firmware_applicability": [],
        "software_applicability": [],
    }
    value.update(overrides)
    return value


def test_parent_product_scope_requires_identity_and_matches_expected_parent():
    assert any(i.code == "parent_product_empty" for i in validate_metadata_scope(_metadata(parent_product={}), parent_product="CV-X"))
    assert any(i.code == "parent_product_mismatch" for i in validate_metadata_scope(_metadata(parent_product={"value": "LJ-X"}), parent_product="CV-X"))
    assert not validate_metadata_scope(_metadata(parent_product={"value": "CV-X"}), parent_product="CV-X")


def test_primary_and_accessory_claims_keep_product_hierarchy_explicit():
    issues = validate_metadata_scope(_metadata(metadata_claims=[
        {"kind": "product_model", "relation": "primary_product"},
        {"kind": "part_number", "relation": "accessory_for"},
    ]))
    assert {i.code for i in issues} == {"primary_product_ungrounded", "accessory_scope_missing"}


def test_document_revision_cannot_be_relabelled_as_applicability():
    issues = validate_metadata_scope(_metadata(metadata_claims=[
        {"kind": "document_revision", "type": "hardware", "relation": "applies_to", "claim_type": "applicability"}
    ]))
    assert any(i.code == "revision_applicability_conflation" for i in issues)


def test_firmware_and_software_versions_require_typed_applicability():
    issues = validate_metadata_scope(_metadata(metadata_claims=[
        {"kind": "firmware_version", "relation": "mentioned"},
        {"kind": "software_version", "type": "software", "relation": "compatible_with"},
    ]))
    assert {i.code for i in issues} == {"version_type_missing", "version_relation_invalid"}


def test_applicability_states_distinguish_absent_unknown_ambiguous_and_confirmed():
    assert applicability_state(_metadata(), "firmware") == "absent"
    assert applicability_state(_metadata(firmware_applicability=[{"type": "hardware", "state": "unknown"}]), "firmware") == "unknown"
    assert applicability_state(_metadata(firmware_applicability=[{"type": "hardware", "state": "ambiguous"}]), "firmware") == "ambiguous"
    assert applicability_state(_metadata(firmware_applicability=[{
        "type": "hardware", "version": ">=2", "relation": "applies_to", "verification_status": "confirmed", "grounded": True
    }]), "firmware") == "confirmed"


def test_applicability_records_reject_untyped_or_malformed_values():
    issues = validate_metadata_scope(_metadata(firmware_applicability=[{"version": ">=2", "relation": "applies_to"}]))
    assert {i.code for i in issues} == {"applicability_type_invalid"}


def test_claim_and_applicability_provenance_cannot_leak_between_versions():
    metadata = _metadata(
        metadata_claims=[{"kind": "product_model", "relation": "mentioned", "source_document_id": "other"}],
        firmware_applicability=[{"type": "hardware", "source_document_id": "doc", "document_version_id": "old"}],
    )
    issues = validate_metadata_scope(metadata, source_document_id="doc", document_version_id="new")
    assert sum(i.code == "cross_document_leakage" for i in issues) == 2
