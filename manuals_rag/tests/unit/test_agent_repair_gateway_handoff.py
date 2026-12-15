from scripts import agent_repair_gateway_handoff as handoff


def test_gateway_json_treats_empty_or_non_json_describe_as_no_session():
    assert handoff._gateway_json("") == {}
    assert handoff._gateway_json("session not found") == {}


def test_gateway_json_preserves_existing_session_payload():
    assert handoff._gateway_json('{"session": {"key": "agent:main:manuals-repair:x"}}')["session"]["key"] == "agent:main:manuals-repair:x"
