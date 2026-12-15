import json
from urllib.error import HTTPError

import pytest

from manuals_rag_inference import agent_link_client


class _Response:
    def __init__(self, payload):
        self._payload = json.dumps(payload).encode()

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def read(self, _limit):
        return self._payload


def test_call_requires_managed_https_and_known_action():
    with pytest.raises(ValueError, match="Managed HTTPS"):
        agent_link_client.call("http://gateway.example", "token", "availability")

    with pytest.raises(ValueError, match="Unsupported owner action"):
        agent_link_client.call("https://gateway.example", "token", "arbitrary")


def test_call_posts_owner_action_and_returns_object(monkeypatch):
    captured = {}

    def fake_urlopen(request, timeout):
        captured["url"] = request.full_url
        captured["method"] = request.get_method()
        captured["body"] = json.loads(request.data.decode())
        captured["timeout"] = timeout
        return _Response({"ok": True})

    monkeypatch.setattr(agent_link_client, "urlopen", fake_urlopen)

    result = agent_link_client.call(
        "https://gateway.example/",
        "secret",
        "send",
        {"message": "hello"},
    )

    assert result == {"ok": True}
    assert captured == {
        "url": "https://gateway.example/v1/agent-link/send",
        "method": "POST",
        "body": {"message": "hello"},
        "timeout": 20,
    }


def test_availability_404_fails_closed(monkeypatch):
    def fake_urlopen(_request, timeout):
        raise HTTPError("https://gateway.example", 404, "not found", {}, None)

    monkeypatch.setattr(agent_link_client, "urlopen", fake_urlopen)

    assert agent_link_client.call("https://gateway.example", "secret", "availability") == {"enabled": False}


def test_call_rejects_oversized_and_non_object_responses(monkeypatch):
    class _LargeResponse(_Response):
        def read(self, _limit):
            return b"x" * 1_000_001

    monkeypatch.setattr(agent_link_client, "urlopen", lambda *_args, **_kwargs: _LargeResponse({}))
    with pytest.raises(ValueError, match="Response too large"):
        agent_link_client.call("https://gateway.example", "secret", "messages")

    monkeypatch.setattr(agent_link_client, "urlopen", lambda *_args, **_kwargs: _Response(["not", "object"]))
    with pytest.raises(ValueError, match="Response object required"):
        agent_link_client.call("https://gateway.example", "secret", "messages")
