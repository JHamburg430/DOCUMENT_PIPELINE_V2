import json

import httpx
import pytest

from manuals_rag_common import inference_gateway
from manuals_rag_retrieval import embeddings as retrieval_embeddings
from manuals_rag_common import ollama


@pytest.fixture(autouse=True)
def _isolate_inference_route(monkeypatch):
    """Each test opts into its intended direct-gateway or node-broker route."""
    monkeypatch.delenv("INFERENCE_NODE_BROKER_URL", raising=False)
    monkeypatch.delenv("INFERENCE_GATEWAY_URL", raising=False)
    monkeypatch.delenv("INFERENCE_NODE_BROKER_PROTOCOL", raising=False)
    # Never append mocked routing events to the live monitor journal when the
    # suite is executed inside the API container. The dedicated privacy test
    # opts back in with its own temporary file below.
    monkeypatch.delenv("INFERENCE_ROUTING_EVENT_FILE", raising=False)
    monkeypatch.delenv("OLLAMA_EVENT_FILE", raising=False)
    # The client caches the mixed-version broker protocol after its first
    # successful probe.  Keep that production optimization, but do not let
    # one test's explicit OpenAI protocol selection leak into another test.
    monkeypatch.setattr(inference_gateway, "_NODE_BROKER_PROTOCOL", None)


def test_gateway_client_builds_application_aware_request(monkeypatch):
    captured = {}

    class Response:
        def raise_for_status(self): return None
        def json(self): return {"routing": {"node_id": "gpu-a"}, "response": {"message": {"content": "{}"}}}

    class Client:
        def __init__(self, **kwargs): captured["client"] = kwargs
        def __enter__(self): return self
        def __exit__(self, *args): return None
        def post(self, path, **kwargs): captured["request"] = (path, kwargs); return Response()

    monkeypatch.setenv("INFERENCE_GATEWAY_URL", "http://gateway")
    monkeypatch.setenv("INFERENCE_GATEWAY_TOKEN", "token")
    monkeypatch.setenv("INFERENCE_APPLICATION_TOKEN", "application-secret")
    monkeypatch.setenv("INFERENCE_APPLICATION", "provis_employee_agent")
    monkeypatch.setenv("INFERENCE_MODEL_CATALOG_JSON", json.dumps({"qwen3.5:9b": {"size_bytes": 10, "min_vram_mb": 8000}}))
    monkeypatch.setattr(inference_gateway.httpx, "Client", Client)
    result = inference_gateway.chat(model="qwen3.5:9b", messages=[], purpose="answer")
    assert result["_inference_routing"]["node_id"] == "gpu-a"
    assert captured["request"][1]["json"]["request"]["application"] == "provis_employee_agent"
    assert captured["request"][1]["headers"]["X-Gateway-Token"] == "token"
    assert captured["request"][1]["headers"]["X-Inference-Application-Token"] == "application-secret"


def test_node_broker_requires_no_gateway_credentials(monkeypatch):
    captured = {}

    class Response:
        def raise_for_status(self): return None
        def json(self): return {"routing": {"node_id": "gpu-a"}, "response": {"message": {"content": "ok"}}}

    class Client:
        def __init__(self, **kwargs): captured["client"] = kwargs
        def __enter__(self): return self
        def __exit__(self, *args): return None
        def post(self, path, **kwargs): captured["request"] = (path, kwargs); return Response()

    monkeypatch.delenv("INFERENCE_GATEWAY_URL", raising=False)
    monkeypatch.delenv("INFERENCE_GATEWAY_TOKEN", raising=False)
    monkeypatch.delenv("INFERENCE_APPLICATION_TOKEN", raising=False)
    monkeypatch.delenv("INFERENCE_MODEL_CATALOG_JSON", raising=False)
    monkeypatch.setenv("INFERENCE_NODE_BROKER_URL", "http://host.docker.internal:8767")
    monkeypatch.setenv("INFERENCE_APPLICATION", "manuals_rag")
    monkeypatch.setattr(inference_gateway.httpx, "Client", Client)

    result = inference_gateway.chat(model="qwen3.5:9b", messages=[], purpose="answer")

    assert result["_inference_transport"] == "local_node_broker"
    path, kwargs = captured["request"]
    assert path == "/v1/node/broker/inference"
    assert kwargs["json"]["request"]["application"] == "manuals_rag"
    assert "headers" not in kwargs


def test_node_broker_uses_current_openai_compatible_routes_after_legacy_404(monkeypatch):
    calls = []

    class Response:
        def __init__(self, status, payload):
            self.status_code = status
            self._payload = payload

        def raise_for_status(self):
            if self.status_code >= 400:
                request = httpx.Request("POST", "http://node" + calls[-1][0])
                raise httpx.HTTPStatusError("not found", request=request, response=httpx.Response(self.status_code, request=request))

        def json(self):
            return self._payload

    class Client:
        def __init__(self, **kwargs): pass
        def __enter__(self): return self
        def __exit__(self, *args): return None
        def post(self, path, **kwargs):
            calls.append((path, kwargs))
            if path == "/v1/node/broker/inference":
                return Response(404, {"detail": "not found"})
            return Response(200, {
                "choices": [{"message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                "_inference_routing": {"node_id": "gpu-a", "placement": {"mode": "multi_gpu"}},
            })

    monkeypatch.setenv("INFERENCE_NODE_BROKER_URL", "http://node")
    monkeypatch.setenv("INFERENCE_APPLICATION", "manuals_rag")
    monkeypatch.setattr(inference_gateway.httpx, "Client", Client)

    result = inference_gateway.chat(model="qwen3.5:9b", messages=[{"role": "user", "content": "Hi"}], purpose="answer")

    assert [path for path, _ in calls] == ["/v1/node/broker/inference", "/v1/chat/completions"]
    assert calls[1][1]["headers"]["X-ProVIS-Application"] == "manuals_rag"
    assert result["message"]["content"] == "ok"
    assert result["_inference_routing"]["placement"]["mode"] == "multi_gpu"


def test_node_broker_routes_embeddings_without_local_ollama_fallback(monkeypatch):
    calls = []

    class Response:
        status_code = 200

        def raise_for_status(self):
            return None

        def json(self):
            if calls[-1][0] == "/v1/embeddings":
                return {
                    "data": [{"embedding": [0.1, 0.2], "index": 0}],
                    "model": "qwen3-embedding:0.6b",
                    "_inference_routing": {"node_id": "gpu-a"},
                }
            return {"detail": "not found"}

    class Client:
        def __init__(self, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        def post(self, path, **kwargs):
            calls.append((path, kwargs))
            return Response()

    monkeypatch.setenv("INFERENCE_NODE_BROKER_URL", "http://node")
    monkeypatch.setenv("INFERENCE_NODE_BROKER_PROTOCOL", "openai")
    monkeypatch.setenv("INFERENCE_APPLICATION", "manuals_rag")
    monkeypatch.setattr(inference_gateway.httpx, "Client", Client)

    result = inference_gateway.embeddings(
        model="qwen3-embedding:0.6b",
        inputs=["manual passage"],
        purpose="retrieval",
    )

    assert [path for path, _ in calls] == ["/v1/embeddings"]
    assert result["embeddings"] == [[0.1, 0.2]]


def test_node_broker_persists_privacy_safe_routing_event(monkeypatch, tmp_path):
    event_file = tmp_path / "routing.jsonl"

    class Response:
        status_code = 200

        def raise_for_status(self):
            return None

        def json(self):
            return {
                "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
                "_inference_routing": {
                    "node_id": "gpu-a",
                    "placement": {"mode": "multi_gpu", "gpu_ids": ["GPU-1"], "backend": "ollama"},
                },
            }

    class Client:
        def __init__(self, **_kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        def post(self, _path, **_kwargs):
            return Response()

    monkeypatch.setenv("INFERENCE_NODE_BROKER_URL", "http://node")
    monkeypatch.setenv("INFERENCE_NODE_BROKER_PROTOCOL", "openai")
    monkeypatch.setenv("OLLAMA_EVENT_FILE", str(event_file))
    monkeypatch.setattr(inference_gateway.httpx, "Client", Client)

    inference_gateway.chat(
        model="qwen3.5:9b",
        messages=[{"role": "user", "content": "private prompt"}],
        purpose="answer",
    )

    event = json.loads(event_file.read_text(encoding="utf-8").splitlines()[-1])
    assert event["kind"] == "inference_routing"
    assert event["operation"] == "chat"
    assert event["routing"]["node_id"] == "gpu-a"
    assert event["routing"]["placement"]["gpu_ids"] == ["GPU-1"]
    assert "private prompt" not in event_file.read_text(encoding="utf-8")


def test_gateway_retries_only_transient_availability_errors(monkeypatch):
    calls = []

    class Response:
        def __init__(self, status):
            self.status_code = status

        def raise_for_status(self):
            if self.status_code >= 400:
                request = httpx.Request("POST", "http://gateway/v1/inference")
                raise httpx.HTTPStatusError("unauthorized", request=request, response=httpx.Response(self.status_code, request=request))

        def json(self):
            return {"routing": {}, "response": {"message": {"content": "ok"}}}

    class Client:
        def post(self, path, **kwargs):
            calls.append(path)
            return Response(503 if len(calls) == 1 else 200)

    monkeypatch.setenv("INFERENCE_GATEWAY_MAX_ATTEMPTS", "2")
    monkeypatch.setenv("INFERENCE_GATEWAY_RETRY_BACKOFF_SECONDS", "0")
    result = inference_gateway._post_json(Client(), "/v1/inference", json_body={})

    assert result["response"]["message"]["content"] == "ok"
    assert calls == ["/v1/inference", "/v1/inference"]


def test_gateway_does_not_retry_authentication_errors(monkeypatch):
    calls = []

    class Client:
        def post(self, path, **kwargs):
            calls.append(path)
            request = httpx.Request("POST", "http://gateway/v1/inference")
            response = httpx.Response(401, request=request)
            return response

    monkeypatch.setenv("INFERENCE_GATEWAY_MAX_ATTEMPTS", "3")
    monkeypatch.setenv("INFERENCE_GATEWAY_RETRY_BACKOFF_SECONDS", "0")

    with pytest.raises(httpx.HTTPStatusError):
        inference_gateway._post_json(Client(), "/v1/inference", json_body={})
    assert calls == ["/v1/inference"]


def test_gateway_client_builds_embedding_request(monkeypatch):
    captured = {}

    class Response:
        def raise_for_status(self): return None
        def json(self): return {"routing": {"node_id": "gpu-b"}, "response": {"embeddings": [[0.1, 0.2]]}}

    class Client:
        def __init__(self, **kwargs): pass
        def __enter__(self): return self
        def __exit__(self, *args): return None
        def post(self, path, **kwargs): captured["request"] = (path, kwargs); return Response()

    monkeypatch.setenv("INFERENCE_GATEWAY_URL", "http://gateway")
    monkeypatch.setenv("INFERENCE_MODEL_CATALOG_JSON", json.dumps({"qwen3-embedding:0.6b": {"size_bytes": 10, "min_vram_mb": 1000}}))
    monkeypatch.setattr(inference_gateway.httpx, "Client", Client)
    result = inference_gateway.embeddings(model="qwen3-embedding:0.6b", inputs=["hello"], purpose="retrieval")
    assert result["embeddings"] == [[0.1, 0.2]]
    assert captured["request"][1]["json"]["operation"] == "embeddings"
    assert captured["request"][1]["json"]["request"]["required_capabilities"] == ["embeddings"]


def test_gateway_client_builds_generate_request(monkeypatch):
    captured = {}

    class Response:
        def raise_for_status(self): return None
        def json(self): return {"routing": {"node_id": "gpu-c"}, "response": {"response": "generated"}}

    class Client:
        def __init__(self, **kwargs): pass
        def __enter__(self): return self
        def __exit__(self, *args): return None
        def post(self, path, **kwargs): captured["request"] = (path, kwargs); return Response()

    monkeypatch.setenv("INFERENCE_GATEWAY_URL", "http://gateway")
    monkeypatch.setenv("INFERENCE_GATEWAY_TOKEN", "token")
    monkeypatch.setenv("INFERENCE_MODEL_CATALOG_JSON", json.dumps({
        "qwen3.5:27b": {
            "size_bytes": 27,
            "min_vram_mb": 16000,
            "context_vram_mb_per_1k": 120,
            "capabilities": ["chat"],
        },
    }))
    monkeypatch.setattr(inference_gateway.httpx, "Client", Client)
    result = inference_gateway.generate(
        model="qwen3.5:27b",
        prompt="make a question",
        purpose="question_generation",
        options={"num_ctx": 32768, "num_predict": 700},
        timeout=180,
    )
    assert result["response"] == "generated"
    path, kwargs = captured["request"]
    assert path == "/v1/inference"
    assert kwargs["json"]["operation"] == "generate"
    assert kwargs["json"]["payload"]["stream"] is False
    assert kwargs["json"]["request"]["context_tokens"] == 32768


def test_node_broker_generate_translates_json_mode_for_openai(monkeypatch):
    captured = {}

    class Response:
        status_code = 200

        def raise_for_status(self): return None
        def json(self):
            return {"choices": [{"message": {"content": "{\"ready\":true}"}}]}

    class Client:
        def __init__(self, **kwargs): pass
        def __enter__(self): return self
        def __exit__(self, *args): return None
        def post(self, path, **kwargs):
            captured["path"] = path
            captured["json"] = kwargs["json"]
            return Response()

    monkeypatch.setenv("INFERENCE_NODE_BROKER_URL", "http://node")
    monkeypatch.setenv("INFERENCE_NODE_BROKER_PROTOCOL", "openai")
    monkeypatch.setattr(inference_gateway.httpx, "Client", Client)
    inference_gateway.generate(
        model="qwen3.5:27b",
        prompt="Return JSON.",
        purpose="question_generation",
        response_format="json",
        options={"num_predict": 32},
    )
    payload = captured["json"]
    assert captured["path"] == "/v1/chat/completions"
    assert payload["model"] == "qwen3.5:27b"
    assert payload["messages"][0]["role"] == "user"
    assert payload["stream"] is False
    assert payload["options"] == {"num_predict": 32}
    assert payload["response_format"] == {"type": "json_object"}
    assert "format" not in payload


def test_node_broker_generate_preserves_legacy_ollama_format(monkeypatch):
    captured = {}

    class Response:
        status_code = 200

        def raise_for_status(self): return None
        def json(self): return {"response": {"response": "{\"ready\":true}"}}

    class Client:
        def __init__(self, **kwargs): pass
        def __enter__(self): return self
        def __exit__(self, *args): return None
        def post(self, path, **kwargs):
            captured["path"] = path
            captured["json"] = kwargs["json"]
            return Response()

    monkeypatch.setenv("INFERENCE_NODE_BROKER_URL", "http://node")
    monkeypatch.setenv("INFERENCE_NODE_BROKER_PROTOCOL", "legacy")
    monkeypatch.setattr(inference_gateway.httpx, "Client", Client)
    inference_gateway.generate(
        model="qwen3.5:27b",
        prompt="Return JSON.",
        purpose="question_generation",
        response_format="json",
        options={"num_predict": 32},
    )
    payload = captured["json"]["payload"]
    assert captured["path"] == "/v1/node/broker/inference"
    assert payload["model"] == "qwen3.5:27b"
    assert payload["stream"] is False
    assert payload["options"] == {"num_predict": 32}
    assert payload["format"] == "json"
    assert "response_format" not in payload


def test_retrieval_embedding_call_uses_gateway_when_enabled(monkeypatch):
    monkeypatch.setattr(retrieval_embeddings.inference_gateway, "enabled", lambda: True)
    monkeypatch.setattr(
        retrieval_embeddings.inference_gateway,
        "embeddings",
        lambda **kwargs: {"embeddings": [[0.1, 0.2], [0.3, 0.4]]},
    )
    assert retrieval_embeddings.embed_dense(["first", "second"]) == [[0.1, 0.2], [0.3, 0.4]]


def test_gateway_fallback_is_limited_to_availability_failures(monkeypatch):
    monkeypatch.setenv("INFERENCE_GATEWAY_FALLBACK_ENABLED", "true")
    assert inference_gateway.should_fallback(httpx.ConnectError("offline"))
    assert inference_gateway.should_fallback(httpx.ReadTimeout("timeout"))
    assert inference_gateway.should_fallback(httpx.HTTPStatusError(
        "unavailable",
        request=httpx.Request("POST", "http://gateway/v1/inference"),
        response=httpx.Response(503),
    ))
    assert not inference_gateway.should_fallback(httpx.HTTPStatusError(
        "unauthorized",
        request=httpx.Request("POST", "http://gateway/v1/inference"),
        response=httpx.Response(401),
    ))
    assert not inference_gateway.should_fallback(RuntimeError("missing model catalog"))


def test_chat_text_uses_local_ollama_when_gateway_is_unavailable(monkeypatch):
    monkeypatch.setattr(ollama.inference_gateway, "enabled", lambda: True)
    monkeypatch.setenv("INFERENCE_GATEWAY_FALLBACK_ENABLED", "true")
    monkeypatch.setattr(ollama.inference_gateway, "chat", lambda **_kwargs: (_ for _ in ()).throw(httpx.ConnectError("offline")))
    monkeypatch.setattr(ollama, "ensure_model_loaded", lambda **_kwargs: None)
    monkeypatch.setattr(ollama, "_post_chat", lambda **_kwargs: {"message": {"content": "local answer"}})

    class Client:
        def __init__(self, **_kwargs): pass
        def __enter__(self): return self
        def __exit__(self, *args): return None

    monkeypatch.setattr(ollama.httpx, "Client", Client)
    content, body = ollama.chat_text(model="qwen3.5:9b", messages=[], purpose="answer")
    assert content == "local answer"
    assert body["message"]["content"] == "local answer"


def test_gateway_auth_failure_does_not_fall_back_to_local(monkeypatch):
    monkeypatch.setattr(ollama.inference_gateway, "enabled", lambda: True)
    monkeypatch.setenv("INFERENCE_GATEWAY_FALLBACK_ENABLED", "true")
    response = httpx.Response(401, request=httpx.Request("POST", "http://gateway/v1/inference"))
    error = httpx.HTTPStatusError("unauthorized", request=response.request, response=response)
    monkeypatch.setattr(ollama.inference_gateway, "chat", lambda **_kwargs: (_ for _ in ()).throw(error))
    with pytest.raises(httpx.HTTPStatusError):
        ollama.chat_text(model="qwen3.5:9b", messages=[], purpose="answer")


def test_embeddings_use_local_ollama_when_gateway_is_unavailable(monkeypatch):
    monkeypatch.setattr(retrieval_embeddings.inference_gateway, "enabled", lambda: True)
    monkeypatch.setenv("INFERENCE_GATEWAY_FALLBACK_ENABLED", "true")
    monkeypatch.setattr(
        retrieval_embeddings.inference_gateway,
        "embeddings",
        lambda **_kwargs: (_ for _ in ()).throw(httpx.ConnectError("offline")),
    )

    class Response:
        status_code = 200
        def raise_for_status(self): return None
        def json(self): return {"embeddings": [[0.9, 0.8]]}

    class Client:
        def __init__(self, **_kwargs): pass
        def __enter__(self): return self
        def __exit__(self, *args): return None
        def post(self, *_args, **_kwargs): return Response()

    monkeypatch.setattr(retrieval_embeddings.httpx, "Client", Client)
    assert retrieval_embeddings.embed_dense(["fallback text"]) == [[0.9, 0.8]]
