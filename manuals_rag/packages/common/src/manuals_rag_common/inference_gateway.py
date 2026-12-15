"""Opt-in compatibility client for the central inference gateway."""

from __future__ import annotations

import json
import os
import threading
import time
import uuid
from datetime import UTC, datetime
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import httpx

from manuals_rag_common.telemetry_privacy import sanitized_telemetry_event
from manuals_rag_common.thinking import ThinkSetting


# Current PROVIS nodes expose the admission boundary through the OpenAI
# compatible routes.  Keep the first-call probe for mixed-version deployments,
# but remember the result so every model call does not pay an avoidable 404 and
# a second request before inference begins.
_NODE_BROKER_PROTOCOL_LOCK = threading.Lock()
_NODE_BROKER_PROTOCOL: str | None = (
    os.getenv("INFERENCE_NODE_BROKER_PROTOCOL", "").strip().lower() or None
)
_ROUTING_EVENT_LOCK = threading.Lock()


def _configured_node_broker_protocol() -> str | None:
    """Return an explicit deployment setting before using the probe cache.

    The environment is read at call time so tests, workers, and long-lived
    processes that load configuration after module import all honor an
    explicit protocol selection.  When unset, the mixed-version probe result
    remains cached for normal production traffic.
    """
    configured = os.getenv("INFERENCE_NODE_BROKER_PROTOCOL", "").strip().lower()
    if configured in {"legacy", "openai"}:
        return configured
    with _NODE_BROKER_PROTOCOL_LOCK:
        return _NODE_BROKER_PROTOCOL


def _record_routing_event(
    *,
    request_id: str,
    model: str,
    operation: str,
    purpose: str | None,
    status: str,
    duration_ms: float,
    transport: str,
    routing: dict[str, Any] | None = None,
    error: BaseException | None = None,
) -> None:
    """Persist bounded routing metadata for the live monitor.

    This deliberately records admission and placement metadata only. Prompts,
    messages, embeddings, and model output never enter the routing event.
    The event file is shared by the API, workers, and UI containers through the
    repository bind mount, so the monitor can observe calls made by any of
    those processes.
    """
    event_file = os.getenv("INFERENCE_ROUTING_EVENT_FILE") or os.getenv("OLLAMA_EVENT_FILE")
    if not event_file:
        return
    event: dict[str, Any] = {
        "kind": "inference_routing",
        "ts": datetime.now(UTC).isoformat(),
        "request_id": request_id,
        "model": model,
        "operation": operation,
        "purpose": purpose or "unspecified",
        "status": status,
        "transport": transport,
        "duration_ms": round(max(0.0, float(duration_ms)), 2),
        "routing": routing or {},
    }
    if error is not None:
        event["error"] = error.__class__.__name__
    payload = sanitized_telemetry_event(event)
    try:
        with _ROUTING_EVENT_LOCK:
            with open(event_file, "a", encoding="utf-8") as stream:
                stream.write(json.dumps(payload, default=str, separators=(",", ":")) + "\n")
    except OSError:
        # Telemetry must never turn a successful inference into a failure.
        return


def enabled() -> bool:
    return bool(os.getenv("INFERENCE_NODE_BROKER_URL", "").strip() or os.getenv("INFERENCE_GATEWAY_URL", "").strip())


def node_broker_enabled() -> bool:
    return bool(os.getenv("INFERENCE_NODE_BROKER_URL", "").strip())


def embeddings_via_gateway_enabled() -> bool:
    """Whether dense embeddings should use the configured inference route.

    Embeddings are an inference operation too. The node broker exposes the
    OpenAI-compatible ``/v1/embeddings`` route and the gateway schedules it
    against an embedding-capable Ollama model, so node-routed deployments must
    not silently bypass that policy boundary.
    """
    configured = os.getenv("INFERENCE_EMBEDDINGS_VIA_GATEWAY")
    if configured is not None:
        return configured.lower() in {"1", "true", "yes", "on"}
    return enabled()


def fallback_enabled() -> bool:
    """Return whether local Ollama may be used when the gateway is unavailable.

    This is explicit rather than implicit: production callers can keep the
    central policy boundary fail-closed, while local RAG deployments can opt
    into availability fallback.
    """
    return os.getenv("INFERENCE_GATEWAY_FALLBACK_ENABLED", "false").lower() in {"1", "true", "yes", "on"}


def should_fallback(error: BaseException) -> bool:
    """Allow fallback only for gateway availability failures, never auth/config errors."""
    if not fallback_enabled():
        return False
    if isinstance(error, httpx.TransportError):
        return True
    if isinstance(error, httpx.HTTPStatusError):
        return error.response.status_code in {502, 503, 504}
    return False


def _post_json(
    client: httpx.Client,
    path: str,
    *,
    json_body: dict[str, Any],
    headers: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Use bounded availability-only retries without retrying auth/config errors."""
    attempts = max(1, int(os.getenv("INFERENCE_GATEWAY_MAX_ATTEMPTS", "2")))
    backoff = max(0.0, float(os.getenv("INFERENCE_GATEWAY_RETRY_BACKOFF_SECONDS", "0.5")))
    for attempt in range(attempts):
        try:
            request_kwargs: dict[str, Any] = {"json": json_body}
            if headers is not None:
                request_kwargs["headers"] = headers
            response = client.post(path, **request_kwargs)
        except httpx.TransportError:
            if attempt + 1 >= attempts:
                raise
            time.sleep(backoff * (attempt + 1))
            continue
        status_code = int(getattr(response, "status_code", 200))
        if status_code in {502, 503, 504} and attempt + 1 < attempts:
            time.sleep(backoff * (attempt + 1))
            continue
        response.raise_for_status()
        payload = response.json()
        if not isinstance(payload, dict):
            raise RuntimeError("Inference gateway returned a non-object response")
        return payload
    raise RuntimeError("Inference gateway request exhausted its bounded retry budget")


def _catalog(model: str) -> dict[str, Any]:
    raw = os.getenv("INFERENCE_MODEL_CATALOG_JSON", "")
    if not raw:
        raise RuntimeError("INFERENCE_MODEL_CATALOG_JSON is required when the inference gateway is enabled")
    try:
        catalog = json.loads(raw)
    except json.JSONDecodeError as error:
        raise RuntimeError("INFERENCE_MODEL_CATALOG_JSON is invalid") from error
    item = catalog.get(model)
    if not isinstance(item, dict):
        raise RuntimeError(f"model {model!r} is missing from INFERENCE_MODEL_CATALOG_JSON")
    return item


def _headers() -> dict[str, str]:
    headers = {"Content-Type": "application/json"}
    token = os.getenv("INFERENCE_GATEWAY_TOKEN")
    if token:
        headers["X-Gateway-Token"] = token
    application_token = os.getenv("INFERENCE_APPLICATION_TOKEN")
    if application_token:
        headers["X-Inference-Application-Token"] = application_token
    return headers


def _openai_response_format(value: Any) -> Any:
    """Translate Ollama JSON mode to the OpenAI-compatible contract."""
    if value == "json":
        return {"type": "json_object"}
    if isinstance(value, dict) and value.get("type") in {"json_object", "json_schema", "text"}:
        return value
    if isinstance(value, dict):
        return {
            "type": "json_schema",
            "json_schema": {
                "name": "manuals_rag_response",
                "strict": True,
                "schema": value,
            },
        }
    return value


def _node_broker_base_url() -> str:
    """Return a broker URL reachable from the current runtime.

    The isolated deployment deliberately exposes a private relay at
    ``172.28.0.1``.  Only loopback values need translation because a
    container's localhost is the container itself; the private relay address
    must remain unchanged so the relay can enforce its Docker-network ACL.
    """
    configured = os.environ["INFERENCE_NODE_BROKER_URL"].rstrip("/")
    if not os.path.exists("/.dockerenv"):
        return configured
    parsed = urlsplit(configured)
    # The isolated deployment deliberately uses the private bridge relay at
    # 172.28.0.1; leave that address intact.  Only loopback values need to be
    # translated because a container's localhost is the container itself.
    if parsed.hostname not in {"127.0.0.1", "localhost"}:
        return configured
    container_host = os.getenv("INFERENCE_NODE_BROKER_CONTAINER_HOST", "host.docker.internal").strip()
    if not container_host:
        return configured
    return urlunsplit((parsed.scheme, container_host, parsed.path, parsed.query, parsed.fragment)).rstrip("/")


def _node_broker_call(
    *,
    model: str,
    operation: str,
    payload: dict[str, Any],
    purpose: str | None,
    timeout: float,
    context_tokens: int = 0,
    context_vram_mb_per_1k: float = 0.0,
    required_capabilities: list[str] | None = None,
    priority: int = 50,
    allow_model_pull: bool = False,
    allow_eviction: bool = False,
) -> dict[str, Any]:
    """Submit through a locally connected node; the node authenticates to the gateway.

    Older PROVIS nodes exposed the scheduler RPC at
    ``/v1/node/broker/inference``.  Current nodes expose the same admission and
    routing boundary through their OpenAI-compatible ``/v1`` routes instead.
    Try the RPC first for backward compatibility, then translate the current
    response shape without ever falling back to a local model here.
    """
    request_id = str(uuid.uuid4())
    request = {
        "request_id": request_id,
        "application": os.getenv("INFERENCE_APPLICATION", "manuals_rag"),
        "workload": os.getenv("INFERENCE_WORKLOAD", purpose or "interactive"),
        "model": model,
        "context_tokens": int(context_tokens or 0),
        "context_vram_mb_per_1k": float(context_vram_mb_per_1k or 0.0),
        "required_capabilities": list(required_capabilities or ["chat"]),
        "priority": int(priority),
        "max_latency_ms": int(timeout * 1000),
        "allow_model_pull": bool(allow_model_pull),
        "allow_eviction": bool(allow_eviction),
    }
    base_url = _node_broker_base_url()
    started = time.monotonic()
    try:
        with httpx.Client(base_url=base_url, timeout=max(timeout, 30.0)) as client:
            global _NODE_BROKER_PROTOCOL
            protocol = _configured_node_broker_protocol()
            if protocol != "openai":
                try:
                    result = _post_json(
                        client,
                        "/v1/node/broker/inference",
                        json_body={"request": request, "operation": operation, "payload": payload},
                    )
                    with _NODE_BROKER_PROTOCOL_LOCK:
                        _NODE_BROKER_PROTOCOL = "legacy"
                    body = dict(result.get("response") or {})
                    body["_inference_routing"] = result.get("routing") or {}
                except httpx.HTTPStatusError as error:
                    if error.response.status_code != 404:
                        raise
                    with _NODE_BROKER_PROTOCOL_LOCK:
                        _NODE_BROKER_PROTOCOL = "openai"
                    protocol = "openai"
            if protocol == "openai":
                # The 2026.10 node keeps the admission boundary but exposes it as
                # OpenAI-compatible routes.  The application header is the node's
                # non-secret tenant/application identity; the node authenticates to
                # the central gateway itself.
                headers = {
                    "Content-Type": "application/json",
                    "X-ProVIS-Application": request["application"],
                }
                if purpose:
                    headers["X-ProVIS-Purpose"] = purpose
                if operation == "chat":
                    openai_path = "/v1/chat/completions"
                    openai_payload = dict(payload)
                elif operation == "embeddings":
                    openai_path = "/v1/embeddings"
                    openai_payload = dict(payload)
                elif operation == "generate":
                    openai_path = "/v1/chat/completions"
                    openai_payload = {
                        "model": model,
                        "messages": [{"role": "user", "content": str(payload.get("prompt") or "")}],
                        "stream": False,
                    }
                    for key in ("think", "keep_alive", "options", "format"):
                        if key in payload:
                            if key == "format":
                                openai_payload["response_format"] = _openai_response_format(payload[key])
                            else:
                                openai_payload[key] = payload[key]
                elif operation not in {"chat", "embeddings", "generate"}:
                    raise RuntimeError(f"Unsupported node broker operation: {operation}")
                if operation in {"chat", "generate"} and "format" in openai_payload:
                    openai_payload["response_format"] = _openai_response_format(openai_payload.pop("format"))
                openai_result = _post_json(
                    client,
                    openai_path,
                    json_body=openai_payload,
                    headers=headers,
                )
                routing = openai_result.pop("_inference_routing", None) or openai_result.pop("routing", None) or {}
                if operation in {"chat", "generate"}:
                    choice = ((openai_result.get("choices") or [{}])[0])
                    message = dict(choice.get("message") or {})
                    if operation == "chat":
                        body = {**openai_result, "message": message, "done": True}
                    else:
                        body = {
                            **openai_result,
                            "response": str(message.get("content") or ""),
                            "done": True,
                        }
                    if choice.get("finish_reason") is not None:
                        body["done_reason"] = choice["finish_reason"]
                else:
                    vectors = [item.get("embedding") for item in openai_result.get("data") or [] if isinstance(item, dict)]
                    body = {**openai_result, "embeddings": vectors}
                body["_inference_routing"] = routing
        body["_inference_transport"] = "local_node_broker"
        _record_routing_event(
            request_id=request_id,
            model=model,
            operation=operation,
            purpose=purpose,
            status="ok",
            duration_ms=(time.monotonic() - started) * 1000,
            transport="local_node_broker",
            routing=body.get("_inference_routing"),
        )
        return body
    except Exception as error:
        _record_routing_event(
            request_id=request_id,
            model=model,
            operation=operation,
            purpose=purpose,
            status="error",
            duration_ms=(time.monotonic() - started) * 1000,
            transport="local_node_broker",
            error=error,
        )
        raise


def chat(
    *,
    model: str,
    messages: list[dict[str, str]],
    purpose: str | None,
    json_schema: dict[str, Any] | None = None,
    think: ThinkSetting | None = None,
    timeout: float = 90.0,
    keep_alive: str | int | None = "10m",
    temperature: float | None = None,
    seed: int | None = None,
    num_predict: int | None = None,
    num_ctx: int | None = None,
    num_batch: int | None = None,
) -> dict[str, Any]:
    if node_broker_enabled():
        try:
            payload = {
                "model": model,
                "messages": messages,
                "stream": False,
                "keep_alive": keep_alive,
                "think": think,
            }
            if json_schema is not None:
                payload["format"] = json_schema
            options = {key: value for key, value in {"temperature": temperature, "seed": seed, "num_predict": num_predict, "num_ctx": num_ctx, "num_batch": num_batch}.items() if value is not None}
            if options:
                payload["options"] = options
            return _node_broker_call(
                model=model,
                operation="chat",
                payload=payload,
                purpose=purpose,
                timeout=timeout,
                context_tokens=int(num_ctx or 0),
            )
        except Exception as error:
            if not should_fallback(error) or not os.getenv("INFERENCE_GATEWAY_URL", "").strip():
                raise
    item = _catalog(model)
    request = {
        "request_id": str(uuid.uuid4()),
        "application": os.getenv("INFERENCE_APPLICATION", "manuals_rag"),
        "workload": os.getenv("INFERENCE_WORKLOAD", purpose or "interactive"),
        "model": model,
        "model_size_bytes": int(item["size_bytes"]),
        "min_vram_mb": int(item["min_vram_mb"]),
        "context_tokens": int(num_ctx or 0),
        "context_vram_mb_per_1k": float(item.get("context_vram_mb_per_1k", 0.0)),
        "required_capabilities": list(item.get("capabilities") or ["chat"]),
        "priority": int(os.getenv("INFERENCE_PRIORITY", "50")),
        "max_latency_ms": int(timeout * 1000),
        "allow_model_pull": os.getenv("INFERENCE_ALLOW_MODEL_PULL", "false").lower() == "true",
        "allow_eviction": os.getenv("INFERENCE_ALLOW_MODEL_EVICTION", "false").lower() == "true",
    }
    payload = {
        "model": model,
        "messages": messages,
        "stream": False,
        "keep_alive": keep_alive,
        "think": think,
    }
    if json_schema is not None:
        payload["format"] = json_schema
    options = {key: value for key, value in {"temperature": temperature, "seed": seed, "num_predict": num_predict, "num_ctx": num_ctx, "num_batch": num_batch}.items() if value is not None}
    if options:
        payload["options"] = options
    headers = _headers()
    with httpx.Client(base_url=os.environ["INFERENCE_GATEWAY_URL"].rstrip("/"), timeout=max(timeout, 30.0)) as client:
        result = _post_json(
            client,
            "/v1/inference",
            json_body={"request": request, "operation": "chat", "payload": payload},
            headers=headers,
        )
    body = dict(result.get("response") or {})
    body["_inference_routing"] = result.get("routing") or {}
    return body


def generate(
    *,
    model: str,
    prompt: str,
    purpose: str | None,
    think: ThinkSetting | None = None,
    options: dict[str, Any] | None = None,
    response_format: str | dict[str, Any] | None = None,
    timeout: float = 90.0,
    keep_alive: str | int | None = "10m",
) -> dict[str, Any]:
    """Request Ollama ``/api/generate`` through the central scheduler.

    The gateway returns a complete Ollama-shaped response. Streaming callers
    are intentionally buffered at this compatibility boundary until the
    gateway has a true streaming protocol; this keeps routing and admission
    centralized without silently bypassing the scheduler.
    """
    options = dict(options or {})
    if node_broker_enabled():
        try:
            payload: dict[str, Any] = {
                "model": model,
                "prompt": prompt,
                "stream": False,
                "keep_alive": keep_alive,
            }
            if think is not None:
                payload["think"] = think
            if response_format is not None:
                payload["format"] = response_format
            if options:
                payload["options"] = options
            return _node_broker_call(
                model=model,
                operation="generate",
                payload=payload,
                purpose=purpose,
                timeout=timeout,
                context_tokens=int(options.get("num_ctx") or 0),
            )
        except Exception as error:
            if not should_fallback(error) or not os.getenv("INFERENCE_GATEWAY_URL", "").strip():
                raise
    item = _catalog(model)
    request = {
        "request_id": str(uuid.uuid4()),
        "application": os.getenv("INFERENCE_APPLICATION", "manuals_rag"),
        "workload": os.getenv("INFERENCE_WORKLOAD", purpose or "interactive"),
        "model": model,
        "model_size_bytes": int(item["size_bytes"]),
        "min_vram_mb": int(item["min_vram_mb"]),
        "context_tokens": int(options.get("num_ctx") or 0),
        "context_vram_mb_per_1k": float(item.get("context_vram_mb_per_1k", 0.0)),
        "required_capabilities": list(item.get("capabilities") or ["chat"]),
        "priority": int(os.getenv("INFERENCE_PRIORITY", "50")),
        "max_latency_ms": int(timeout * 1000),
        "allow_model_pull": os.getenv("INFERENCE_ALLOW_MODEL_PULL", "false").lower() == "true",
        "allow_eviction": os.getenv("INFERENCE_ALLOW_MODEL_EVICTION", "false").lower() == "true",
    }
    payload: dict[str, Any] = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "keep_alive": keep_alive,
    }
    if think is not None:
        payload["think"] = think
    if response_format is not None:
        payload["format"] = response_format
    if options:
        payload["options"] = options
    headers = _headers()
    with httpx.Client(base_url=os.environ["INFERENCE_GATEWAY_URL"].rstrip("/"), timeout=max(timeout, 30.0)) as client:
        result = _post_json(
            client,
            "/v1/inference",
            json_body={"request": request, "operation": "generate", "payload": payload},
            headers=headers,
        )
    body = dict(result.get("response") or {})
    body["_inference_routing"] = result.get("routing") or {}
    return body


def embeddings(
    *,
    model: str,
    inputs: list[str],
    purpose: str | None = None,
    timeout: float = 90.0,
) -> dict[str, Any]:
    """Request embeddings through the central gateway using the Ollama shape."""
    if node_broker_enabled():
        try:
            return _node_broker_call(
                model=model,
                operation="embeddings",
                payload={"model": model, "input": inputs},
                purpose=purpose or "embedding",
                timeout=timeout,
                required_capabilities=["embeddings"],
            )
        except Exception as error:
            if not should_fallback(error) or not os.getenv("INFERENCE_GATEWAY_URL", "").strip():
                raise
    item = _catalog(model)
    request = {
        "request_id": str(uuid.uuid4()),
        "application": os.getenv("INFERENCE_APPLICATION", "manuals_rag"),
        "workload": os.getenv("INFERENCE_WORKLOAD", purpose or "embedding"),
        "model": model,
        "model_size_bytes": int(item["size_bytes"]),
        "min_vram_mb": int(item["min_vram_mb"]),
        "required_capabilities": list(item.get("capabilities") or ["embeddings"]),
        "priority": int(os.getenv("INFERENCE_PRIORITY", "50")),
        "max_latency_ms": int(timeout * 1000),
        "allow_model_pull": os.getenv("INFERENCE_ALLOW_MODEL_PULL", "false").lower() == "true",
        "allow_eviction": os.getenv("INFERENCE_ALLOW_MODEL_EVICTION", "false").lower() == "true",
    }
    headers = _headers()
    with httpx.Client(base_url=os.environ["INFERENCE_GATEWAY_URL"].rstrip("/"), timeout=max(timeout, 30.0)) as client:
        result = _post_json(
            client,
            "/v1/inference",
            json_body={"request": request, "operation": "embeddings", "payload": {"model": model, "input": inputs}},
            headers=headers,
        )
    body = dict(result.get("response") or {})
    body["_inference_routing"] = result.get("routing") or {}
    return body
