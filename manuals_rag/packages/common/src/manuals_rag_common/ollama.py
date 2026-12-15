from __future__ import annotations

import json
import logging
import os
import re
from collections import deque
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, UTC
from pathlib import Path
from threading import Lock
from typing import Any

import httpx

from manuals_rag_common.config import settings
from manuals_rag_common import inference_gateway
from manuals_rag_common.logging import request_id_var
from manuals_rag_common.prompt_registry import build_prompt_record

logger = logging.getLogger(__name__)
DEFAULT_KEEP_ALIVE = "10m"
DEFAULT_LOAD_TIMEOUT = 180.0
RECENT_CALL_LIMIT = 200
_recent_ollama_calls: deque[dict[str, Any]] = deque(maxlen=RECENT_CALL_LIMIT)
_recent_ollama_calls_lock = Lock()
_active_usage_capture: ContextVar[list[dict[str, Any]] | None] = ContextVar(
    "manuals_rag_ollama_usage_capture", default=None
)


def _record_call(event: dict[str, Any]) -> None:
    payload = {
        "ts": datetime.now(UTC).isoformat(),
        **event,
    }
    with _recent_ollama_calls_lock:
        _recent_ollama_calls.append(payload)
    event_file = os.getenv("OLLAMA_EVENT_FILE")
    if event_file:
        try:
            Path(event_file).parent.mkdir(parents=True, exist_ok=True)
            with open(event_file, "a", encoding="utf-8") as stream:
                stream.write(json.dumps(payload, default=str) + "\n")
        except OSError:
            logger.debug("Unable to persist Ollama event", exc_info=True)
    capture = _active_usage_capture.get()
    if capture is not None:
        capture.append(payload)


@contextmanager
def capture_ollama_usage():
    """Capture Ollama call metadata for one logical operation without cross-request leakage."""
    events: list[dict[str, Any]] = []
    token = _active_usage_capture.set(events)
    try:
        yield events
    finally:
        _active_usage_capture.reset(token)


def summarize_ollama_usage(events: list[dict[str, Any]]) -> dict[str, Any]:
    responses = [event for event in events if event.get("kind") == "chat_response"]
    by_purpose: dict[str, dict[str, int]] = {}
    for event in responses:
        purpose = str(event.get("purpose") or "unspecified")
        item = by_purpose.setdefault(
            purpose,
            {"model_calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "total_duration_ns": 0},
        )
        item["model_calls"] += 1
        item["prompt_tokens"] += int(event.get("prompt_eval_count") or 0)
        item["completion_tokens"] += int(event.get("eval_count") or 0)
        item["total_duration_ns"] += int(event.get("total_duration") or 0)
    return {
        "model_calls": len(responses),
        "prompt_tokens": sum(int(event.get("prompt_eval_count") or 0) for event in responses),
        "completion_tokens": sum(int(event.get("eval_count") or 0) for event in responses),
        "total_tokens": sum(
            int(event.get("prompt_eval_count") or 0) + int(event.get("eval_count") or 0)
            for event in responses
        ),
        "total_duration_ms": round(
            sum(int(event.get("total_duration") or 0) for event in responses) / 1_000_000, 2
        ),
        "by_purpose": by_purpose,
    }


def recent_ollama_calls(*, limit: int = 50) -> list[dict[str, Any]]:
    bounded = max(1, min(limit, RECENT_CALL_LIMIT))
    with _recent_ollama_calls_lock:
        return list(_recent_ollama_calls)[-bounded:]


def prompt_catalog(
    *,
    limit: int = RECENT_CALL_LIMIT,
    include_unobserved: bool = True,
    include_values: bool = False,
) -> list[dict[str, Any]]:
    """Return deduplicated prompt definitions observed by the inference boundary."""
    from manuals_rag_common.prompt_registry import prompt_catalog as build_catalog

    with _recent_ollama_calls_lock:
        events = list(_recent_ollama_calls)[-max(1, min(limit, RECENT_CALL_LIMIT)):]
    # Evaluation workers can run in a separate process from the API. When the
    # deployment enables OLLAMA_EVENT_FILE, include their prompt events too.
    event_file = os.getenv("OLLAMA_EVENT_FILE")
    if event_file:
        try:
            with open(event_file, "rb") as stream:
                stream.seek(0, os.SEEK_END)
                offset = max(0, stream.tell() - 2_000_000)
                stream.seek(offset)
                if offset:
                    stream.readline()
                for line in stream:
                    try:
                        event = json.loads(line.decode("utf-8"))
                    except (UnicodeDecodeError, json.JSONDecodeError):
                        continue
                    if event.get("kind") in {"chat_request", "generate_request"}:
                        events.append(event)
        except OSError:
            logger.debug("Unable to read Ollama prompt event file", exc_info=True)
    return build_catalog(
        events,
        include_unobserved=include_unobserved,
        include_values=include_values,
    )


def record_prompt_call(
    *,
    model: str,
    purpose: str | None,
    messages: list[dict[str, Any]] | None = None,
    prompt: str | None = None,
    json_mode: bool = False,
    transport: str | None = None,
    request_id: str | None = None,
) -> dict[str, Any]:
    """Record a canonical prompt and bounded runtime inputs for explicit analysis views."""
    prompt_messages = messages or ([{"role": "user", "content": prompt or ""}] if prompt is not None else [])
    record = build_prompt_record(
        purpose=purpose,
        model=model,
        messages=prompt_messages,
        json_mode=json_mode,
        transport=transport,
        observed_at=datetime.now(UTC).isoformat(),
        request_id=request_id or request_id_var.get(),
        prompt=prompt,
    )
    _record_call({
        "kind": "generate_request" if prompt is not None and not messages else "chat_request",
        "model": model,
        "purpose": purpose,
        "prompt_record": record,
    })
    return record


def model_family(model: str) -> str:
    normalized = model.strip().lower()
    if normalized.startswith("qwen"):
        return "qwen"
    if normalized.startswith("gpt-oss"):
        return "gpt_oss"
    return "other"


def supports_thinking_control(model: str) -> bool:
    return model_family(model) == "qwen"


def _thinking_directive(model: str, think: bool | None) -> str:
    if think is None or not supports_thinking_control(model):
        return ""
    return "/think" if think else "/no_think"


def _inject_thinking_directive(model: str, messages: list[dict[str, str]], think: bool | None) -> list[dict[str, str]]:
    directive = _thinking_directive(model, think)
    if not directive:
        return messages
    updated = [dict(message) for message in messages]
    if not updated:
        return [{"role": "system", "content": directive}]
    target_index = 0 if updated[0].get("role") == "system" else len(updated) - 1
    content = str(updated[target_index].get("content") or "").strip()
    updated[target_index]["content"] = f"{content}\n\n{directive}".strip()
    return updated


def _chat_options(
    model: str,
    *,
    json_mode: bool,
    temperature: float | None = None,
    seed: int | None = None,
    num_predict: int | None = None,
    num_ctx: int | None = None,
    num_batch: int | None = None,
) -> dict[str, Any]:
    family = model_family(model)
    if family == "qwen":
        if json_mode:
            options = {"temperature": 0.1, "top_p": 0.8, "top_k": 20, "presence_penalty": 1.5}
        else:
            options = {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "presence_penalty": 1.5}
        if temperature is not None:
            options["temperature"] = temperature
        if seed is not None:
            options["seed"] = seed
        if num_predict is not None:
            options["num_predict"] = num_predict
        if num_ctx is not None:
            options["num_ctx"] = num_ctx
        if num_batch is not None:
            options["num_batch"] = num_batch
        return options
    if json_mode:
        options = {"temperature": 0.0}
    else:
        options = {}
    if temperature is not None:
        options["temperature"] = temperature
    if seed is not None:
        options["seed"] = seed
    if num_predict is not None:
        options["num_predict"] = num_predict
    if num_ctx is not None:
        options["num_ctx"] = num_ctx
    if num_batch is not None:
        options["num_batch"] = num_batch
    return options


def build_chat_payload(
    *,
    model: str,
    messages: list[dict[str, str]],
    json_schema: dict[str, Any] | None = None,
    think: bool | None = None,
    keep_alive: str | None = DEFAULT_KEEP_ALIVE,
    stream: bool = False,
    temperature: float | None = None,
    seed: int | None = None,
    num_predict: int | None = None,
    num_ctx: int | None = None,
    num_batch: int | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": _inject_thinking_directive(model, messages, think),
        "stream": stream,
        "options": _chat_options(
            model,
            json_mode=json_schema is not None,
            temperature=temperature,
            seed=seed,
            num_predict=num_predict,
            num_ctx=num_ctx,
            num_batch=num_batch,
        ),
    }
    if keep_alive is not None:
        payload["keep_alive"] = keep_alive
    if json_schema is not None:
        payload["format"] = json_schema
    if supports_thinking_control(model) and think is not None:
        payload["think"] = think
    return payload


def extract_chat_content(payload: dict[str, Any]) -> str:
    message = payload.get("message") or {}
    content = str(message.get("content") or "").strip()
    if not content:
        return content
    # Defensive cleanup in case a thinking-capable model leaks inline reasoning markup.
    content = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL | re.IGNORECASE)
    return content.strip()


def parse_json_content(content: str) -> dict[str, Any] | list[Any]:
    """Parse model JSON while tolerating wrappers and raw string controls.

    Structured-output models occasionally prepend a short explanation or wrap the
    JSON in a Markdown fence despite receiving an explicit schema. Extract exactly
    one leading JSON value and ignore only surrounding non-JSON text; schema
    validation remains the caller's responsibility.
    """
    stripped = (content or "").strip()
    if not stripped:
        return {}
    try:
        return json.loads(stripped, strict=False)
    except json.JSONDecodeError as original_error:
        starts = [index for index, character in enumerate(stripped) if character in "{["]
        if not starts:
            raise original_error
        for start in starts:
            try:
                value, _end = json.JSONDecoder(strict=False).raw_decode(stripped[start:])
            except json.JSONDecodeError:
                continue
            if isinstance(value, (dict, list)):
                return value
        raise original_error


def _available_models(client: httpx.Client) -> set[str]:
    response = client.get("/api/tags")
    response.raise_for_status()
    body: dict[str, Any] = response.json()
    return {str(item.get("name") or "") for item in body.get("models", []) if item.get("name")}


def _loaded_models(client: httpx.Client) -> set[str]:
    response = client.get("/api/ps")
    response.raise_for_status()
    body: dict[str, Any] = response.json()
    return {str(item.get("name") or "") for item in body.get("models", []) if item.get("name")}


def ensure_model_loaded(
    *,
    client: httpx.Client,
    model: str,
    keep_alive: str = DEFAULT_KEEP_ALIVE,
    force_reload: bool = False,
    purpose: str | None = None,
    num_ctx: int | None = None,
    num_batch: int | None = None,
) -> None:
    available = _available_models(client)
    if model not in available:
        _record_call({"kind": "ensure_model_loaded", "model": model, "purpose": purpose, "status": "missing"})
        raise ValueError(f"Requested Ollama model is not installed: {model}")
    if not force_reload and model in _loaded_models(client):
        _record_call({"kind": "ensure_model_loaded", "model": model, "purpose": purpose, "status": "already_loaded"})
        return
    logger.info("Warming Ollama model before request: %s", model)
    _record_call({"kind": "ensure_model_loaded", "model": model, "purpose": purpose, "status": "warming", "force_reload": force_reload})
    response = client.post(
        "/api/generate",
        json={
            "model": model,
            "prompt": "",
            "stream": False,
            "keep_alive": keep_alive,
            "options": {
                "temperature": 0.0,
                **({"num_ctx": num_ctx} if num_ctx is not None else {}),
                **({"num_batch": num_batch} if num_batch is not None else {}),
            },
        },
    )
    response.raise_for_status()
    _record_call({"kind": "ensure_model_loaded", "model": model, "purpose": purpose, "status": "warmed", "force_reload": force_reload})


def _post_chat(
    *,
    client: httpx.Client,
    model: str,
    messages: list[dict[str, str]],
    json_schema: dict[str, Any] | None = None,
    think: bool | None = None,
    keep_alive: str | None = DEFAULT_KEEP_ALIVE,
    purpose: str | None = None,
    temperature: float | None = None,
    seed: int | None = None,
    num_predict: int | None = None,
    num_ctx: int | None = None,
    num_batch: int | None = None,
) -> dict[str, Any]:
    loaded_before = sorted(_loaded_models(client))
    request_payload = build_chat_payload(
        model=model,
        messages=messages,
        json_schema=json_schema,
        think=think,
        keep_alive=keep_alive,
        temperature=temperature,
        seed=seed,
        num_predict=num_predict,
        num_ctx=num_ctx,
        num_batch=num_batch,
    )
    _record_call(
        {
            "kind": "chat_request",
            "model": model,
            "purpose": purpose,
            "think": think,
            "json_mode": json_schema is not None,
            "loaded_models_before": loaded_before,
            "num_predict": num_predict,
            "temperature": temperature,
            "seed": seed,
            "prompt_record": build_prompt_record(
                purpose=purpose,
                model=model,
                messages=request_payload["messages"],
                json_mode=json_schema is not None,
                transport="ollama",
                observed_at=datetime.now(UTC).isoformat(),
                request_id=request_id_var.get(),
            ),
        }
    )
    response = client.post("/api/chat", json=request_payload)
    response.raise_for_status()
    body = response.json()
    _record_call(
        {
            "kind": "chat_response",
            "model": model,
            "purpose": purpose,
            "status": "ok",
            "response_model": body.get("model"),
            "prompt_eval_count": body.get("prompt_eval_count"),
            "eval_count": body.get("eval_count"),
            "total_duration": body.get("total_duration"),
            "load_duration": body.get("load_duration"),
            "prompt_eval_duration": body.get("prompt_eval_duration"),
            "eval_duration": body.get("eval_duration"),
            "loaded_models_after": sorted(_loaded_models(client)),
            "output_preview": str((body.get("message") or {}).get("content") or "")[:4000],
        }
    )
    return body


def _post_chat_stream(
    *,
    client: httpx.Client,
    model: str,
    messages: list[dict[str, str]],
    json_schema: dict[str, Any] | None = None,
    think: bool | None = None,
    keep_alive: str | None = DEFAULT_KEEP_ALIVE,
    purpose: str | None = None,
    on_token: Any | None = None,
    num_predict: int | None = None,
    num_ctx: int | None = None,
) -> dict[str, Any]:
    loaded_before = sorted(_loaded_models(client))
    request_payload = build_chat_payload(
        model=model,
        messages=messages,
        json_schema=json_schema,
        think=think,
        keep_alive=keep_alive,
        stream=True,
        num_predict=num_predict,
        num_ctx=num_ctx,
    )
    _record_call(
        {
            "kind": "chat_request",
            "model": model,
            "purpose": purpose,
            "think": think,
            "json_mode": json_schema is not None,
            "stream": True,
            "loaded_models_before": loaded_before,
            "num_predict": num_predict,
            "prompt_record": build_prompt_record(
                purpose=purpose,
                model=model,
                messages=request_payload["messages"],
                json_mode=json_schema is not None,
                transport="ollama-stream",
                observed_at=datetime.now(UTC).isoformat(),
                request_id=request_id_var.get(),
            ),
        }
    )
    chunks: list[str] = []
    final_body: dict[str, Any] = {}
    with client.stream("POST", "/api/chat", json=request_payload) as response:
        response.raise_for_status()
        for line in response.iter_lines():
            if not line:
                continue
            event = json.loads(line)
            token = str((event.get("message") or {}).get("content") or "")
            if token:
                chunks.append(token)
                if on_token is not None:
                    on_token(token)
            if event.get("done"):
                final_body = event
    final_message = final_body.get("message")
    normalized_message = dict(final_message) if isinstance(final_message, dict) else {}
    body = {
        **final_body,
        "message": {
            **normalized_message,
            "content": "".join(chunks),
        },
    }
    _record_call(
        {
            "kind": "chat_response",
            "model": model,
            "purpose": purpose,
            "status": "ok",
            "response_model": body.get("model"),
            "prompt_eval_count": body.get("prompt_eval_count"),
            "eval_count": body.get("eval_count"),
            "total_duration": body.get("total_duration"),
            "load_duration": body.get("load_duration"),
            "prompt_eval_duration": body.get("prompt_eval_duration"),
            "eval_duration": body.get("eval_duration"),
            "stream": True,
            "loaded_models_after": sorted(_loaded_models(client)),
        }
    )
    return body


def chat_json(
    *,
    model: str,
    messages: list[dict[str, str]],
    json_schema: dict[str, Any],
    think: bool | None = None,
    timeout: float = 90.0,
    load_timeout: float = DEFAULT_LOAD_TIMEOUT,
    keep_alive: str = DEFAULT_KEEP_ALIVE,
    purpose: str | None = None,
    temperature: float | None = None,
    seed: int | None = None,
    num_predict: int | None = None,
    num_ctx: int | None = None,
    num_batch: int | None = None,
) -> tuple[dict[str, Any] | list[Any], str]:
    if inference_gateway.enabled():
        try:
            body = inference_gateway.chat(model=model, messages=messages, purpose=purpose, json_schema=json_schema, think=think, timeout=timeout, keep_alive=keep_alive, temperature=temperature, seed=seed, num_predict=num_predict, num_ctx=num_ctx, num_batch=num_batch)
            record_prompt_call(
                model=model,
                purpose=purpose,
                messages=messages,
                json_mode=json_schema is not None,
                transport="inference-gateway",
                request_id=request_id_var.get(),
            )
            _record_call({"kind": "chat_response", "model": model, "purpose": purpose, "status": "ok", "routing": body.get("_inference_routing"), "via": "inference_gateway"})
            content = extract_chat_content(body)
            if not content.strip():
                raise ValueError("inference gateway returned empty structured output")
            return parse_json_content(content), content
        except Exception as error:
            if not inference_gateway.should_fallback(error):
                raise
            _record_call({"kind": "gateway_fallback", "model": model, "purpose": purpose, "status": "local_fallback", "error": error.__class__.__name__})
    with httpx.Client(base_url=settings.ollama_url, timeout=load_timeout) as client:
        ensure_model_loaded(
            client=client,
            model=model,
            keep_alive=keep_alive,
            purpose=purpose,
            num_ctx=num_ctx,
            num_batch=num_batch,
        )
        # Model loading may legitimately need longer than inference. Do not let
        # that load allowance silently override the caller's inference budget.
        client.timeout = httpx.Timeout(max(1.0, timeout))
        try:
            body = _post_chat(
                client=client,
                model=model,
                messages=messages,
                json_schema=json_schema,
                think=think,
                keep_alive=keep_alive,
                purpose=purpose,
                temperature=temperature,
                seed=seed,
                num_predict=num_predict,
                num_ctx=num_ctx,
                num_batch=num_batch,
            )
        except Exception as exc:
            if isinstance(exc, httpx.TimeoutException):
                # A busy model is not evidence of a broken load. Reloading on a
                # deadline breach creates duplicate work and defeats hop budgets.
                _record_call({"kind": "chat_error", "model": model, "purpose": purpose, "error": str(exc)})
                raise
            logger.warning("Ollama chat_json failed for model=%s; reloading and retrying once: %s", model, exc)
            _record_call({"kind": "chat_error", "model": model, "purpose": purpose, "error": str(exc)})
            client.timeout = httpx.Timeout(max(1.0, load_timeout))
            ensure_model_loaded(
                client=client,
                model=model,
                keep_alive=keep_alive,
                force_reload=True,
                purpose=purpose,
                num_ctx=num_ctx,
                num_batch=num_batch,
            )
            client.timeout = httpx.Timeout(max(1.0, timeout))
            body = _post_chat(
                client=client,
                model=model,
                messages=messages,
                json_schema=json_schema,
                think=think,
                keep_alive=keep_alive,
                purpose=purpose,
                temperature=temperature,
                seed=seed,
                num_predict=num_predict,
                num_ctx=num_ctx,
                num_batch=num_batch,
            )
    content = extract_chat_content(body)
    if not content.strip():
        raise ValueError("Ollama returned empty structured output")
    return parse_json_content(content), content


def chat_json_stream(
    *,
    model: str,
    messages: list[dict[str, str]],
    json_schema: dict[str, Any],
    on_token: Any | None = None,
    think: bool | None = None,
    timeout: float = 90.0,
    load_timeout: float = DEFAULT_LOAD_TIMEOUT,
    keep_alive: str = DEFAULT_KEEP_ALIVE,
    purpose: str | None = None,
    num_predict: int | None = None,
    num_ctx: int | None = None,
) -> tuple[dict[str, Any] | list[Any], str]:
    if inference_gateway.enabled():
        try:
            body = inference_gateway.chat(model=model, messages=messages, purpose=purpose, json_schema=json_schema, think=think, timeout=timeout, keep_alive=keep_alive, num_predict=num_predict, num_ctx=num_ctx)
            record_prompt_call(
                model=model,
                purpose=purpose,
                messages=messages,
                json_mode=json_schema is not None,
                transport="inference-gateway",
                request_id=request_id_var.get(),
            )
            content = extract_chat_content(body)
            if on_token is not None and content:
                on_token(content)
            if not content.strip():
                raise ValueError("inference gateway returned empty structured output")
            return parse_json_content(content), content
        except Exception as error:
            if not inference_gateway.should_fallback(error):
                raise
            _record_call({"kind": "gateway_fallback", "model": model, "purpose": purpose, "status": "local_fallback", "error": error.__class__.__name__})
    with httpx.Client(base_url=settings.ollama_url, timeout=max(timeout, load_timeout)) as client:
        ensure_model_loaded(client=client, model=model, keep_alive=keep_alive, purpose=purpose, num_ctx=num_ctx)
        body = _post_chat_stream(
            client=client,
            model=model,
            messages=messages,
            json_schema=json_schema,
            think=think,
            keep_alive=keep_alive,
            purpose=purpose,
            on_token=on_token,
            num_predict=num_predict,
            num_ctx=num_ctx,
        )
    content = extract_chat_content(body)
    if not content.strip():
        raise ValueError("Ollama returned empty structured output")
    return parse_json_content(content), content


def chat_text(
    *,
    model: str,
    messages: list[dict[str, str]],
    think: bool | None = None,
    timeout: float = 90.0,
    load_timeout: float = DEFAULT_LOAD_TIMEOUT,
    keep_alive: str = DEFAULT_KEEP_ALIVE,
    purpose: str | None = None,
    num_predict: int | None = None,
    num_ctx: int | None = None,
) -> tuple[str, dict[str, Any]]:
    if inference_gateway.enabled():
        try:
            body = inference_gateway.chat(model=model, messages=messages, purpose=purpose, think=think, timeout=timeout, keep_alive=keep_alive, num_predict=num_predict, num_ctx=num_ctx)
            record_prompt_call(
                model=model,
                purpose=purpose,
                messages=messages,
                transport="inference-gateway",
                request_id=request_id_var.get(),
            )
            content = extract_chat_content(body)
            if not content.strip():
                raise ValueError("inference gateway returned empty text output")
            return content, body
        except Exception as error:
            if not inference_gateway.should_fallback(error):
                raise
            _record_call({"kind": "gateway_fallback", "model": model, "purpose": purpose, "status": "local_fallback", "error": error.__class__.__name__})
    with httpx.Client(base_url=settings.ollama_url, timeout=max(timeout, load_timeout)) as client:
        ensure_model_loaded(client=client, model=model, keep_alive=keep_alive, purpose=purpose, num_ctx=num_ctx)
        try:
            body = _post_chat(
                client=client,
                model=model,
                messages=messages,
                think=think,
                keep_alive=keep_alive,
                purpose=purpose,
                num_predict=num_predict,
                num_ctx=num_ctx,
            )
        except Exception as exc:
            logger.warning("Ollama chat_text failed for model=%s; reloading and retrying once: %s", model, exc)
            _record_call({"kind": "chat_error", "model": model, "purpose": purpose, "error": str(exc)})
            ensure_model_loaded(client=client, model=model, keep_alive=keep_alive, force_reload=True, purpose=purpose, num_ctx=num_ctx)
            body = _post_chat(
                client=client,
                model=model,
                messages=messages,
                think=think,
                keep_alive=keep_alive,
                purpose=purpose,
                num_predict=num_predict,
                num_ctx=num_ctx,
            )
    return extract_chat_content(body), body
