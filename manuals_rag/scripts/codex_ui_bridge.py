#!/usr/bin/env python3
"""Small local bridge from the Manuals RAG UI to Codex app-server.

The UI runs in Docker and cannot see the host's authenticated ``codex``
executable or Codex home.  This process deliberately owns only a read-only
Codex app-server thread and exposes a bounded, bearer-protected HTTP surface
to the local UI container.  It never receives or stores Codex access tokens.
"""

from __future__ import annotations

import argparse
import hmac
import json
import os
import queue
import re
import secrets
import shutil
import subprocess
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse


WORKSPACE = Path(os.getenv("RAG_WORKSPACE", Path(__file__).resolve().parents[2])).resolve()
REPORT_DIR = Path(os.getenv("RAG_REPORT_DIR", WORKSPACE / "manuals_rag" / "test_reports")).resolve()
JOB_DIR = REPORT_DIR / "improvement_loop" / "codex"
TOKEN_FILE = Path(os.getenv("CODEX_UI_BRIDGE_TOKEN_FILE", REPORT_DIR / ".codex_ui_bridge_token")).resolve()
MAX_BODY = 32768
MAX_PROMPT = 14000
MAX_RESPONSE = 24000
JOB_TTL_SECONDS = 24 * 60 * 60
MAX_OPTIONS = 6


def _now() -> float:
    return time.time()


def parse_codex_options(text: str) -> dict:
    """Extract the bounded action contract from Codex's final message."""
    candidate = str(text or "").strip()
    if candidate.startswith("```"):
        candidate = re.sub(r"^```(?:json)?\s*|\s*```$", "", candidate, flags=re.IGNORECASE | re.DOTALL).strip()
    try:
        value = json.loads(candidate)
    except json.JSONDecodeError:
        start, end = candidate.find("{"), candidate.rfind("}")
        if start < 0 or end <= start:
            return {}
        try:
            value = json.loads(candidate[start : end + 1])
        except json.JSONDecodeError:
            return {}
    if not isinstance(value, dict):
        return {}
    options: list[dict[str, str]] = []
    for item in value.get("options") or []:
        if not isinstance(item, dict):
            continue
        option_id = re.sub(r"[^A-Za-z0-9_-]", "", str(item.get("id") or ""))[:80]
        label = str(item.get("label") or "").strip()[:160]
        description = str(item.get("description") or "").strip()[:500]
        if option_id and label:
            options.append({"id": option_id, "label": label, "description": description})
        if len(options) >= MAX_OPTIONS:
            break
    if not options:
        return {}
    recommended = re.sub(r"[^A-Za-z0-9_-]", "", str(value.get("recommended_option_id") or ""))[:80]
    if recommended not in {item["id"] for item in options}:
        recommended = ""
    return {
        "message": str(value.get("message") or "").strip()[:MAX_RESPONSE],
        "options": options,
        "recommended_option_id": recommended or None,
    }


def _safe_token() -> str:
    configured = os.getenv("CODEX_UI_BRIDGE_TOKEN", "").strip()
    if configured:
        return configured
    try:
        token = TOKEN_FILE.read_text(encoding="utf-8").strip()
    except OSError:
        token = ""
    if token:
        return token
    token = secrets.token_urlsafe(32)
    TOKEN_FILE.parent.mkdir(parents=True, exist_ok=True)
    TOKEN_FILE.write_text(token + "\n", encoding="utf-8")
    try:
        TOKEN_FILE.chmod(0o600)
    except OSError:
        pass
    return token


class CodexAppServer:
    def __init__(self) -> None:
        executable = shutil.which("codex")
        if not executable:
            raise RuntimeError("codex executable is not available on the host")
        self.process = subprocess.Popen(
            [executable, "app-server", "--listen", "stdio://"],
            cwd=str(WORKSPACE),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
        )
        self._lock = threading.RLock()
        self._pending: dict[int, queue.Queue[dict]] = {}
        self._counter = 0
        self._turns: dict[str, dict] = {}
        self._thread_ids: dict[str, str] = {}
        self._reader = threading.Thread(target=self._read, daemon=True, name="rag-codex-app-server")
        self._reader.start()
        self._rpc("initialize", {"clientInfo": {"name": "manuals_rag_ui", "title": "Manuals RAG UI", "version": "1.0.0"}})
        self._write({"method": "initialized", "params": {}})

    def _write(self, message: dict) -> None:
        raw = json.dumps(message, separators=(",", ":")) + "\n"
        if len(raw.encode("utf-8")) > 65536:
            raise ValueError("Codex request is too large")
        with self._lock:
            if self.process.poll() is not None or self.process.stdin is None:
                raise RuntimeError("Codex app-server is not running")
            self.process.stdin.write(raw)
            self.process.stdin.flush()

    def _rpc(self, method: str, params: dict, timeout: float = 20.0) -> dict:
        with self._lock:
            self._counter += 1
            request_id = self._counter
            response: queue.Queue[dict] = queue.Queue(maxsize=1)
            self._pending[request_id] = response
        try:
            self._write({"id": request_id, "method": method, "params": params})
            value = response.get(timeout=timeout)
            if "error" in value:
                raise RuntimeError("Codex rejected the request")
            return value.get("result") or {}
        finally:
            with self._lock:
                self._pending.pop(request_id, None)

    def _read(self) -> None:
        try:
            assert self.process.stdout is not None
            for raw in self.process.stdout:
                if len(raw.encode("utf-8")) > 2_000_000:
                    continue
                try:
                    value = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                if "id" in value:
                    with self._lock:
                        pending = self._pending.get(value["id"])
                    if pending is not None:
                        pending.put(value)
                    continue
                params = value.get("params") or {}
                thread_id = params.get("threadId")
                with self._lock:
                    state = self._turns.get(thread_id)
                if state is None:
                    continue
                method = value.get("method")
                if method == "item/agentMessage/delta":
                    delta = str(params.get("delta") or "")
                    if delta:
                        state["response"] = ((state.get("response") or "") + delta)[:MAX_RESPONSE]
                        state["updated_at"] = _now()
                        state["persist"]()
                elif method == "item/completed":
                    item = params.get("item") or {}
                    if item.get("type") == "agentMessage":
                        state["response"] = str(item.get("text") or state.get("response") or "")[:MAX_RESPONSE]
                        state["updated_at"] = _now()
                        state["persist"]()
                elif method == "turn/completed":
                    turn = params.get("turn") or {}
                    state["status"] = "completed" if turn.get("status") == "completed" else "failed"
                    if state["status"] == "failed":
                        state["error"] = "Codex turn did not complete successfully"
                    else:
                        state.update(parse_codex_options(state.get("response") or ""))
                    state["updated_at"] = _now()
                    state["persist"]()
                    state["done"].set()
                elif method in {"item/commandExecution/requestApproval", "item/fileChange/requestApproval"}:
                    # This bridge is read-only and never grants remote approvals.
                    try:
                        self._write({"id": value.get("id"), "error": {"code": -32000, "message": "RAG UI bridge does not grant approvals"}})
                    except Exception:
                        pass
        finally:
            with self._lock:
                for pending in self._pending.values():
                    if pending.empty():
                        pending.put({"error": "Codex connection closed"})
                for state in self._turns.values():
                    state["status"] = "failed"
                    state["error"] = "Codex app-server connection closed"
                    state["updated_at"] = _now()
                    state["persist"]()
                    state["done"].set()

    def _ensure_thread(self, conversation_id: str) -> str:
        with self._lock:
            if self._thread_ids.get(conversation_id):
                return self._thread_ids[conversation_id]
        result = self._rpc(
            "thread/start",
            {
                "cwd": str(WORKSPACE),
                "approvalPolicy": "never",
                "sandbox": "read-only",
                "ephemeral": False,
            },
        )
        thread = result.get("thread") or {}
        thread_id = str(thread.get("id") or "")
        if not thread_id:
            raise RuntimeError("Codex did not return a thread id")
        with self._lock:
            self._thread_ids[conversation_id] = thread_id
        return thread_id

    def run(self, job: dict) -> None:
        thread_id = self._ensure_thread(job["run_id"])
        done = threading.Event()
        job["thread_id"] = thread_id
        job["status"] = "running"
        job["updated_at"] = _now()
        job["done"] = done
        job["persist"] = lambda: persist_job(job)
        with self._lock:
            self._turns[thread_id] = job
        try:
            self._rpc("turn/start", {"threadId": thread_id, "input": [{"type": "text", "text": job["prompt"], "text_elements": []}]})
            if not done.wait(timeout=float(os.getenv("CODEX_UI_BRIDGE_TIMEOUT_SECONDS", "900"))):
                job["status"] = "failed"
                job["error"] = "Codex turn timed out without a completion event"
                job["updated_at"] = _now()
                persist_job(job)
        except Exception as error:
            job["status"] = "failed"
            job["error"] = str(error)[:1000]
            job["updated_at"] = _now()
            persist_job(job)
        finally:
            with self._lock:
                self._turns.pop(thread_id, None)


def _public_job(job: dict) -> dict:
    return {
        key: job.get(key)
        for key in ("request_id", "run_id", "action", "status", "response", "message", "options", "recommended_option_id", "error", "thread_id", "created_at", "updated_at")
        if job.get(key) is not None
    }


def _job_path(request_id: str) -> Path:
    if not re.fullmatch(r"[a-f0-9]{32}", request_id):
        raise ValueError("invalid request id")
    return JOB_DIR / f"{request_id}.json"


def persist_job(job: dict) -> None:
    path = _job_path(job["request_id"])
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = _public_job(job)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def read_job(request_id: str) -> dict | None:
    try:
        path = _job_path(request_id)
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


class BridgeState:
    def __init__(self) -> None:
        self.token = _safe_token()
        self.codex = CodexAppServer()
        self.jobs: dict[str, dict] = {}
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="rag-codex-turn")
        self.lock = threading.Lock()

    def submit(self, body: dict) -> dict:
        action = str(body.get("action") or "")[:80]
        run_id = str(body.get("run_id") or "")[:160]
        prompt = str(body.get("prompt") or "")[:MAX_PROMPT]
        if not re.fullmatch(r"[A-Za-z0-9._:-]{1,160}", run_id):
            raise ValueError("invalid run_id")
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", action):
            raise ValueError("invalid action")
        if not prompt:
            raise ValueError("prompt is required")
        request_id = uuid.uuid4().hex
        job = {"request_id": request_id, "run_id": run_id, "action": action, "prompt": prompt, "status": "queued", "response": "", "created_at": _now(), "updated_at": _now()}
        with self.lock:
            self.jobs[request_id] = job
        persist_job(job)
        self.executor.submit(self.codex.run, job)
        return _public_job(job)

    def get(self, request_id: str) -> dict | None:
        with self.lock:
            job = self.jobs.get(request_id)
        return _public_job(job) if job else read_job(request_id)


class Handler(BaseHTTPRequestHandler):
    server_version = "ProVis-RAG-Codex-Bridge/1.0"

    def _authorized(self) -> bool:
        supplied = self.headers.get("X-ProVis-Codex-Bridge-Token", "")
        return bool(supplied) and hmac.compare_digest(supplied, self.server.state.token)  # type: ignore[attr-defined]

    def _json(self, status: int, payload: dict) -> None:
        raw = json.dumps(payload, default=str).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/health":
            self._json(200, {"status": "ok", "service": "codex-ui-bridge"})
            return
        if not self._authorized():
            self._json(401, {"detail": "bridge authentication required"})
            return
        if parsed.path.startswith("/v1/turns/"):
            request_id = parsed.path.rsplit("/", 1)[-1]
            job = self.server.state.get(request_id)  # type: ignore[attr-defined]
            self._json(200 if job else 404, job or {"detail": "turn not found"})
            return
        self._json(404, {"detail": "not found"})

    def do_POST(self) -> None:
        if not self._authorized():
            self._json(401, {"detail": "bridge authentication required"})
            return
        if urlparse(self.path).path != "/v1/turns":
            self._json(404, {"detail": "not found"})
            return
        try:
            length = int(self.headers.get("Content-Length") or "0")
            if length < 1 or length > MAX_BODY:
                raise ValueError("bounded JSON body required")
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            job = self.server.state.submit(body)  # type: ignore[attr-defined]
            self._json(202, job)
        except (ValueError, json.JSONDecodeError) as error:
            self._json(400, {"detail": str(error)})
        except Exception as error:
            self._json(503, {"detail": str(error)[:500]})

    def log_message(self, format: str, *args: object) -> None:
        return


class BridgeServer(ThreadingHTTPServer):
    def __init__(self, address: tuple[str, int], state: BridgeState):
        super().__init__(address, Handler)
        self.state = state


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bind", default=os.getenv("CODEX_UI_BRIDGE_BIND", "0.0.0.0"))
    parser.add_argument("--port", type=int, default=int(os.getenv("CODEX_UI_BRIDGE_PORT", "8768")))
    args = parser.parse_args()
    state = BridgeState()
    server = BridgeServer((args.bind, args.port), state)
    print(f"Codex UI bridge listening on {args.bind}:{args.port}; token file {TOKEN_FILE}", flush=True)
    try:
        server.serve_forever()
    finally:
        server.server_close()
        state.executor.shutdown(wait=False, cancel_futures=True)
        state.codex.process.terminate()


if __name__ == "__main__":
    main()
