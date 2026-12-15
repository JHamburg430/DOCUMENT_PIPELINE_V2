from __future__ import annotations

import base64
import hashlib
import hmac
import json
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from apps.ui import server as ui_server


UI_DIR = Path(__file__).resolve().parents[2] / "apps" / "ui"


def _b64(value: dict) -> str:
    return base64.urlsafe_b64encode(json.dumps(value, separators=(",", ":")).encode()).decode().rstrip("=")


def _jwt(secret: str, *, role: str = "admin", exp: float | None = None) -> str:
    header = _b64({"alg": "HS256", "typ": "JWT"})
    payload = _b64({
        "sub": "ui-test-user",
        "tenant_id": "tenant-test",
        "role": role,
        "exp": exp if exp is not None else time.time() + 300,
    })
    signature = hmac.new(secret.encode(), f"{header}.{payload}".encode("ascii"), hashlib.sha256).digest()
    encoded_signature = base64.urlsafe_b64encode(signature).decode().rstrip("=")
    return f"{header}.{payload}.{encoded_signature}"


def _serve(*, unsafe: bool = False, debug: bool = False, bind_identity: str = "127.0.0.1"):
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), ui_server.ManualsRagUiHandler)
    httpd.ui_unsafe_local_mode = unsafe
    httpd.ui_debug_mode = debug
    httpd.ui_bind_host = bind_identity
    thread = Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    return httpd


def _request(httpd, path: str, *, method: str = "GET", token: str = "", headers: dict | None = None):
    merged = dict(headers or {})
    if token:
        merged["Authorization"] = f"Bearer {token}"
    body = b"{}" if method == "POST" else None
    return urlopen(Request(f"http://127.0.0.1:{httpd.server_port}{path}", data=body, headers=merged, method=method), timeout=5)


def test_local_routes_fail_closed_and_emit_security_headers(monkeypatch):
    monkeypatch.setattr(ui_server, "UI_JWT_SECRET", "test-secret")
    httpd = _serve()
    try:
        with pytest.raises(HTTPError) as denied:
            _request(httpd, "/local/production-readiness")
        assert denied.value.code == 401
        assert denied.value.headers["WWW-Authenticate"] == "Bearer"
        assert denied.value.headers["X-Content-Type-Options"] == "nosniff"
        assert denied.value.headers["X-Frame-Options"] == "DENY"
        assert "frame-ancestors 'none'" in denied.value.headers["Content-Security-Policy"]
        assert json.loads(denied.value.read()) == {"detail": "Authentication required."}
    finally:
        httpd.shutdown()


def test_debug_console_bypasses_browser_auth_in_nonproduction(monkeypatch):
    monkeypatch.setattr(ui_server, "UI_JWT_SECRET", "")
    httpd = _serve(debug=True, bind_identity="0.0.0.0")
    try:
        with _request(httpd, "/local/auth/session", method="POST") as response:
            payload = json.loads(response.read())
        assert response.status == 201
        assert payload["principal"]["subject"] == "unsafe-loopback-developer"
    finally:
        httpd.shutdown()


@pytest.mark.parametrize("token", ["not-a-jwt", "expired"])
def test_invalid_and_expired_bearer_tokens_are_rejected(monkeypatch, token):
    secret = "test-secret"
    monkeypatch.setattr(ui_server, "UI_JWT_SECRET", secret)
    token = _jwt(secret, exp=time.time() - 120) if token == "expired" else token
    httpd = _serve()
    try:
        with pytest.raises(HTTPError) as denied:
            _request(httpd, "/local/production-readiness", token=token)
        assert denied.value.code == 401
        assert b"test-secret" not in denied.value.read()
    finally:
        httpd.shutdown()


def test_roles_are_enforced_before_route_execution(monkeypatch):
    secret = "test-secret"
    monkeypatch.setattr(ui_server, "UI_JWT_SECRET", secret)
    httpd = _serve()
    try:
        with pytest.raises(HTTPError) as read_denied:
            _request(httpd, "/local/production-readiness", token=_jwt(secret, role="end_user"))
        assert read_denied.value.code == 403
        with pytest.raises(HTTPError) as mutation_denied:
            _request(httpd, "/local/question-matrix/clear", method="POST", token=_jwt(secret, role="auditor"))
        assert mutation_denied.value.code == 403
    finally:
        httpd.shutdown()


def test_cookie_session_mutations_require_csrf(monkeypatch):
    secret = "test-secret"
    monkeypatch.setattr(ui_server, "UI_JWT_SECRET", secret)
    monkeypatch.setattr(ui_server, "UI_SESSIONS", {})
    httpd = _serve()
    try:
        with _request(httpd, "/local/auth/session", method="POST", token=_jwt(secret)) as response:
            payload = json.loads(response.read())
            cookie = response.headers["Set-Cookie"].split(";", 1)[0]
        assert payload["csrf_token"]
        assert "HttpOnly" in response.headers["Set-Cookie"]
        assert "SameSite=Strict" in response.headers["Set-Cookie"]

        with pytest.raises(HTTPError) as missing:
            _request(httpd, "/local/not-a-route", method="POST", headers={"Cookie": cookie})
        assert missing.value.code == 403
        assert json.loads(missing.value.read())["detail"] == "CSRF validation failed."

        with pytest.raises(HTTPError) as accepted_then_missing:
            _request(
                httpd,
                "/local/not-a-route",
                method="POST",
                headers={"Cookie": cookie, "X-CSRF-Token": payload["csrf_token"]},
            )
        assert accepted_then_missing.value.code == 404
    finally:
        httpd.shutdown()


def test_session_expiry_is_capped_by_short_lived_identity_token(monkeypatch):
    secret = "test-secret"
    token_expiry = time.time() + 90
    monkeypatch.setattr(ui_server, "UI_JWT_SECRET", secret)
    monkeypatch.setattr(ui_server, "UI_SESSION_TTL_SECONDS", 3600)
    monkeypatch.setattr(ui_server, "UI_SESSIONS", {})
    httpd = _serve()
    try:
        with _request(httpd, "/local/auth/session", method="POST", token=_jwt(secret, exp=token_expiry)) as response:
            payload = json.loads(response.read())
            cookie = response.headers["Set-Cookie"]
        assert payload["expires_at"] <= token_expiry
        assert payload["principal"] == {
            "subject": "ui-test-user",
            "role": "admin",
            "tenant_id": "tenant-test",
        }
        max_age = int(next(part.split("=", 1)[1] for part in cookie.split(";") if part.strip().startswith("Max-Age=")))
        assert 1 <= max_age <= 90
    finally:
        httpd.shutdown()


def test_logout_revokes_server_session_and_clears_httponly_cookie(monkeypatch):
    secret = "test-secret"
    monkeypatch.setattr(ui_server, "UI_JWT_SECRET", secret)
    monkeypatch.setattr(ui_server, "UI_SESSIONS", {})
    httpd = _serve()
    try:
        with _request(httpd, "/local/auth/session", method="POST", token=_jwt(secret, role="end_user")) as response:
            payload = json.loads(response.read())
            cookie = response.headers["Set-Cookie"].split(";", 1)[0]
        with _request(
            httpd,
            "/local/auth/logout",
            method="POST",
            headers={"Cookie": cookie, "X-CSRF-Token": payload["csrf_token"]},
        ) as response:
            assert json.loads(response.read()) == {"signed_out": True}
            cleared = response.headers["Set-Cookie"]
        assert "Max-Age=0" in cleared
        assert "HttpOnly" in cleared
        with pytest.raises(HTTPError) as denied:
            _request(httpd, "/local/agent-chat/current", headers={"Cookie": cookie})
        assert denied.value.code == 401
    finally:
        httpd.shutdown()


def test_debug_console_starts_without_browser_signin_gate():
    app_js = (UI_DIR / "app.js").read_text(encoding="utf-8")
    index_html = (UI_DIR / "index.html").read_text(encoding="utf-8")

    assert 'id="auth-gate"' not in index_html
    assert 'id="auth-token"' not in index_html
    assert 'id="auth-signout"' not in index_html
    assert "setupAuthenticationControls();" not in app_js
    assert "await startApplication();" in app_js
    assert "localStorage.setItem(\"identity" not in app_js
    assert "sessionStorage" not in app_js
    assert "console.log(identityToken" not in app_js


def test_unsafe_local_escape_hatch_requires_loopback_binding(monkeypatch):
    monkeypatch.setattr(ui_server, "UI_JWT_SECRET", "")
    httpd = _serve(unsafe=True, bind_identity="0.0.0.0")
    try:
        with pytest.raises(HTTPError) as denied:
            _request(httpd, "/local/not-a-route")
        assert denied.value.code == 401
    finally:
        httpd.shutdown()


def test_proxy_replaces_browser_identity_with_server_credential(monkeypatch):
    observed = {}

    class Upstream(BaseHTTPRequestHandler):
        def do_GET(self):
            observed["authorization"] = self.headers.get("Authorization")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"ok":true}')

        def log_message(self, *_args):
            return

    upstream = ThreadingHTTPServer(("127.0.0.1", 0), Upstream)
    Thread(target=upstream.serve_forever, daemon=True).start()
    secret = "test-secret"
    monkeypatch.setattr(ui_server, "UI_JWT_SECRET", secret)
    monkeypatch.setattr(ui_server, "UI_UPSTREAM_TOKEN", "server-scoped-token")
    monkeypatch.setattr(ui_server, "API_BASE", f"http://127.0.0.1:{upstream.server_port}")
    httpd = _serve()
    try:
        with _request(httpd, "/api/ready", token=_jwt(secret)) as response:
            assert json.loads(response.read()) == {"ok": True}
        assert observed["authorization"] == "Bearer server-scoped-token"
    finally:
        httpd.shutdown()
        upstream.shutdown()


def test_production_startup_rejects_unauthenticated_or_unsafe_configuration(monkeypatch):
    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setattr(ui_server, "UI_JWT_SECRET", "")
    monkeypatch.setattr(ui_server, "UI_UPSTREAM_TOKEN", "")
    monkeypatch.setattr(ui_server, "UI_UNSAFE_LOCAL_MODE", True)
    monkeypatch.setattr(ui_server, "UI_BIND_HOST", "127.0.0.1")
    with pytest.raises(RuntimeError, match="forbidden in production"):
        ui_server._validate_ui_startup()


def test_production_startup_rejects_debug_console(monkeypatch):
    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setattr(ui_server, "UI_DEBUG_MODE", True)
    monkeypatch.setattr(ui_server, "UI_UNSAFE_LOCAL_MODE", False)
    monkeypatch.setattr(ui_server, "UI_JWT_SECRET", "configured-secret")
    monkeypatch.setattr(ui_server, "UI_UPSTREAM_TOKEN", "server-scoped-token")
    with pytest.raises(RuntimeError, match="UI_DEBUG_MODE is forbidden"):
        ui_server._validate_ui_startup()
