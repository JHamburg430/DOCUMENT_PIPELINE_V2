#!/usr/bin/env python3
"""Validate alert routing, or prove delivery through an ephemeral loopback sink.

The default mode is read-only and performs no network requests. ``--local-delivery``
starts a caller-supplied Alertmanager binary with a temporary configuration whose
only receiver is a loopback HTTP server; repository receiver secrets are never
read and external delivery is impossible in that mode.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import shutil
import socket
import subprocess
import tempfile
import threading
import time
from typing import Any
from urllib.request import Request, urlopen

import yaml


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ALERTMANAGER_CONFIG = ROOT / "infra" / "alertmanager" / "alertmanager.yml"
DEFAULT_RULES = ROOT / "infra" / "prometheus" / "alerts.yml"
EXPECTED_RECEIVERS = {
    "critical": ("immediate-page", "manuals-rag-critical"),
    "warning": ("operations-ticket", "manuals-rag-warning"),
}
EXPECTED_URL_FILES = {
    "manuals-rag-critical": "/run/secrets/alertmanager_critical_webhook_url",
    "manuals-rag-warning": "/run/secrets/alertmanager_warning_webhook_url",
}


class ContractError(ValueError):
    """Raised when alerting configuration violates the repository contract."""


def _load_yaml(path: Path) -> dict[str, Any]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ContractError(f"{path} must contain a YAML mapping")
    return payload


def _parse_equality_matcher(matcher: str) -> tuple[str, str]:
    if "=" not in matcher or "=~" in matcher or "!=" in matcher:
        raise ContractError(f"only exact equality matchers are permitted: {matcher!r}")
    key, value = matcher.split("=", 1)
    return key.strip(), value.strip().strip('"')


def _route_matches(route: dict[str, Any], labels: dict[str, str]) -> bool:
    return all(
        labels.get(key) == value
        for key, value in map(_parse_equality_matcher, route.get("matchers", []))
    )


def select_receiver(config: dict[str, Any], labels: dict[str, str]) -> str:
    root = config.get("route")
    if not isinstance(root, dict) or not root.get("receiver"):
        raise ContractError("Alertmanager root route and receiver are required")
    for child in root.get("routes", []):
        if _route_matches(child, labels):
            return str(child["receiver"])
    return str(root["receiver"])


def validate_contract(
    alertmanager: dict[str, Any], rules: dict[str, Any]
) -> dict[str, Any]:
    failures: list[str] = []
    receivers = {
        receiver.get("name"): receiver
        for receiver in alertmanager.get("receivers", [])
        if isinstance(receiver, dict)
    }
    if alertmanager.get("route", {}).get("receiver") != "unmatched-alerts":
        failures.append("the root route must fail closed to unmatched-alerts")
    for severity, (escalation, expected_receiver) in EXPECTED_RECEIVERS.items():
        labels = {
            "service": "manuals-rag",
            "owner": "manuals-rag-operations",
            "severity": severity,
            "escalation": escalation,
        }
        try:
            actual_receiver = select_receiver(alertmanager, labels)
        except ContractError as exc:
            failures.append(str(exc))
            continue
        if actual_receiver != expected_receiver:
            failures.append(
                f"{severity} route resolved to {actual_receiver}, expected {expected_receiver}"
            )
        receiver = receivers.get(expected_receiver, {})
        webhooks = receiver.get("webhook_configs", [])
        if len(webhooks) != 1:
            failures.append(f"{expected_receiver} must have exactly one webhook config")
            continue
        webhook = webhooks[0]
        if "url" in webhook:
            failures.append(f"{expected_receiver} must not contain an inline webhook URL")
        if webhook.get("url_file") != EXPECTED_URL_FILES[expected_receiver]:
            failures.append(f"{expected_receiver} must use its declared secret URL file")
        if webhook.get("send_resolved") is not True:
            failures.append(f"{expected_receiver} must send resolved notifications")

    alerts: list[dict[str, Any]] = []
    for group in rules.get("groups", []):
        for rule in group.get("rules", []):
            if not rule.get("alert"):
                continue
            labels = rule.get("labels", {})
            severity = labels.get("severity")
            expected = EXPECTED_RECEIVERS.get(severity)
            if labels.get("service") != "manuals-rag":
                failures.append(f"{rule['alert']} is missing service=manuals-rag")
            if labels.get("owner") != "manuals-rag-operations":
                failures.append(f"{rule['alert']} is missing its named owner")
            if expected is None:
                failures.append(f"{rule['alert']} has unsupported severity {severity!r}")
            elif labels.get("escalation") != expected[0]:
                failures.append(f"{rule['alert']} has an invalid escalation policy")
            if not rule.get("annotations", {}).get("runbook"):
                failures.append(f"{rule['alert']} is missing a runbook annotation")
            alerts.append({"alert": rule["alert"], "labels": labels})
    if not alerts:
        failures.append("no alerting rules were found")
    if failures:
        raise ContractError("; ".join(failures))
    return {
        "alert_count": len(alerts),
        "owner": "manuals-rag-operations",
        "routes": {
            severity: select_receiver(
                alertmanager,
                {
                    "service": "manuals-rag",
                    "owner": "manuals-rag-operations",
                    "severity": severity,
                    "escalation": escalation,
                },
            )
            for severity, (escalation, _) in EXPECTED_RECEIVERS.items()
        },
        "external_requests": 0,
    }


def make_loopback_config(config: dict[str, Any], webhook_url: str) -> dict[str, Any]:
    if not webhook_url.startswith("http://127.0.0.1:"):
        raise ContractError("local verification webhook must use 127.0.0.1")
    rendered = deepcopy(config)
    rendered["route"]["group_wait"] = "0s"
    rendered["route"]["group_interval"] = "1s"
    for receiver in rendered.get("receivers", []):
        if receiver.get("name") not in EXPECTED_URL_FILES:
            continue
        for webhook in receiver.get("webhook_configs", []):
            webhook.pop("url_file", None)
            webhook["url"] = webhook_url
    return rendered


class _CaptureHandler(BaseHTTPRequestHandler):
    requests: list[dict[str, Any]] = []

    def do_POST(self) -> None:  # noqa: N802 - stdlib handler API
        length = int(self.headers.get("Content-Length", "0"))
        self.__class__.requests.append(json.loads(self.rfile.read(length)))
        self.send_response(200)
        self.end_headers()

    def log_message(self, format: str, *args: object) -> None:
        return


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _wait_ready(url: str, process: subprocess.Popen[str], timeout: float = 10.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            _, stderr = process.communicate()
            raise RuntimeError(f"Alertmanager exited before ready: {stderr.strip()}")
        try:
            with urlopen(url, timeout=0.5) as response:
                if response.status == 200:
                    return
        except OSError:
            time.sleep(0.1)
    raise TimeoutError("Alertmanager did not become ready")


def verify_local_delivery(
    config: dict[str, Any], *, alertmanager_binary: str
) -> dict[str, Any]:
    resolved = shutil.which(alertmanager_binary)
    if resolved is None:
        raise ContractError(f"Alertmanager binary not found: {alertmanager_binary}")
    _CaptureHandler.requests = []
    capture = ThreadingHTTPServer(("127.0.0.1", 0), _CaptureHandler)
    capture_thread = threading.Thread(target=capture.serve_forever, daemon=True)
    capture_thread.start()
    alertmanager_port = _free_port()
    capture_url = f"http://127.0.0.1:{capture.server_port}/alerts"
    rendered = make_loopback_config(config, capture_url)
    try:
        with tempfile.TemporaryDirectory(prefix="manuals-rag-alertmanager-") as temp:
            temp_root = Path(temp)
            config_path = temp_root / "alertmanager.yml"
            config_path.write_text(yaml.safe_dump(rendered, sort_keys=False), encoding="utf-8")
            process = subprocess.Popen(
                [
                    resolved,
                    f"--config.file={config_path}",
                    f"--storage.path={temp_root / 'data'}",
                    f"--web.listen-address=127.0.0.1:{alertmanager_port}",
                    "--cluster.listen-address=",
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                text=True,
            )
            try:
                base_url = f"http://127.0.0.1:{alertmanager_port}"
                _wait_ready(f"{base_url}/-/ready", process)
                now = datetime.now(timezone.utc)
                # Deliver warning first: a simultaneously active critical alert is
                # intentionally configured to inhibit warnings for this service.
                for expected_count, (severity, (escalation, _)) in enumerate(
                    reversed(tuple(EXPECTED_RECEIVERS.items())), start=1
                ):
                    alert = {
                        "labels": {
                            "alertname": f"ManualsRagLocalDelivery{severity.title()}",
                            "service": "manuals-rag",
                            "owner": "manuals-rag-operations",
                            "severity": severity,
                            "escalation": escalation,
                        },
                        "annotations": {"summary": "loopback delivery verification"},
                        "startsAt": now.isoformat(),
                        "endsAt": (now + timedelta(minutes=5)).isoformat(),
                        "generatorURL": "http://127.0.0.1/local-verification",
                    }
                    request = Request(
                        f"{base_url}/api/v2/alerts",
                        data=json.dumps([alert]).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with urlopen(request, timeout=2) as response:
                        if response.status != 200:
                            raise RuntimeError(
                                f"Alertmanager returned HTTP {response.status}"
                            )
                    deadline = time.monotonic() + 10.0
                    while (
                        len(_CaptureHandler.requests) < expected_count
                        and time.monotonic() < deadline
                    ):
                        time.sleep(0.1)
                delivered = {item.get("receiver") for item in _CaptureHandler.requests}
                expected = {receiver for _, receiver in EXPECTED_RECEIVERS.values()}
                if not expected.issubset(delivered):
                    raise RuntimeError(
                        f"missing loopback deliveries: {sorted(expected - delivered)}"
                    )
                return {
                    "delivery": "verified-loopback-only",
                    "receivers": sorted(delivered),
                    "notifications": len(_CaptureHandler.requests),
                    "external_requests": 0,
                }
            finally:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)
    finally:
        capture.shutdown()
        capture.server_close()
        capture_thread.join(timeout=2)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_ALERTMANAGER_CONFIG)
    parser.add_argument("--rules", type=Path, default=DEFAULT_RULES)
    parser.add_argument("--local-delivery", action="store_true")
    parser.add_argument("--alertmanager-binary", default="alertmanager")
    args = parser.parse_args()
    try:
        config = _load_yaml(args.config)
        rules = _load_yaml(args.rules)
        result = validate_contract(config, rules)
        result["mode"] = "dry-run"
        if args.local_delivery:
            result.update(
                verify_local_delivery(
                    config, alertmanager_binary=args.alertmanager_binary
                )
            )
            result["mode"] = "local-delivery"
    except (ContractError, OSError, RuntimeError, TimeoutError) as exc:
        print(json.dumps({"status": "FAIL", "error": str(exc)}, sort_keys=True))
        return 2
    print(json.dumps({"status": "PASS", **result}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
