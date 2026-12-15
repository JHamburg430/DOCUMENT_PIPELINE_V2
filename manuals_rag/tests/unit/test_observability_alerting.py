from __future__ import annotations

from copy import deepcopy
import importlib.util
from pathlib import Path
import subprocess
import sys

import pytest
import yaml


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "health" / "verify_alertmanager_delivery.py"
spec = importlib.util.spec_from_file_location("verify_alertmanager_delivery", SCRIPT)
assert spec and spec.loader
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def _yaml(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def test_alerting_contract_routes_every_repository_alert() -> None:
    config = _yaml(ROOT / "infra" / "alertmanager" / "alertmanager.yml")
    rules = _yaml(ROOT / "infra" / "prometheus" / "alerts.yml")

    result = module.validate_contract(config, rules)

    assert result == {
        "alert_count": 5,
        "owner": "manuals-rag-operations",
        "routes": {
            "critical": "manuals-rag-critical",
            "warning": "manuals-rag-warning",
        },
        "external_requests": 0,
    }


def test_unowned_or_mislabeled_alert_fails_closed() -> None:
    config = _yaml(ROOT / "infra" / "alertmanager" / "alertmanager.yml")

    assert (
        module.select_receiver(
            config,
            {
                "service": "manuals-rag",
                "severity": "critical",
                "escalation": "immediate-page",
            },
        )
        == "unmatched-alerts"
    )


def test_inline_receiver_url_is_rejected() -> None:
    config = _yaml(ROOT / "infra" / "alertmanager" / "alertmanager.yml")
    rules = _yaml(ROOT / "infra" / "prometheus" / "alerts.yml")
    mutated = deepcopy(config)
    webhook = mutated["receivers"][1]["webhook_configs"][0]
    webhook["url"] = "https://example.invalid/secret"

    with pytest.raises(module.ContractError, match="must not contain an inline"):
        module.validate_contract(mutated, rules)


def test_loopback_render_removes_all_secret_url_files() -> None:
    config = _yaml(ROOT / "infra" / "alertmanager" / "alertmanager.yml")

    rendered = module.make_loopback_config(config, "http://127.0.0.1:43123/alerts")

    serialized = yaml.safe_dump(rendered)
    assert "url_file" not in serialized
    assert "https://" not in serialized
    assert serialized.count("http://127.0.0.1:43123/alerts") == 2


def test_loopback_render_rejects_non_loopback_sink() -> None:
    config = _yaml(ROOT / "infra" / "alertmanager" / "alertmanager.yml")

    with pytest.raises(module.ContractError, match="must use 127.0.0.1"):
        module.make_loopback_config(config, "https://example.invalid/alerts")


def test_default_verifier_is_non_delivering_dry_run() -> None:
    result = subprocess.run(
        [sys.executable, str(SCRIPT)],
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert '"mode": "dry-run"' in result.stdout
    assert '"external_requests": 0' in result.stdout
