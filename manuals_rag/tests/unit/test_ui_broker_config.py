from pathlib import Path
import os
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "apps" / "ui"))

from broker_config import apply_optional_broker_config, load_optional_broker_config


def test_absent_file_is_noop(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("INFERENCE_NODE_BROKER_URL", raising=False)
    assert load_optional_broker_config(tmp_path / "missing.env") == {}


def test_permitted_values_load(tmp_path: Path) -> None:
    path = tmp_path / "broker.env"
    path.write_text(
        "INFERENCE_NODE_BROKER_URL=http://172.28.0.1:8767\n"
        "INFERENCE_NODE_BROKER_PROTOCOL=openai\n"
        "INFERENCE_GATEWAY_FALLBACK_ENABLED=false\n",
        encoding="utf-8",
    )
    assert load_optional_broker_config(path) == {
        "INFERENCE_NODE_BROKER_URL": "http://172.28.0.1:8767",
        "INFERENCE_NODE_BROKER_PROTOCOL": "openai",
        "INFERENCE_GATEWAY_FALLBACK_ENABLED": "false",
    }


def test_environment_values_win(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "broker.env"
    path.write_text("INFERENCE_NODE_BROKER_PROTOCOL=openai\n", encoding="utf-8")
    monkeypatch.setenv("INFERENCE_NODE_BROKER_PROTOCOL", "legacy")
    apply_optional_broker_config(path)
    assert os.environ["INFERENCE_NODE_BROKER_PROTOCOL"] == "legacy"


@pytest.mark.parametrize(
    "content",
    [
        "UNEXPECTED=value\n",
        "INFERENCE_NODE_BROKER_URL=http://127.0.0.1:8767\n",
        "INFERENCE_GATEWAY_FALLBACK_ENABLED=maybe\n",
        "not-an-assignment\n",
    ],
)
def test_invalid_or_unexpected_values_fail_closed(tmp_path: Path, content: str) -> None:
    path = tmp_path / "broker.env"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(ValueError):
        load_optional_broker_config(path)
