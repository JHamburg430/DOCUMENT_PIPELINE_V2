from __future__ import annotations

from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[2]
WRAPPER = ROOT / "scripts" / "maintenance" / "run_runtime_volume_evidence_capture_compose.sh"


def test_runtime_volume_capture_wrapper_has_valid_shell_syntax() -> None:
    result = subprocess.run(["bash", "-n", str(WRAPPER)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_runtime_volume_capture_wrapper_is_immutable_and_minimally_writable() -> None:
    text = WRAPPER.read_text(encoding="utf-8")

    assert "api_image=\"$(docker inspect --format '{{.Image}}'" in text
    assert '[[ "$api_image" == sha256:* ]]' in text
    assert '--volume "$workspace_root:$workspace_root:ro"' in text
    assert '--volume "$output_parent:$output_parent:rw"' in text
    assert "/run/secrets/runtime-volume-redis-password:ro" in text
    assert "/run/secrets/runtime-volume-postgres-dsn:ro" in text
    assert "--read-only --security-opt no-new-privileges:true --cap-drop ALL" in text
    assert "--volume /var/run/docker.sock:/var/run/docker.sock" in text
    assert "docker compose" in text
    assert "MANUALS_REDIS_VOLUME_NAME MANUALS_PROMETHEUS_VOLUME_NAME MANUALS_GRAFANA_VOLUME_NAME" in text
    assert "compose down" not in text
    assert "volume create" not in text
    assert "volume rm" not in text
    assert "pip install" not in text


def test_wrapper_passes_secret_file_paths_not_secret_values() -> None:
    text = WRAPPER.read_text(encoding="utf-8")

    assert "--env MANUALS_RAG_REDIS_PASSWORD_FILE=/run/secrets/" in text
    assert "--env MANUALS_RAG_POSTGRES_DSN_FILE=/run/secrets/" in text
    assert "$(<" not in text
    assert "cat $redis_secret" not in text
    assert "cat $postgres_secret" not in text
