from __future__ import annotations

import datetime as dt
import importlib.util
import json
import subprocess
from pathlib import Path

import pytest


MODULE_PATH = (
    Path(__file__).resolve().parents[2] / "scripts/release/supply_chain_gate.py"
)
SPEC = importlib.util.spec_from_file_location("supply_chain_gate", MODULE_PATH)
assert SPEC and SPEC.loader
gate = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(gate)


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def digest_reference(name: str, character: str) -> str:
    return f"registry.local/{name}@sha256:{character * 64}"


def base_policy() -> dict:
    return {
        "schema_version": 1,
        "dependencies": {
            "manifest": "requirements.txt",
            "lock_binding": "release_manifest_sha256",
            "require_exact_top_level_pins": True,
        },
        "production_compose": "infra/compose.yml",
        "production_dockerfile": "infra/Dockerfile.production",
        "required_images": ["APP_IMAGE", "DB_IMAGE"],
        "required_build_args": ["PYTHON_BASE_IMAGE"],
        "build_inputs": ["app"],
        "sbom": {
            "format": "cyclonedx-json",
            "completeness_property": "manuals-rag:final-image-complete",
        },
        "scan": {
            "deny_severities": ["CRITICAL", "HIGH"],
            "max_report_age_hours": 24,
            "max_database_age_hours": 48,
        },
        "licenses": {
            "allow_unknown": False,
            "deny": ["AGPL-3.0-ONLY", "GPL-3.0-ONLY"],
        },
    }


def create_repo(tmp_path: Path) -> tuple[Path, Path]:
    root = tmp_path / "repo"
    (root / "app").mkdir(parents=True)
    (root / "infra").mkdir()
    (root / "evidence").mkdir()
    (root / "app/main.py").write_text("print('ok')\n", encoding="utf-8")
    (root / "requirements.txt").write_text(
        "--extra-index-url https://packages.example/simple\nfastapi==1.2.3\n",
        encoding="utf-8",
    )
    (root / "infra/compose.yml").write_text(
        "services:\n  app:\n    image: ${APP_IMAGE:?required}\n"
        "  db:\n    image: ${DB_IMAGE:?required}\n",
        encoding="utf-8",
    )
    (root / "infra/Dockerfile.production").write_text(
        "ARG PYTHON_BASE_IMAGE\nFROM ${PYTHON_BASE_IMAGE}\n"
        "COPY requirements.txt /tmp/requirements.txt\n"
        "RUN python -m pip install -r /tmp/requirements.txt\n",
        encoding="utf-8",
    )
    policy_path = root / "infra/policy.json"
    write_json(policy_path, base_policy())
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    subprocess.run(["git", "config", "user.email", "test@example.invalid"], cwd=root, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=root, check=True)
    subprocess.run(["git", "add", "."], cwd=root, check=True)
    subprocess.run(["git", "commit", "-qm", "fixture"], cwd=root, check=True)
    return root, policy_path


def image_lock() -> dict:
    return {
        "schema_version": 1,
        "images": {
            "APP_IMAGE": digest_reference("app", "a"),
            "DB_IMAGE": digest_reference("db", "b"),
        },
        "build_args": {"PYTHON_BASE_IMAGE": digest_reference("python", "c")},
    }


def sbom(complete: bool = True) -> dict:
    return {
        "bomFormat": "CycloneDX",
        "specVersion": "1.5",
        "version": 1,
        "metadata": {
            "properties": [
                {
                    "name": "manuals-rag:final-image-complete",
                    "value": "true" if complete else "false",
                }
            ]
        },
        "components": [
            {
                "type": "library",
                "name": "fastapi",
                "version": "1.2.3",
                "purl": "pkg:pypi/fastapi@1.2.3",
            },
            {
                "type": "library",
                "name": "starlette",
                "version": "9.8.7",
                "purl": "pkg:pypi/starlette@9.8.7",
            },
        ],
    }


def scan_report(sbom_sha256: str, now: dt.datetime) -> dict:
    timestamp = now.isoformat().replace("+00:00", "Z")
    return {
        "schema_version": 1,
        "complete": True,
        "generated_at": timestamp,
        "sbom_sha256": sbom_sha256,
        "scanner": {
            "name": "offline-scanner",
            "version": "1.0.0",
            "database_updated_at": timestamp,
        },
        "vulnerabilities": [],
        "licenses": [
            {"package": "fastapi==1.2.3", "license_id": "MIT", "status": "allowed"},
            {
                "package": "starlette==9.8.7",
                "license_id": "BSD-3-CLAUSE",
                "status": "allowed",
            },
        ],
    }


def test_requirement_manifest_requires_exact_pins(tmp_path: Path) -> None:
    requirements = tmp_path / "requirements.txt"
    requirements.write_text("thing>=1.0\n", encoding="utf-8")

    with pytest.raises(gate.GateError, match="exact == pin"):
        gate.parse_requirement_manifest(requirements)


def test_requirement_manifest_rejects_direct_urls(tmp_path: Path) -> None:
    requirements = tmp_path / "requirements.txt"
    requirements.write_text("https://example.invalid/pkg.whl\n", encoding="utf-8")

    with pytest.raises(gate.GateError, match="direct URL"):
        gate.parse_requirement_manifest(requirements)


def test_images_lock_requires_digest_and_exact_inventory() -> None:
    policy = base_policy()
    unlocked = image_lock()
    unlocked["images"]["APP_IMAGE"] = "registry.local/app:latest"

    with pytest.raises(gate.GateError, match="immutable"):
        gate.validate_images_lock(
            unlocked, policy["required_images"], policy["required_build_args"]
        )


def test_sbom_requires_final_image_completeness() -> None:
    policy = base_policy()

    with pytest.raises(gate.GateError, match="final-image-complete"):
        gate.validate_sbom(
            sbom(complete=False), [{"name": "fastapi", "version": "1.2.3"}], policy
        )


def test_scan_rejects_release_blocking_vulnerability() -> None:
    policy = base_policy()
    now = dt.datetime(2026, 10, 22, tzinfo=dt.timezone.utc)
    sbom_document = sbom()
    inventory = gate.validate_sbom(
        sbom_document, [{"name": "fastapi", "version": "1.2.3"}], policy
    )
    report = scan_report("a" * 64, now)
    report["vulnerabilities"] = [
        {
            "id": "CVE-2099-0001",
            "package": "fastapi==1.2.3",
            "severity": "HIGH",
            "status": "affected",
        }
    ]

    with pytest.raises(gate.GateError, match="release-blocking"):
        gate.validate_scan_report(report, "a" * 64, inventory, policy, now)


def test_scan_rejects_incomplete_or_unknown_license_results() -> None:
    policy = base_policy()
    now = dt.datetime(2026, 10, 22, tzinfo=dt.timezone.utc)
    inventory = gate.validate_sbom(
        sbom(), [{"name": "fastapi", "version": "1.2.3"}], policy
    )
    report = scan_report("a" * 64, now)
    report["licenses"] = [
        {"package": "fastapi==1.2.3", "license_id": "UNKNOWN", "status": "allowed"}
    ]

    with pytest.raises(gate.GateError, match="unknown license"):
        gate.validate_scan_report(report, "a" * 64, inventory, policy, now)


def test_scan_rejects_stale_evidence() -> None:
    policy = base_policy()
    now = dt.datetime(2026, 10, 22, tzinfo=dt.timezone.utc)
    inventory = gate.validate_sbom(
        sbom(), [{"name": "fastapi", "version": "1.2.3"}], policy
    )
    report = scan_report("a" * 64, now - dt.timedelta(hours=25))

    with pytest.raises(gate.GateError, match="stale"):
        gate.validate_scan_report(report, "a" * 64, inventory, policy, now)


def test_scan_rejects_denied_license_inside_expression() -> None:
    policy = base_policy()
    now = dt.datetime(2026, 10, 22, tzinfo=dt.timezone.utc)
    inventory = gate.validate_sbom(
        sbom(), [{"name": "fastapi", "version": "1.2.3"}], policy
    )
    report = scan_report("a" * 64, now)
    report["licenses"][0]["license_id"] = "MIT OR GPL-3.0-ONLY"

    with pytest.raises(gate.GateError, match="denied license"):
        gate.validate_scan_report(report, "a" * 64, inventory, policy, now)


def test_create_and_verify_bundle_then_detect_tampering(tmp_path: Path) -> None:
    root, policy_path = create_repo(tmp_path)
    now = dt.datetime(2026, 10, 22, 12, 0, tzinfo=dt.timezone.utc)
    images_path = root / "evidence/images.lock.json"
    sbom_path = root / "evidence/sbom.cdx.json"
    scan_path = root / "evidence/scan.json"
    write_json(images_path, image_lock())
    write_json(sbom_path, sbom())
    write_json(scan_path, scan_report(gate.sha256_file(sbom_path), now))
    subprocess.run(["git", "add", "."], cwd=root, check=True)
    subprocess.run(["git", "commit", "-qm", "evidence"], cwd=root, check=True)
    output = root / "evidence/release.bundle.json"
    arguments = type(
        "Arguments",
        (),
        {
            "root": root,
            "policy": policy_path,
            "images_lock": images_path,
            "sbom": sbom_path,
            "scan_report": scan_path,
            "output": output,
            "builder_id": "test-builder",
            "invocation_id": "test-invocation",
            "allow_dirty": False,
            "now": now,
        },
    )()

    bundle = gate.create_bundle(arguments)
    gate.verify_bundle(root, bundle, now=now)

    (root / "app/main.py").write_text("print('tampered')\n", encoding="utf-8")
    with pytest.raises(gate.GateError, match="checksum mismatch"):
        gate.verify_bundle(root, bundle, now=now)


def test_repository_policy_passes_static_audit() -> None:
    root = Path(__file__).resolve().parents[2]
    policy = json.loads(
        (root / "infra/release/supply-chain-policy.json").read_text(encoding="utf-8")
    )

    dependencies = gate.validate_static_policy(root, policy)

    assert len(dependencies) >= 20


def test_generated_release_evidence_is_ignored_by_git_and_docker() -> None:
    root = Path(__file__).resolve().parents[2]
    git_ignores = set((root.parent / ".gitignore").read_text(encoding="utf-8").splitlines())
    docker_ignores = set((root / ".dockerignore").read_text(encoding="utf-8").splitlines())

    assert "manuals_rag/release-evidence/" in git_ignores
    assert "release-evidence" in docker_ignores
