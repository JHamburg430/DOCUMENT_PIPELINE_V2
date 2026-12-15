#!/usr/bin/env python3
"""Offline, fail-closed supply-chain release gate for Manuals RAG.

The gate intentionally does not contact package indexes, registries, or scanner
databases.  CI/build infrastructure is expected to produce the image lock, a
CycloneDX SBOM, and a normalized scan report.  This script verifies and binds
those artifacts into a deterministic release manifest and can later verify that
the manifest still describes the exact bytes being promoted.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import importlib.metadata
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Iterable


SCHEMA_VERSION = 1
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
IMAGE_DIGEST_RE = re.compile(r"^[^\s@]+@sha256:([0-9a-f]{64})$")
REQ_PIN_RE = re.compile(
    r"^(?P<name>[A-Za-z0-9][A-Za-z0-9._-]*)(?:\[[A-Za-z0-9_,.-]+\])?"
    r"==(?P<version>[^\s;]+)(?:\s*;.*)?$"
)


class GateError(ValueError):
    """A release input violated the fail-closed policy."""


def _load_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise GateError(f"cannot read JSON {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise GateError(f"JSON root must be an object: {path}")
    return value


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_directory(path: Path) -> tuple[str, int]:
    """Hash a source directory without including transient interpreter output."""

    digest = hashlib.sha256()
    size = 0
    files = sorted(
        candidate
        for candidate in path.rglob("*")
        if candidate.is_file()
        and "__pycache__" not in candidate.parts
        and candidate.suffix not in {".pyc", ".pyo"}
    )
    if not files:
        raise GateError(f"build input directory is empty: {path}")
    for candidate in files:
        if candidate.is_symlink():
            raise GateError(f"build input contains a symbolic link: {candidate}")
        relative = candidate.relative_to(path).as_posix().encode("utf-8")
        file_digest = sha256_file(candidate).encode("ascii")
        file_size = candidate.stat().st_size
        digest.update(len(relative).to_bytes(8, "big"))
        digest.update(relative)
        digest.update(file_size.to_bytes(8, "big"))
        digest.update(file_digest)
        size += file_size
    return digest.hexdigest(), size


def _parse_time(value: Any, field: str) -> dt.datetime:
    if not isinstance(value, str) or not value:
        raise GateError(f"{field} must be a non-empty RFC3339 timestamp")
    try:
        parsed = dt.datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise GateError(f"{field} is not a valid RFC3339 timestamp") from exc
    if parsed.tzinfo is None:
        raise GateError(f"{field} must include a timezone")
    return parsed.astimezone(dt.timezone.utc)


def _now_utc() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


def _relative(root: Path, path: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError as exc:
        raise GateError(f"artifact is outside repository root: {path}") from exc


def _require_schema(document: dict[str, Any], label: str) -> None:
    if document.get("schema_version") != SCHEMA_VERSION:
        raise GateError(
            f"{label} schema_version must be {SCHEMA_VERSION}; "
            f"got {document.get('schema_version')!r}"
        )


def parse_requirement_manifest(path: Path) -> list[dict[str, str]]:
    """Return exact top-level pins and reject ambiguous install directives."""

    packages: list[dict[str, str]] = []
    seen: set[str] = set()
    for line_number, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("--extra-index-url "):
            url = line.split(None, 1)[1]
            if not url.startswith("https://"):
                raise GateError(f"{path}:{line_number}: package index must use HTTPS")
            continue
        if line.startswith(("-r", "--requirement", "-c", "--constraint")):
            raise GateError(
                f"{path}:{line_number}: nested requirement files are not permitted"
            )
        if line.startswith(("-e", "--editable", "git+", "http://", "https://")):
            raise GateError(
                f"{path}:{line_number}: editable, VCS, and direct URL dependencies are prohibited"
            )
        requirement, _, hash_suffix = line.partition(" --hash=")
        match = REQ_PIN_RE.fullmatch(requirement.strip())
        if not match:
            raise GateError(
                f"{path}:{line_number}: dependency must use one exact == pin: {line!r}"
            )
        name = re.sub(r"[-_.]+", "-", match.group("name")).lower()
        if name in seen:
            raise GateError(f"{path}:{line_number}: duplicate dependency {name!r}")
        seen.add(name)
        item = {"name": name, "version": match.group("version")}
        if hash_suffix:
            hashes = [part.strip() for part in hash_suffix.split(" --hash=")]
            if not all(re.fullmatch(r"sha256:[0-9a-f]{64}", value) for value in hashes):
                raise GateError(f"{path}:{line_number}: dependency hash must be sha256")
            item["hashes"] = ",".join(sorted(hashes))
        packages.append(item)
    if not packages:
        raise GateError(f"dependency manifest is empty: {path}")
    return packages


def validate_images_lock(
    images_lock: dict[str, Any], required_images: Iterable[str], required_build_args: Iterable[str]
) -> dict[str, str]:
    _require_schema(images_lock, "images lock")
    combined: dict[str, Any] = {}
    for section in ("images", "build_args"):
        values = images_lock.get(section)
        if not isinstance(values, dict):
            raise GateError(f"images lock {section} must be an object")
        combined.update(values)
    required = list(required_images) + list(required_build_args)
    missing = sorted(set(required) - set(combined))
    extra = sorted(set(combined) - set(required))
    if missing:
        raise GateError(f"images lock is missing required entries: {', '.join(missing)}")
    if extra:
        raise GateError(f"images lock has unapproved entries: {', '.join(extra)}")
    result: dict[str, str] = {}
    for name in required:
        reference = combined[name]
        if not isinstance(reference, str) or not IMAGE_DIGEST_RE.fullmatch(reference):
            raise GateError(f"{name} must be an immutable name@sha256:<64 hex> reference")
        result[name] = reference
    return result


def validate_sbom(
    sbom: dict[str, Any], declared: list[dict[str, str]], policy: dict[str, Any]
) -> dict[str, dict[str, Any]]:
    if sbom.get("bomFormat") != "CycloneDX":
        raise GateError("SBOM must be CycloneDX JSON")
    if not str(sbom.get("specVersion", "")).startswith("1."):
        raise GateError("SBOM must declare a supported CycloneDX 1.x specVersion")
    metadata = sbom.get("metadata")
    if not isinstance(metadata, dict):
        raise GateError("SBOM metadata is required")
    properties = metadata.get("properties", [])
    property_map = {
        item.get("name"): item.get("value")
        for item in properties
        if isinstance(item, dict)
    }
    required_marker = policy["sbom"]["completeness_property"]
    if property_map.get(required_marker) != "true":
        raise GateError(
            f"SBOM must attest {required_marker}=true after scanning the final image"
        )
    components = sbom.get("components")
    if not isinstance(components, list) or not components:
        raise GateError("SBOM must contain components")
    inventory: dict[str, dict[str, Any]] = {}
    for component in components:
        if not isinstance(component, dict):
            raise GateError("SBOM component must be an object")
        name = component.get("name")
        version = component.get("version")
        purl = component.get("purl")
        if not isinstance(name, str) or not name or not isinstance(version, str) or not version:
            raise GateError("each SBOM component requires name and version")
        if not isinstance(purl, str) or not purl.startswith("pkg:"):
            raise GateError(f"SBOM component {name!r} requires a package URL")
        normalized = re.sub(r"[-_.]+", "-", name).lower()
        key = f"{normalized}=={version}"
        if key in inventory:
            raise GateError(f"duplicate SBOM component {key}")
        inventory[key] = component
    missing = [
        f"{item['name']}=={item['version']}"
        for item in declared
        if f"{item['name']}=={item['version']}" not in inventory
    ]
    if missing:
        raise GateError(f"SBOM is missing declared dependencies: {', '.join(missing)}")
    return inventory


def validate_scan_report(
    report: dict[str, Any],
    sbom_sha256: str,
    sbom_inventory: dict[str, dict[str, Any]],
    policy: dict[str, Any],
    now: dt.datetime,
) -> None:
    _require_schema(report, "scan report")
    if report.get("complete") is not True:
        raise GateError("scan report must attest complete=true")
    if report.get("sbom_sha256") != sbom_sha256:
        raise GateError("scan report is not bound to the supplied SBOM SHA-256")
    scanner = report.get("scanner")
    if not isinstance(scanner, dict) or not scanner.get("name") or not scanner.get("version"):
        raise GateError("scan report requires scanner name and version")
    generated_at = _parse_time(report.get("generated_at"), "scan report generated_at")
    db_updated_at = _parse_time(scanner.get("database_updated_at"), "scanner database_updated_at")
    max_age = dt.timedelta(hours=int(policy["scan"]["max_report_age_hours"]))
    max_db_age = dt.timedelta(hours=int(policy["scan"]["max_database_age_hours"]))
    if generated_at > now + dt.timedelta(minutes=5):
        raise GateError("scan report timestamp is in the future")
    if db_updated_at > now + dt.timedelta(minutes=5):
        raise GateError("vulnerability database timestamp is in the future")
    if now - generated_at > max_age:
        raise GateError("scan report is stale")
    if now - db_updated_at > max_db_age:
        raise GateError("vulnerability database is stale")

    vulnerabilities = report.get("vulnerabilities")
    if not isinstance(vulnerabilities, list):
        raise GateError("scan report vulnerabilities must be a list")
    denied_severities = {str(value).upper() for value in policy["scan"]["deny_severities"]}
    for finding in vulnerabilities:
        if not isinstance(finding, dict):
            raise GateError("vulnerability finding must be an object")
        identifier = finding.get("id")
        package = finding.get("package")
        severity = str(finding.get("severity", "UNKNOWN")).upper()
        status = finding.get("status", "affected")
        if not identifier or not package:
            raise GateError("vulnerability finding requires id and package")
        if package not in sbom_inventory:
            raise GateError(
                f"vulnerability finding package is absent from the bound SBOM: {package}"
            )
        if severity in denied_severities and status not in {"fixed", "not_affected"}:
            raise GateError(
                f"release-blocking vulnerability: {identifier} severity={severity} status={status}"
            )

    licenses = report.get("licenses")
    if not isinstance(licenses, list) or not licenses:
        raise GateError("scan report requires non-empty license results")
    denied_licenses = {str(value).upper() for value in policy["licenses"]["deny"]}
    allow_unknown = bool(policy["licenses"].get("allow_unknown", False))
    licensed_packages: set[str] = set()
    for finding in licenses:
        if not isinstance(finding, dict) or not finding.get("package"):
            raise GateError("license result requires package")
        package = str(finding["package"])
        if package in licensed_packages:
            raise GateError(f"duplicate license result for package {package}")
        licensed_packages.add(package)
        license_id = str(finding.get("license_id", "UNKNOWN")).upper()
        license_status = finding.get("status")
        if license_status != "allowed":
            raise GateError(
                f"license is not explicitly allowed for package {finding['package']}"
            )
        if license_id in {"", "UNKNOWN", "NOASSERTION"} and not allow_unknown:
            raise GateError(f"unknown license for package {finding['package']}")
        license_tokens = set(re.findall(r"[A-Z0-9][A-Z0-9.+-]*", license_id))
        denied_matches = sorted(license_tokens & denied_licenses)
        if denied_matches:
            raise GateError(
                f"denied license {denied_matches[0]} for package {finding['package']}"
            )
        if not allow_unknown and any(token.startswith("LICENSEREF-") for token in license_tokens):
            raise GateError(f"unknown license for package {finding['package']}")
    missing_licenses = sorted(set(sbom_inventory) - licensed_packages)
    if missing_licenses:
        raise GateError(
            "license scan is incomplete; missing packages: " + ", ".join(missing_licenses)
        )
    extra_licenses = sorted(licensed_packages - set(sbom_inventory))
    if extra_licenses:
        raise GateError(
            "license scan contains packages absent from the bound SBOM: "
            + ", ".join(extra_licenses)
        )


def validate_static_policy(root: Path, policy: dict[str, Any]) -> list[dict[str, str]]:
    _require_schema(policy, "policy")
    dependency_path = root / policy["dependencies"]["manifest"]
    dependencies = parse_requirement_manifest(dependency_path)

    compose_path = root / policy["production_compose"]
    compose = compose_path.read_text(encoding="utf-8")
    for variable in policy["required_images"]:
        marker = "${" + variable + ":?"
        if marker not in compose:
            raise GateError(
                f"production Compose must require {variable} with an error substitution"
            )

    dockerfile_path = root / policy["production_dockerfile"]
    dockerfile = dockerfile_path.read_text(encoding="utf-8")
    for build_arg in policy["required_build_args"]:
        if f"ARG {build_arg}" not in dockerfile:
            raise GateError(f"production Dockerfile must declare ARG {build_arg}")
        if f"FROM ${{{build_arg}}}" not in dockerfile:
            raise GateError(f"production Dockerfile FROM must use ${{{build_arg}}}")
    if "pip install --upgrade pip" in dockerfile:
        raise GateError("production Dockerfile must not upgrade pip from the network")
    if "requirements.txt" not in dockerfile:
        raise GateError("production Dockerfile must install the audited dependency manifest")
    return dependencies


def _git_output(root: Path, *args: str) -> str:
    completed = subprocess.run(
        ["git", *args], cwd=root, check=False, capture_output=True, text=True
    )
    if completed.returncode != 0:
        raise GateError(f"git {' '.join(args)} failed: {completed.stderr.strip()}")
    return completed.stdout.strip()


def _artifact_record(root: Path, path: Path, role: str) -> dict[str, Any]:
    if not path.exists():
        raise GateError(f"required {role} artifact is missing: {path}")
    if path.is_dir():
        digest, size = sha256_directory(path)
        kind = "directory"
    elif path.is_file():
        digest, size = sha256_file(path), path.stat().st_size
        kind = "file"
    else:
        raise GateError(f"required {role} artifact is not a regular path: {path}")
    return {
        "kind": kind,
        "path": _relative(root, path),
        "role": role,
        "sha256": digest,
        "size_bytes": size,
    }


def create_bundle(args: argparse.Namespace) -> dict[str, Any]:
    root = args.root.resolve()
    policy_path = args.policy.resolve()
    policy = _load_json(policy_path)
    dependencies = validate_static_policy(root, policy)

    images_path = args.images_lock.resolve()
    sbom_path = args.sbom.resolve()
    scan_path = args.scan_report.resolve()
    images = validate_images_lock(
        _load_json(images_path), policy["required_images"], policy["required_build_args"]
    )
    sbom = _load_json(sbom_path)
    sbom_sha256 = sha256_file(sbom_path)
    sbom_inventory = validate_sbom(sbom, dependencies, policy)
    validate_scan_report(
        _load_json(scan_path),
        sbom_sha256,
        sbom_inventory,
        policy,
        args.now or _now_utc(),
    )

    dirty = bool(_git_output(root, "status", "--porcelain"))
    if dirty and not args.allow_dirty:
        raise GateError("source tree is dirty; release provenance must describe committed bytes")
    revision = _git_output(root, "rev-parse", "HEAD")
    if not re.fullmatch(r"[0-9a-f]{40,64}", revision):
        raise GateError("git revision is not a full hexadecimal object ID")

    inputs = []
    configured_paths = list(policy["build_inputs"])
    configured_paths.append(policy["dependencies"]["manifest"])
    configured_paths.extend(
        [policy["production_compose"], policy["production_dockerfile"]]
    )
    for relative in sorted(set(configured_paths)):
        inputs.append(_artifact_record(root, root / relative, "build_input"))
    inputs.extend(
        [
            _artifact_record(root, policy_path, "policy"),
            _artifact_record(root, images_path, "images_lock"),
            _artifact_record(root, sbom_path, "sbom"),
            _artifact_record(root, scan_path, "scan_report"),
        ]
    )
    inputs.sort(key=lambda item: (item["path"], item["role"]))
    materials = [
        {"uri": item["path"], "digest": {"sha256": item["sha256"]}}
        for item in inputs
    ]
    generated_at = (args.now or _now_utc()).isoformat().replace("+00:00", "Z")
    provenance = {
        "_type": "https://in-toto.io/Statement/v1",
        "subject": [
            {"name": name, "digest": {"sha256": reference.rsplit(":", 1)[1]}}
            for name, reference in sorted(images.items())
        ],
        "predicateType": "https://slsa.dev/provenance/v1",
        "predicate": {
            "buildDefinition": {
                "buildType": "https://manuals-rag.local/build/container-release/v1",
                "externalParameters": {"revision": revision},
                "resolvedDependencies": materials,
            },
            "runDetails": {
                "builder": {"id": args.builder_id},
                "metadata": {"invocationId": args.invocation_id},
            },
        },
    }
    bundle = {
        "schema_version": SCHEMA_VERSION,
        "generated_at": generated_at,
        "source": {"revision": revision, "dirty": dirty},
        "artifacts": inputs,
        "images": images,
        "provenance": provenance,
    }
    _write_json(args.output.resolve(), bundle)
    return bundle


def verify_bundle(
    root: Path, bundle: dict[str, Any], *, now: dt.datetime | None = None
) -> None:
    _require_schema(bundle, "release bundle")
    generated_at = _parse_time(bundle.get("generated_at"), "release bundle generated_at")
    verification_time = now or _now_utc()
    if generated_at > verification_time + dt.timedelta(minutes=5):
        raise GateError("release bundle timestamp is in the future")
    source = bundle.get("source")
    if not isinstance(source, dict) or source.get("dirty") is not False:
        raise GateError("release bundle source must be clean")
    revision = _git_output(root, "rev-parse", "HEAD")
    if source.get("revision") != revision:
        raise GateError("release bundle revision does not match the checked-out revision")
    artifacts = bundle.get("artifacts")
    if not isinstance(artifacts, list) or not artifacts:
        raise GateError("release bundle artifacts are required")
    seen: set[str] = set()
    artifacts_by_role: dict[str, list[Path]] = {}
    for item in artifacts:
        if not isinstance(item, dict):
            raise GateError("release bundle artifact must be an object")
        path_value = item.get("path")
        expected = item.get("sha256")
        if not isinstance(path_value, str) or path_value.startswith(("/", "../")):
            raise GateError("release artifact path must be repository-relative")
        if path_value in seen:
            raise GateError(f"duplicate release artifact: {path_value}")
        seen.add(path_value)
        role = item.get("role")
        if not isinstance(role, str) or not role:
            raise GateError(f"release artifact role is missing: {path_value}")
        artifacts_by_role.setdefault(role, []).append(root / path_value)
        if not isinstance(expected, str) or not SHA256_RE.fullmatch(expected):
            raise GateError(f"invalid checksum for release artifact {path_value}")
        path = root / path_value
        kind = item.get("kind")
        if kind == "file" and path.is_file():
            actual = sha256_file(path)
        elif kind == "directory" and path.is_dir():
            actual, _ = sha256_directory(path)
        else:
            actual = None
        if actual != expected:
            raise GateError(f"release artifact checksum mismatch: {path_value}")
        if item.get("size_bytes") != (
            path.stat().st_size if kind == "file" else sha256_directory(path)[1]
        ):
            raise GateError(f"release artifact size mismatch: {path_value}")

    evidence_paths: dict[str, Path] = {}
    for role in ("policy", "images_lock", "sbom", "scan_report"):
        paths = artifacts_by_role.get(role, [])
        if len(paths) != 1:
            raise GateError(f"release bundle requires exactly one {role} artifact")
        evidence_paths[role] = paths[0]

    policy = _load_json(evidence_paths["policy"])
    dependencies = validate_static_policy(root, policy)
    resolved_images = validate_images_lock(
        _load_json(evidence_paths["images_lock"]),
        policy["required_images"],
        policy["required_build_args"],
    )
    sbom_document = _load_json(evidence_paths["sbom"])
    sbom_inventory = validate_sbom(sbom_document, dependencies, policy)
    validate_scan_report(
        _load_json(evidence_paths["scan_report"]),
        sha256_file(evidence_paths["sbom"]),
        sbom_inventory,
        policy,
        verification_time,
    )

    provenance = bundle.get("provenance")
    if not isinstance(provenance, dict) or provenance.get("_type") != "https://in-toto.io/Statement/v1":
        raise GateError("release bundle requires in-toto v1 provenance")
    subjects = provenance.get("subject")
    if not isinstance(subjects, list) or not subjects:
        raise GateError("provenance subjects are required")
    image_map = bundle.get("images")
    if not isinstance(image_map, dict):
        raise GateError("release bundle images are required")
    if image_map != resolved_images:
        raise GateError("release bundle images do not match the bound images lock")
    expected_subjects = {
        (name, reference.rsplit(":", 1)[1]) for name, reference in image_map.items()
    }
    actual_subjects = {
        (item.get("name"), (item.get("digest") or {}).get("sha256"))
        for item in subjects
        if isinstance(item, dict)
    }
    if actual_subjects != expected_subjects:
        raise GateError("provenance subjects do not match release images")
    predicate = provenance.get("predicate")
    build_definition = predicate.get("buildDefinition") if isinstance(predicate, dict) else None
    materials = (
        build_definition.get("resolvedDependencies")
        if isinstance(build_definition, dict)
        else None
    )
    if not isinstance(materials, list):
        raise GateError("provenance resolvedDependencies are required")
    expected_materials = {
        (item["path"], item["sha256"])
        for item in artifacts
        if isinstance(item, dict)
    }
    actual_materials = {
        (item.get("uri"), (item.get("digest") or {}).get("sha256"))
        for item in materials
        if isinstance(item, dict)
    }
    if actual_materials != expected_materials:
        raise GateError("provenance materials do not match release artifacts")


def generate_environment_sbom(output: Path, complete: bool) -> None:
    """Capture an offline Python environment inventory as CycloneDX JSON.

    ``--complete`` is an explicit operator attestation that this command ran in
    the final production image, rather than an assertion inferred by the tool.
    """

    components = []
    for distribution in importlib.metadata.distributions():
        name = distribution.metadata.get("Name")
        version = distribution.version
        if not name or not version:
            continue
        normalized = re.sub(r"[-_.]+", "-", name).lower()
        components.append(
            {
                "type": "library",
                "name": normalized,
                "version": version,
                "purl": f"pkg:pypi/{normalized}@{version}",
            }
        )
    components.sort(key=lambda item: (item["name"], item["version"]))
    sbom = {
        "bomFormat": "CycloneDX",
        "specVersion": "1.5",
        "version": 1,
        "metadata": {
            "timestamp": _now_utc().isoformat().replace("+00:00", "Z"),
            "tools": {"components": [{"name": "manuals-rag-supply-chain-gate"}]},
            "properties": [
                {
                    "name": "manuals-rag:final-image-complete",
                    "value": "true" if complete else "false",
                }
            ],
        },
        "components": components,
    }
    _write_json(output, sbom)


def build_parser() -> argparse.ArgumentParser:
    default_root = Path(__file__).resolve().parents[2]
    default_policy = default_root / "infra/release/supply-chain-policy.json"
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    check = subparsers.add_parser("policy-check", help="audit static build inputs")
    check.add_argument("--root", type=Path, default=default_root)
    check.add_argument("--policy", type=Path, default=default_policy)
    check.add_argument("--images-lock", type=Path)

    sbom = subparsers.add_parser("generate-sbom", help="inventory an offline Python environment")
    sbom.add_argument("--output", required=True, type=Path)
    sbom.add_argument(
        "--complete",
        action="store_true",
        help="attest that the inventory is running in the final production image",
    )

    create = subparsers.add_parser("create-bundle", help="gate and bind release evidence")
    create.add_argument("--root", type=Path, default=default_root)
    create.add_argument("--policy", type=Path, default=default_policy)
    create.add_argument("--images-lock", required=True, type=Path)
    create.add_argument("--sbom", required=True, type=Path)
    create.add_argument("--scan-report", required=True, type=Path)
    create.add_argument("--output", required=True, type=Path)
    create.add_argument("--builder-id", required=True)
    create.add_argument("--invocation-id", required=True)
    create.add_argument("--allow-dirty", action="store_true", help=argparse.SUPPRESS)
    create.set_defaults(now=None)

    verify = subparsers.add_parser("verify-bundle", help="verify checksums and provenance")
    verify.add_argument("--root", type=Path, default=default_root)
    verify.add_argument("--bundle", required=True, type=Path)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "policy-check":
            policy = _load_json(args.policy.resolve())
            dependencies = validate_static_policy(args.root.resolve(), policy)
            if args.images_lock:
                validate_images_lock(
                    _load_json(args.images_lock.resolve()),
                    policy["required_images"],
                    policy["required_build_args"],
                )
            print(json.dumps({"ok": True, "dependencies": len(dependencies)}, sort_keys=True))
        elif args.command == "generate-sbom":
            generate_environment_sbom(args.output.resolve(), args.complete)
            print(json.dumps({"ok": True, "output": str(args.output.resolve())}, sort_keys=True))
        elif args.command == "create-bundle":
            bundle = create_bundle(args)
            print(
                json.dumps(
                    {"ok": True, "output": str(args.output.resolve()), "images": len(bundle["images"])},
                    sort_keys=True,
                )
            )
        elif args.command == "verify-bundle":
            verify_bundle(args.root.resolve(), _load_json(args.bundle.resolve()))
            print(json.dumps({"ok": True}, sort_keys=True))
        else:  # pragma: no cover - argparse prevents this
            raise GateError(f"unsupported command: {args.command}")
    except (GateError, OSError, KeyError, TypeError) as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, sort_keys=True), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
