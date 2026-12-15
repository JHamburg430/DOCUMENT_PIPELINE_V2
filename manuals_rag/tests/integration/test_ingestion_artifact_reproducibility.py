"""Reproducibility and rollback checks for ingestion artifacts.

The parser checks use real PDF bytes and the provisioning checks use an
in-memory tar artifact.  No database, object store, Qdrant, or service is
contacted.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import tarfile
from types import SimpleNamespace

import pytest

from apps.worker_ingest.main import _artifact_object_name, _build_procedure_evidence_graph
from manuals_rag_parsers.docling_parser import parse_document


FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "CA-EN100U_Datasheet.pdf"


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _canonical(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str).encode()


def test_real_source_and_parser_artifact_hashes_are_stable():
    source = FIXTURE.read_bytes()
    first = parse_document("reproducible-version", FIXTURE.name, source)
    second = parse_document("reproducible-version", FIXTURE.name, source)

    assert _sha(source) == _sha(FIXTURE.read_bytes())
    assert _sha(_canonical(first.docling_artifact)) == _sha(_canonical(second.docling_artifact))
    first_nodes = [node.model_dump(mode="json") for node in first.logical_nodes]
    second_nodes = [node.model_dump(mode="json") for node in second.logical_nodes]
    assert _sha(_canonical(first_nodes)) == _sha(_canonical(second_nodes))
    assert first.page_count == second.page_count


def test_content_addressed_artifact_name_changes_when_artifact_changes():
    first = b'{"parser":"pymupdf_fallback","pages":1}'
    second = b'{"parser":"pymupdf_fallback","pages":2}'
    one = _artifact_object_name("tenant", first)
    two = _artifact_object_name("tenant", second)
    assert one.endswith(f"{_sha(first)}.json")
    assert two.endswith(f"{_sha(second)}.json")
    assert one != two


def test_graph_hash_is_reproducible_and_edges_remain_closed():
    chunks = [SimpleNamespace(id="c1", content="Press setup before starting.", content_for_rerank="", chunk_type=SimpleNamespace(value="procedure_record"), page_from=2, page_to=2, section_path_text="Setup")]
    metadata = {"title": "CA-EN100U", "source_filename": FIXTURE.name, "product_model": "CA-EN100U", "product_models": ["CA-EN100U"], "product_families": [], "part_numbers": [], "protocol_terms": [], "settings": []}
    first = _build_procedure_evidence_graph(chunks=chunks, metadata=metadata)
    second = _build_procedure_evidence_graph(chunks=chunks, metadata=metadata)
    assert _sha(_canonical(first)) == _sha(_canonical(second))
    ids = {node["id"] for node in first["nodes"]}
    assert all(edge["from"] in ids and edge["to"] in ids for edge in first["edges"])
    assert first["source_grounded"] is True


def _tar_bytes(binary: bytes) -> bytes:
    stream = __import__("io").BytesIO()
    with tarfile.open(fileobj=stream, mode="w:gz") as archive:
        info = tarfile.TarInfo("bin/ollama")
        info.size = len(binary)
        info.mode = 0o755
        archive.addfile(info, __import__("io").BytesIO(binary))
    return stream.getvalue()


def test_staged_artifact_manifest_and_binary_are_reproducible(tmp_path):
    provisioning = pytest.importorskip("manuals_rag_inference.provisioning")
    ProvisioningManifest, stage_artifact = provisioning.ProvisioningManifest, provisioning.stage_artifact
    binary = b"ollama-test-binary-v1"
    archive = _tar_bytes(binary)
    manifest = ProvisioningManifest(version="2.0.0", platform="linux-x86_64", artifact_url="https://ollama.com/ollama.tar.gz", sha256=_sha(archive))

    def downloader(_url, destination, **_kwargs):
        Path(destination).write_bytes(archive)
        return len(archive)

    result = stage_artifact(manifest, install_root=tmp_path / "ollama", downloader=downloader)
    version_dir = Path(result["path"])
    assert Path(result["binary"]).read_bytes() == binary
    saved = json.loads((version_dir / "MANIFEST.json").read_text())
    assert saved == {"platform": "linux-x86_64", "sha256": _sha(archive), "version": "2.0.0"}


def test_activation_health_failure_restores_previous_active_version(tmp_path):
    provisioning = pytest.importorskip("manuals_rag_inference.provisioning")
    ProvisioningManifest, activate_staged = provisioning.ProvisioningManifest, provisioning.activate_staged
    root = tmp_path / "ollama"
    old = root / "versions" / "1.0.0" / "bin"
    new = root / "versions" / "2.0.0" / "bin"
    old.mkdir(parents=True)
    new.mkdir(parents=True)
    (old / "ollama").write_bytes(b"old")
    (new / "ollama").write_bytes(b"new")
    (old / "ollama").chmod(0o755)
    (new / "ollama").chmod(0o755)
    (root / "current").symlink_to(Path("versions") / "1.0.0")
    manifest = ProvisioningManifest(version="2.0.0", platform="linux-x86_64", artifact_url="https://ollama.com/ollama.tar.gz", sha256="b" * 64)

    class Controller:
        def __init__(self):
            self.restarts = 0

        def restart(self):
            self.restarts += 1

        def healthcheck(self):
            return False

    controller = Controller()
    with pytest.raises(RuntimeError, match="health check"):
        activate_staged(manifest, install_root=root, controller=controller, maintenance_approved=True)
    assert (root / "current").resolve() == old.parent.resolve()
    assert controller.restarts == 2
