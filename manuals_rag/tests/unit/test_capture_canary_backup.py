from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import pytest

from scripts.maintenance import canary_backup_manifest as manifest_contract
from scripts.maintenance import capture_canary_backup as capture


SCOPE = {
    "run_id": "229a9a0f-6082-4d84-b0b1-853bcbe401ec",
    "document_id": "f4abba24-7eb8-47de-b75b-e413b71eb019",
    "version_id": "b77adecc-4bdb-410c-9400-cbed206dabe5",
    "corpus_id": "manuals_prod_smoke",
}


def _inventory() -> dict[str, object]:
    source_bytes = b"pdf bytes"
    identity = {
        **SCOPE,
        "run_status": "completed",
        "current_version_id": SCOPE["version_id"],
        "storage_uri": "s3://manuals-originals/tenant/source.pdf",
        "source_sha256": hashlib.sha256(source_bytes).hexdigest(),
        "source_size_bytes": len(source_bytes),
        "docling_artifact_uri": "s3://manuals-artifacts/tenant/artifact.json",
    }
    return {
        "database": "manuals_rag",
        "identity": identity,
        "tables": {
            table: [{"row_identity": f"{table}-1", "row_sha256": hashlib.sha256(table.encode()).hexdigest()}]
            for table in manifest_contract.REQUIRED_POSTGRES_TABLES
        },
    }


class FakeDatabase:
    def __init__(self, inventories: list[dict[str, object]] | None = None) -> None:
        self.inventories = inventories or [_inventory()]
        self.begun = 0
        self.finished: list[bool] = []
        self.inventory_calls = 0

    def begin(self) -> str:
        self.begun += 1
        return "00000003-0000001B-1"

    def scope_inventory(self, scope: dict[str, str]) -> dict[str, object]:
        value = self.inventories[min(self.inventory_calls, len(self.inventories) - 1)]
        self.inventory_calls += 1
        return copy.deepcopy(value)

    def active_counts(self) -> dict[str, int]:
        return {"active_ingest_jobs": 0, "active_embed_jobs": 0, "active_reindex_jobs": 0}

    def finish(self, *, success: bool) -> None:
        self.finished.append(success)


class FakeQueues:
    def __init__(self, depths: dict[str, int] | None = None) -> None:
        self.depths = depths or {name: 0 for name in capture.QUEUE_NAMES}

    def depth(self, queue_name: str) -> int:
        return self.depths[queue_name]


class FakeWorkers:
    def __init__(self, running: list[str] | None = None) -> None:
        self.running = running or []

    def running_workers(self) -> list[str]:
        return list(self.running)


class FakeQdrant:
    def __init__(self) -> None:
        self.names: list[str] = []

    def capture_collection(
        self, *, name: str, scope: dict[str, str], snapshot_path: Path
    ) -> dict[str, object]:
        self.names.append(name)
        snapshot_path.parent.mkdir(parents=True, exist_ok=True)
        snapshot_path.write_bytes(f"snapshot:{name}".encode())
        return {
            "name": name,
            "point_count": 7,
            "collection_config_sha256": "a" * 64,
            "vector_configuration": {
                "dense": [] if name.endswith("_bm25") else ["dense"],
                "sparse": ["bm25"] if name.endswith("_bm25") else ["sparse"],
            },
            "scoped_points": [
                {
                    "id": f"point:{scope['document_id']}",
                    "payload_sha256": "b" * 64,
                    "vector_names": ["bm25"] if name.endswith("_bm25") else ["dense", "sparse"],
                    "vector_sha256": "c" * 64,
                }
            ],
            "snapshot_name": f"{name}.snapshot",
        }


class FakeObjects:
    def __init__(self) -> None:
        self.values = {
            ("manuals-originals", "tenant/source.pdf"): b"pdf bytes",
            (
                "manuals-artifacts",
                "tenant/artifact.json",
            ): json.dumps(
                {"image_assets": ["s3://manuals-artifacts/tenant/page-1.png"]}, sort_keys=True
            ).encode(),
            ("manuals-artifacts", "tenant/page-1.png"): b"png bytes",
        }

    def download(self, bucket: str, key: str, destination: Path) -> dict[str, object]:
        content = self.values[(bucket, key)]
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(content)
        return {"size_bytes": len(content), "sha256": hashlib.sha256(content).hexdigest()}


class FakeRuntime:
    def capture(self, *, destination: Path, source_root: Path) -> dict[str, object]:
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text("services: {}\n", encoding="utf-8")
        return {
            "source_revision": "a03c001b3a0abcf184cb6a7ccc67b57ece4cd075",
            "source_tree_sha256": capture.deterministic_source_tree_sha256(source_root),
            "source_environment": {
                "compose_project": "compose",
                "endpoints": {
                    "postgres": "postgresql://postgres:5432/manuals_rag",
                    "qdrant": "http://qdrant:6333",
                    "minio": "http://minio:9000",
                },
                "volumes": ["compose_pg", "compose_qdrant", "compose_minio"],
            },
            "images": [
                {"service": "postgres", "reference": "postgres:16", "digest": f"sha256:{'c' * 64}"},
                {"service": "qdrant", "reference": "qdrant/qdrant", "digest": f"sha256:{'d' * 64}"},
                {"service": "minio", "reference": "minio/minio", "digest": f"sha256:{'e' * 64}"},
            ],
            "models": [{"name": "embedding", "digest": "model-sha256:fixture"}],
        }


class DumpRunner:
    def __init__(self, *, returncode: int = 0) -> None:
        self.returncode = returncode
        self.calls: list[list[str]] = []
        self.environments: list[dict[str, str] | None] = []

    def __call__(self, argv: list[str], *, env=None) -> capture.CommandResult:
        self.calls.append(argv)
        self.environments.append(env)
        if self.returncode == 0 and argv[0] == "pg_dump":
            path = Path(argv[argv.index("--file") + 1])
            path.write_bytes(b"PGDMP fixture")
        return capture.CommandResult(self.returncode, stderr="injected dump failure" if self.returncode else "")


def _adapters(
    *,
    database: FakeDatabase | None = None,
    queues: FakeQueues | None = None,
    workers: FakeWorkers | None = None,
    dump: DumpRunner | None = None,
) -> capture.CaptureAdapters:
    return capture.CaptureAdapters(
        database=database or FakeDatabase(),
        queues=queues or FakeQueues(),
        workers=workers or FakeWorkers(),
        qdrant=FakeQdrant(),
        objects=FakeObjects(),
        runtime=FakeRuntime(),
        dump_runner=dump or DumpRunner(),
    )


def _run(tmp_path: Path, adapters: capture.CaptureAdapters) -> tuple[dict[str, object], Path]:
    source = tmp_path / "source"
    source.mkdir()
    (source / "app.py").write_text("print('fixture')\n", encoding="utf-8")
    root = tmp_path / "backup"
    manifest = capture.capture_backup(
        scope=SCOPE,
        backup_root=root,
        source_root=source,
        postgres_dsn="postgresql://fixture",
        adapters=adapters,
        bm25_enabled=True,
        now=lambda: "2026-10-22T01:02:03Z",
    )
    return manifest, root


def test_capture_builds_valid_complete_manifest_and_nested_object_inventory(tmp_path: Path) -> None:
    database = FakeDatabase()
    dump = DumpRunner()
    manifest, root = _run(tmp_path, _adapters(database=database, dump=dump))

    assert manifest_contract.validate_backup_manifest(manifest) == manifest
    assert (root / "capture-complete.json").is_file()
    assert not (root / "capture-failure.json").exists()
    assert database.finished == [True]
    assert dump.calls[0][0] == "pg_dump"
    assert "--snapshot" in dump.calls[0]
    objects = {
        item["key"]
        for bucket in manifest["stores"]["minio"]["buckets"]
        for item in bucket["objects"]
    }
    assert objects == {"tenant/source.pdf", "tenant/artifact.json", "tenant/page-1.png"}
    assert manifest["stores"]["redis"] == {
        "included": False,
        "restore": False,
        "initial_state": "empty",
        "reason": "queues are transient and stale jobs must never be replayed",
    }


@pytest.mark.parametrize(
    ("queues", "workers", "match"),
    [
        (FakeQueues({"ingest_jobs": 0, "embed_jobs": 1, "reindex_jobs": 0}), FakeWorkers(), "embed_jobs"),
        (FakeQueues(), FakeWorkers(["worker-ingest"]), "workers are not quiesced"),
    ],
)
def test_quiescence_failure_records_incomplete_without_manifest(
    tmp_path: Path, queues: FakeQueues, workers: FakeWorkers, match: str
) -> None:
    source = tmp_path / "source"
    source.mkdir()
    root = tmp_path / "backup"
    with pytest.raises(capture.CaptureError, match=match):
        capture.capture_backup(
            scope=SCOPE,
            backup_root=root,
            source_root=source,
            postgres_dsn="postgresql://fixture",
            adapters=_adapters(queues=queues, workers=workers),
            bm25_enabled=False,
        )

    failure = json.loads((root / "capture-failure.json").read_text())
    assert failure["status"] == "incomplete"
    assert failure["manifest_written"] is False
    assert not (root / "backup-manifest.json").exists()


def test_dump_failure_rolls_back_snapshot_and_cannot_claim_completion(tmp_path: Path) -> None:
    database = FakeDatabase()
    source = tmp_path / "source"
    source.mkdir()
    root = tmp_path / "backup"
    with pytest.raises(capture.CaptureError, match="pg_dump failed"):
        capture.capture_backup(
            scope=SCOPE,
            backup_root=root,
            source_root=source,
            postgres_dsn="postgresql://fixture",
            adapters=_adapters(database=database, dump=DumpRunner(returncode=7)),
            bm25_enabled=False,
        )

    assert database.finished == [False]
    assert (root / "capture-failure.json").is_file()
    assert not (root / "capture-complete.json").exists()
    assert not (root / "backup-manifest.json").exists()


def test_changed_canary_inventory_after_capture_fails_closed(tmp_path: Path) -> None:
    changed = _inventory()
    changed["tables"]["retrieval_chunks"].append(
        {"row_identity": "late-row", "row_sha256": "f" * 64}
    )
    database = FakeDatabase([_inventory(), changed])
    source = tmp_path / "source"
    source.mkdir()
    root = tmp_path / "backup"
    with pytest.raises(capture.CaptureError, match="changed during"):
        capture.capture_backup(
            scope=SCOPE,
            backup_root=root,
            source_root=source,
            postgres_dsn="postgresql://fixture",
            adapters=_adapters(database=database),
            bm25_enabled=False,
        )

    assert (root / "capture-failure.json").is_file()
    assert not (root / "backup-manifest.json").exists()


def test_capture_refuses_reuse_before_any_adapter_call(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.mkdir()
    root = tmp_path / "backup"
    root.mkdir()
    database = FakeDatabase()
    with pytest.raises(FileExistsError):
        capture.capture_backup(
            scope=SCOPE,
            backup_root=root,
            source_root=source,
            postgres_dsn="postgresql://fixture",
            adapters=_adapters(database=database),
            bm25_enabled=False,
        )
    assert database.begun == 0


def test_subprocess_runner_never_uses_a_shell(monkeypatch) -> None:
    captured: dict[str, object] = {}

    class Result:
        returncode = 0
        stdout = "ok"
        stderr = ""

    def fake_run(argv, **kwargs):
        captured["argv"] = argv
        captured.update(kwargs)
        return Result()

    monkeypatch.setattr(capture.subprocess, "run", fake_run)
    result = capture.subprocess_runner(["pg_dump", "--version"])

    assert result.returncode == 0
    assert captured["argv"] == ["pg_dump", "--version"]
    assert captured["shell"] is False


def test_pg_dump_connection_removes_credentials_from_argv() -> None:
    dsn, env = capture._pg_dump_connection(
        "postgresql://capture-user:s%40cret@db.internal:5432/manuals_rag?sslmode=require"
    )

    assert dsn == "postgresql://db.internal:5432/manuals_rag?sslmode=require"
    assert "capture-user" not in dsn
    assert "cret" not in dsn
    assert env is not None
    assert env["PGUSER"] == "capture-user"
    assert env["PGPASSWORD"] == "s@cret"


class PostgresToolControlRunner:
    def __init__(self, compose_file: Path, *, service: str = "postgres", number: str = "1") -> None:
        self.compose_file = compose_file.resolve()
        self.service = service
        self.number = number
        self.calls: list[list[str]] = []

    def __call__(self, argv: list[str], *, env=None) -> capture.CommandResult:
        self.calls.append(argv)
        if argv[-4:] == ["ps", "--all", "--quiet", "postgres"]:
            return capture.CommandResult(0, "canonical-postgres\n")
        if argv[:3] == ["docker", "container", "inspect"]:
            return capture.CommandResult(
                0,
                json.dumps(
                    [
                        {
                            "Config": {
                                "Labels": {
                                    "com.docker.compose.project": "fixture",
                                    "com.docker.compose.service": self.service,
                                    "com.docker.compose.container-number": self.number,
                                    "com.docker.compose.oneoff": "False",
                                    "com.docker.compose.project.config_files": str(self.compose_file),
                                }
                            },
                            "State": {"Running": True, "Status": "running"},
                        }
                    ]
                ),
            )
        raise AssertionError(f"unexpected control command: {argv}")


class PostgresToolProcessRunner:
    def __init__(self) -> None:
        self.calls: list[tuple[list[str], dict[str, object]]] = []
        self.restore_input = b""

    def __call__(self, argv: list[str], **kwargs):
        self.calls.append((argv, kwargs))
        if "pg_dump" in argv:
            kwargs["stdout"].write(b"PGDMP streamed fixture")
            return type("Result", (), {"returncode": 0, "stderr": b""})()
        if "pg_restore" in argv:
            self.restore_input = kwargs["stdin"].read()
            return type("Result", (), {"returncode": 0, "stdout": b"archive list", "stderr": b""})()
        raise AssertionError(f"unexpected process command: {argv}")


def test_compose_postgres_tools_stream_dump_and_restore_without_secret_argv(tmp_path: Path) -> None:
    compose_file = tmp_path / "compose.yml"
    compose_file.write_text("services: {}\n", encoding="utf-8")
    control = PostgresToolControlRunner(compose_file)
    process = PostgresToolProcessRunner()
    runner = capture.ComposePostgresToolRunner(
        compose_file,
        "fixture",
        runner=control,
        process_runner=process,
    )
    dump_path = tmp_path / "backup" / "postgres.dump"
    environment = {"PGUSER": "capture-user", "PGPASSWORD": "never-in-argv"}

    result = runner(
        [
            "pg_dump",
            "--format=custom",
            "--snapshot",
            "00000003-0000001B-1",
            "--file",
            str(dump_path),
            "--dbname",
            "postgresql://postgres:5432/manuals_rag",
        ],
        env=environment,
    )
    restore = runner(["pg_restore", "--list", str(dump_path)])

    assert result.returncode == 0
    assert restore.stdout == "archive list"
    assert dump_path.read_bytes() == b"PGDMP streamed fixture"
    assert process.restore_input == b"PGDMP streamed fixture"
    dump_command = process.calls[0][0]
    assert dump_command[:2] == ["docker", "exec"]
    assert ["--env", "PGUSER"] == dump_command[2:4]
    assert ["--env", "PGPASSWORD"] == dump_command[4:6]
    assert "never-in-argv" not in " ".join(dump_command)
    assert "capture-user" not in " ".join(dump_command)
    assert process.calls[0][1]["shell"] is False


def test_compose_postgres_tools_reject_noncanonical_container_and_credential_dsn(tmp_path: Path) -> None:
    compose_file = tmp_path / "compose.yml"
    compose_file.write_text("services: {}\n", encoding="utf-8")
    destination = tmp_path / "dump"
    request = [
        "pg_dump", "--format=custom", "--snapshot", "snapshot", "--file", str(destination),
        "--dbname", "postgresql://postgres:5432/manuals_rag",
    ]
    wrong_service = capture.ComposePostgresToolRunner(
        compose_file,
        "fixture",
        runner=PostgresToolControlRunner(compose_file, service="api"),
        process_runner=PostgresToolProcessRunner(),
    )
    with pytest.raises(capture.CaptureError, match="canonical Compose identity"):
        wrong_service(request)

    safe_identity = capture.ComposePostgresToolRunner(
        compose_file,
        "fixture",
        runner=PostgresToolControlRunner(compose_file),
        process_runner=PostgresToolProcessRunner(),
    )
    request[-1] = "postgresql://user:secret@postgres:5432/manuals_rag"
    with pytest.raises(capture.CaptureError, match="credentials must not appear"):
        safe_identity(request)


def _runtime_container(
    *,
    compose_file: Path,
    container_id: str,
    service: str,
    image_id: str,
    reference: str,
    oneoff: str = "False",
    number: str = "1",
    running: bool = True,
) -> dict[str, object]:
    return {
        "Id": container_id,
        "Image": image_id,
        "Config": {
            "Image": reference,
            "Labels": {
                "com.docker.compose.project": "fixture",
                "com.docker.compose.service": service,
                "com.docker.compose.oneoff": oneoff,
                "com.docker.compose.container-number": number,
                "com.docker.compose.config-hash": f"config-{service}",
                "com.docker.compose.project.config_files": str(compose_file.resolve()),
            },
        },
        "State": {"Running": running, "Status": "running" if running else "exited"},
    }


class RuntimeRunner:
    def __init__(
        self,
        *,
        compose_file: Path,
        containers: list[dict[str, object]],
        images: list[dict[str, object]],
        declared: tuple[str, ...] = ("postgres", "qdrant", "worker-ingest"),
        image_inspect_error: str = "",
    ) -> None:
        self.compose_file = compose_file
        self.containers = containers
        self.images = images
        self.declared = declared
        self.image_inspect_error = image_inspect_error
        self.calls: list[list[str]] = []

    def __call__(self, argv: list[str], *, env=None) -> capture.CommandResult:
        self.calls.append(argv)
        if "images" in argv and "compose" in argv:
            raise AssertionError("docker compose images must not be used for provenance")
        if argv[-2:] == ["config", "--no-interpolate"]:
            return capture.CommandResult(0, "services: {}\n")
        if argv[-2:] == ["config", "--services"]:
            return capture.CommandResult(0, "\n".join(self.declared) + "\n")
        if argv[:2] == ["docker", "ps"]:
            return capture.CommandResult(
                0,
                "\n".join(str(item["Id"]) for item in self.containers) + "\n",
            )
        if argv[:3] == ["docker", "container", "inspect"]:
            ids = set(argv[3:])
            rows = [item for item in self.containers if item["Id"] in ids]
            return capture.CommandResult(0, json.dumps(rows))
        if argv[:3] == ["docker", "image", "inspect"]:
            if self.image_inspect_error:
                return capture.CommandResult(1, stderr=self.image_inspect_error)
            ids = set(argv[3:])
            rows = [item for item in self.images if item["Id"] in ids]
            return capture.CommandResult(0, json.dumps(rows))
        if argv[:3] == ["git", "-C", str(self.compose_file.parent)]:
            return capture.CommandResult(0, "a03c001b3a0abcf184cb6a7ccc67b57ece4cd075\n")
        if argv[:3] == ["docker", "volume", "ls"]:
            return capture.CommandResult(0, "fixture_pg\nfixture_qdrant\nfixture_minio\n")
        raise AssertionError(f"unexpected runtime command: {argv}")


def _runtime_client(
    tmp_path: Path,
    *,
    containers: list[dict[str, object]],
    images: list[dict[str, object]],
    declared: tuple[str, ...] = ("postgres", "qdrant", "worker-ingest"),
    required_services: tuple[str, ...] = ("postgres", "qdrant"),
    image_inspect_error: str = "",
) -> tuple[capture.ComposeRuntimeClient, RuntimeRunner, Path]:
    compose_file = tmp_path / "compose.yml"
    compose_file.write_text("services: {}\n", encoding="utf-8")
    runner = RuntimeRunner(
        compose_file=compose_file,
        containers=containers,
        images=images,
        declared=declared,
        image_inspect_error=image_inspect_error,
    )
    client = capture.ComposeRuntimeClient(
        compose_file,
        "fixture",
        [{"name": "embedding", "digest": "sha256:model"}],
        runner=runner,
        required_services=required_services,
    )
    return client, runner, compose_file


def test_runtime_uses_only_current_running_non_oneoff_containers_and_records_digest(
    tmp_path: Path,
) -> None:
    compose_file = tmp_path / "compose.yml"
    postgres_id = f"sha256:{'1' * 64}"
    qdrant_id = f"sha256:{'2' * 64}"
    containers = [
        _runtime_container(
            compose_file=compose_file,
            container_id="current-postgres",
            service="postgres",
            image_id=postgres_id,
            reference="postgres:16-alpine",
        ),
        _runtime_container(
            compose_file=compose_file,
            container_id="current-qdrant",
            service="qdrant",
            image_id=qdrant_id,
            reference="qdrant/qdrant:v1.15.4",
        ),
        # A running one-off is ignored; a stale stopped one-off would not be
        # returned by docker ps at all. Neither can poison image inspection.
        _runtime_container(
            compose_file=compose_file,
            container_id="stale-oneoff",
            service="postgres",
            image_id=f"sha256:{'9' * 64}",
            reference="deleted:old",
            oneoff="True",
            running=False,
        ),
    ]
    images = [
        {"Id": postgres_id, "RepoDigests": [f"postgres@sha256:{'a' * 64}"]},
        {"Id": qdrant_id, "RepoDigests": []},
    ]
    client, runner, compose_file = _runtime_client(
        tmp_path,
        containers=containers,
        images=images,
    )

    result = client.capture(destination=tmp_path / "captured-compose.yml", source_root=compose_file.parent)

    assert result["images"] == [
        {"service": "postgres", "reference": "postgres:16-alpine", "digest": f"sha256:{'a' * 64}"},
        {"service": "qdrant", "reference": "qdrant/qdrant:v1.15.4", "digest": qdrant_id},
    ]
    image_call = next(argv for argv in runner.calls if argv[:3] == ["docker", "image", "inspect"])
    assert "stale-oneoff" not in image_call
    assert f"sha256:{'9' * 64}" not in image_call


def test_runtime_accepts_valid_host_source_revision_without_runtime_git(tmp_path: Path) -> None:
    compose_file = tmp_path / "compose.yml"
    image_id = f"sha256:{'1' * 64}"
    containers = [
        _runtime_container(
            compose_file=compose_file,
            container_id="current-postgres",
            service="postgres",
            image_id=image_id,
            reference="postgres:16-alpine",
        )
    ]
    images = [{"Id": image_id, "RepoDigests": []}]
    runner = RuntimeRunner(
        compose_file=compose_file,
        containers=containers,
        images=images,
        declared=("postgres",),
    )
    revision = "a03c001b3a0abcf184cb6a7ccc67b57ece4cd075"
    client = capture.ComposeRuntimeClient(
        compose_file,
        "fixture",
        [{"name": "embedding", "digest": "sha256:model"}],
        runner=runner,
        required_services=("postgres",),
        source_revision=revision,
    )

    result = client.capture(destination=tmp_path / "captured-compose.yml", source_root=tmp_path)

    assert result["source_revision"] == revision
    assert not any(argv[:2] == ["git", "-C"] for argv in runner.calls)


def test_runtime_rejects_invalid_source_revision_override(tmp_path: Path) -> None:
    compose_file = tmp_path / "compose.yml"
    compose_file.write_text("services: {}\n", encoding="utf-8")
    with pytest.raises(capture.CaptureError, match="source revision override"):
        capture.ComposeRuntimeClient(
            compose_file,
            "fixture",
            [{"name": "embedding", "digest": "sha256:model"}],
            source_revision="main",
        )


def test_runtime_fails_closed_when_running_container_image_is_missing(tmp_path: Path) -> None:
    compose_file = tmp_path / "compose.yml"
    image_id = f"sha256:{'1' * 64}"
    containers = [
        _runtime_container(
            compose_file=compose_file,
            container_id=f"container-{service}",
            service=service,
            image_id=image_id,
            reference=f"example/{service}:current",
        )
        for service in ("postgres", "qdrant")
    ]
    client, _, compose_file = _runtime_client(
        tmp_path,
        containers=containers,
        images=[],
        image_inspect_error="No such image",
    )

    with pytest.raises(capture.CaptureError, match="runtime provenance command failed: No such image"):
        client.capture(destination=tmp_path / "captured-compose.yml", source_root=compose_file.parent)


def test_runtime_rejects_duplicate_current_service_containers(tmp_path: Path) -> None:
    compose_file = tmp_path / "compose.yml"
    image_id = f"sha256:{'1' * 64}"
    containers = [
        _runtime_container(
            compose_file=compose_file,
            container_id=container_id,
            service="postgres",
            image_id=image_id,
            reference="postgres:16-alpine",
        )
        for container_id in ("postgres-a", "postgres-b")
    ]
    containers.append(
        _runtime_container(
            compose_file=compose_file,
            container_id="qdrant",
            service="qdrant",
            image_id=image_id,
            reference="qdrant/qdrant:v1.15.4",
        )
    )
    client, _, compose_file = _runtime_client(tmp_path, containers=containers, images=[])

    with pytest.raises(capture.CaptureError, match="multiple canonical containers"):
        client.capture(destination=tmp_path / "captured-compose.yml", source_root=compose_file.parent)


def test_runtime_rejects_missing_declared_service(tmp_path: Path) -> None:
    compose_file = tmp_path / "compose.yml"
    image_id = f"sha256:{'1' * 64}"
    containers = [
        _runtime_container(
            compose_file=compose_file,
            container_id="postgres",
            service="postgres",
            image_id=image_id,
            reference="postgres:16-alpine",
        )
    ]
    client, _, compose_file = _runtime_client(tmp_path, containers=containers, images=[])

    with pytest.raises(capture.CaptureError, match="missing required current services: qdrant"):
        client.capture(destination=tmp_path / "captured-compose.yml", source_root=compose_file.parent)


def test_runtime_records_stopped_app_and_workers_but_requires_live_data_services(
    tmp_path: Path,
) -> None:
    compose_file = tmp_path / "compose.yml"
    services = ("postgres", "api", "worker-ingest")
    containers: list[dict[str, object]] = []
    images: list[dict[str, object]] = []
    for index, service in enumerate(services, start=1):
        image_id = f"sha256:{str(index) * 64}"
        containers.append(
            _runtime_container(
                compose_file=compose_file,
                container_id=f"container-{service}",
                service=service,
                image_id=image_id,
                reference=f"example/{service}:current",
                running=service == "postgres",
            )
        )
        images.append({"Id": image_id, "RepoDigests": []})
    client, _, compose_file = _runtime_client(
        tmp_path,
        containers=containers,
        images=images,
        declared=services,
        required_services=services,
    )

    result = client.capture(destination=tmp_path / "captured-compose.yml", source_root=compose_file.parent)

    assert {item["service"] for item in result["images"]} == set(services)

    containers[0]["State"] = {"Running": False, "Status": "exited"}
    client, _, compose_file = _runtime_client(
        tmp_path,
        containers=containers,
        images=images,
        declared=services,
        required_services=services,
    )
    with pytest.raises(capture.CaptureError, match="required data service postgres is not running"):
        client.capture(destination=tmp_path / "second-compose.yml", source_root=compose_file.parent)

    containers[0]["State"] = {"Running": True, "Status": "running"}
    containers[2]["State"] = {"Running": True, "Status": "running"}
    client, _, compose_file = _runtime_client(
        tmp_path,
        containers=containers,
        images=images,
        declared=services,
        required_services=services,
    )
    with pytest.raises(capture.CaptureError, match="worker service worker-ingest must be stopped"):
        client.capture(destination=tmp_path / "third-compose.yml", source_root=compose_file.parent)
