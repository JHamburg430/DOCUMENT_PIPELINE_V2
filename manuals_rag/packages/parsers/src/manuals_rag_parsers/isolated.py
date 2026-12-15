"""Parent-side controller for disposable, resource-limited parser processes."""

from __future__ import annotations

import json
import os
import resource
import signal
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

from manuals_rag_schemas.documents import ParseResult

@dataclass(frozen=True)
class ParserIsolationPolicy:
    timeout_seconds: float = 900.0
    cpu_seconds: int = 840
    memory_bytes: int = 64 * 1024 * 1024 * 1024
    max_open_files: int = 256
    max_output_bytes: int = 512 * 1024 * 1024
    max_processes: int = 64
    temp_root: str | None = None
    deny_python_network: bool = True
    require_kernel_network_isolation: bool = False


class ParserIsolationError(RuntimeError):
    def __init__(self, code: str, public_message: str) -> None:
        self.public_code = code
        self.public_message = public_message
        super().__init__(f"{code}: {public_message}")


def _set_limit(kind: int, value: int) -> None:
    if value <= 0:
        return
    current_soft, current_hard = resource.getrlimit(kind)
    hard = value if current_hard == resource.RLIM_INFINITY else min(value, current_hard)
    resource.setrlimit(kind, (min(value, hard), hard))


def _child_limits(policy: ParserIsolationPolicy) -> None:
    os.umask(0o077)
    _set_limit(resource.RLIMIT_CPU, policy.cpu_seconds)
    _set_limit(resource.RLIMIT_AS, policy.memory_bytes)
    _set_limit(resource.RLIMIT_NOFILE, policy.max_open_files)
    _set_limit(resource.RLIMIT_FSIZE, policy.max_output_bytes)
    if hasattr(resource, "RLIMIT_NPROC"):
        _set_limit(resource.RLIMIT_NPROC, policy.max_processes)
    if hasattr(resource, "RLIMIT_CORE"):
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))

    # PR_SET_NO_NEW_PRIVS prevents exec-time privilege gain even when the
    # container runtime accidentally includes a setuid binary.
    try:
        import ctypes

        libc = ctypes.CDLL(None, use_errno=True)
        if libc.prctl(38, 1, 0, 0, 0) != 0:  # PR_SET_NO_NEW_PRIVS
            raise OSError(ctypes.get_errno(), "prctl(PR_SET_NO_NEW_PRIVS) failed")
    except Exception:
        # Kernel/container enforcement is independently required in production;
        # lack of prctl support does not weaken the rlimits above.
        pass

    if policy.require_kernel_network_isolation:
        clone_newnet = getattr(os, "CLONE_NEWNET", 0x40000000)
        try:
            os.unshare(clone_newnet)
        except (AttributeError, OSError) as exc:
            raise RuntimeError("kernel network namespace isolation unavailable") from exc


def _write_exclusive(path: Path, data: bytes) -> None:
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    descriptor = os.open(path, flags, 0o600)
    try:
        with os.fdopen(descriptor, "wb", closefd=False) as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
    finally:
        os.close(descriptor)


def _read_bounded(path: Path, limit: int) -> bytes:
    flags = os.O_RDONLY
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    descriptor = os.open(path, flags)
    try:
        with os.fdopen(descriptor, "rb", closefd=False) as handle:
            payload = handle.read(limit + 1)
    finally:
        os.close(descriptor)
    if len(payload) > limit:
        raise ParserIsolationError("PARSER_OUTPUT_LIMIT", "Isolated parser output exceeded its configured limit.")
    return payload


def _sanitized_environment(policy: ParserIsolationPolicy) -> dict[str, str]:
    allowed_names = {
        "PATH",
        "PYTHONPATH",
        "PYTHONHOME",
        "LD_LIBRARY_PATH",
        "LANG",
        "LC_ALL",
        "TZ",
        "CUDA_VISIBLE_DEVICES",
        "NVIDIA_VISIBLE_DEVICES",
        "NVIDIA_DRIVER_CAPABILITIES",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "SSL_CERT_FILE",
    }
    allowed_prefixes = ("DOCLING_", "CUDA_", "NVIDIA_", "TORCH_")
    environment = {
        name: value
        for name, value in os.environ.items()
        if name in allowed_names or name.startswith(allowed_prefixes)
    }
    environment.update(
        {
            "HOME": "/nonexistent",
            "XDG_CACHE_HOME": "/tmp/parser-cache",
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "DOCLING_ARTIFACTS_PATH": os.getenv("DOCLING_ARTIFACTS_PATH", "/models/docling"),
            "NO_PROXY": "*",
            "no_proxy": "*",
            "MANUALS_RAG_PARSER_DENY_NETWORK": "1" if policy.deny_python_network else "0",
        }
    )
    return environment


def parse_document_isolated(
    document_version_id: str,
    filename: str,
    data: bytes,
    *,
    policy: ParserIsolationPolicy | None = None,
) -> ParseResult:
    """Parse PDF bytes in a one-shot process and return a validated result."""

    policy = policy or ParserIsolationPolicy()
    temp_parent = policy.temp_root or None
    with tempfile.TemporaryDirectory(prefix="manuals-rag-parse-", dir=temp_parent) as directory:
        workspace = Path(directory)
        os.chmod(workspace, 0o700)
        input_path = workspace / "input.pdf"
        output_path = workspace / "result.json"
        _write_exclusive(input_path, data)

        child_environment = _sanitized_environment(policy)
        child_environment["HOME"] = str(workspace)
        child_environment["XDG_CACHE_HOME"] = str(workspace / "cache")

        command = [
            sys.executable,
            "-m",
            "manuals_rag_parsers.sandbox_runner",
            "--input",
            str(input_path),
            "--output",
            str(output_path),
            "--document-version-id",
            str(document_version_id),
            "--filename",
            filename,
        ]
        process = subprocess.Popen(
            command,
            cwd=workspace,
            env=child_environment,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            close_fds=True,
            start_new_session=True,
            preexec_fn=lambda: _child_limits(policy),
        )
        try:
            return_code = process.wait(timeout=policy.timeout_seconds)
        except subprocess.TimeoutExpired as exc:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()
            raise ParserIsolationError("PARSER_TIMEOUT", "Isolated parser exceeded its wall-clock deadline.") from exc

        if return_code != 0:
            if return_code < 0:
                raise ParserIsolationError("PARSER_RESOURCE_LIMIT", "Isolated parser was terminated by a resource limit.")
            if output_path.exists():
                try:
                    envelope = json.loads(_read_bounded(output_path, min(policy.max_output_bytes, 64 * 1024)))
                    code = str(envelope.get("code") or "PARSER_FAILED")
                    message = str(envelope.get("message") or "Document parser rejected the input.")
                    raise ParserIsolationError(code, message)
                except (json.JSONDecodeError, OSError, TypeError, UnicodeDecodeError):
                    pass
            raise ParserIsolationError("PARSER_FAILED", "Document parser failed in an isolated process.")
        if not output_path.exists():
            raise ParserIsolationError("PARSER_PROTOCOL_ERROR", "Isolated parser did not produce a result.")

        try:
            envelope = json.loads(_read_bounded(output_path, policy.max_output_bytes))
            if envelope.get("ok") is not True:
                raise ParserIsolationError(
                    str(envelope.get("code") or "PARSER_FAILED"),
                    str(envelope.get("message") or "Document parser rejected the input."),
                )
            return ParseResult.model_validate(envelope["result"])
        except ParserIsolationError:
            raise
        except Exception as exc:
            raise ParserIsolationError("PARSER_PROTOCOL_ERROR", "Isolated parser returned an invalid result.") from exc


def isolation_policy_from_settings(settings: object) -> ParserIsolationPolicy:
    return ParserIsolationPolicy(
        timeout_seconds=float(getattr(settings, "parser_timeout_seconds", 900.0)),
        cpu_seconds=int(getattr(settings, "parser_cpu_seconds", 840)),
        memory_bytes=int(getattr(settings, "parser_memory_bytes", 64 * 1024 * 1024 * 1024)),
        max_open_files=int(getattr(settings, "parser_max_open_files", 256)),
        max_output_bytes=int(getattr(settings, "parser_max_output_bytes", 512 * 1024 * 1024)),
        max_processes=int(getattr(settings, "parser_max_processes", 64)),
        temp_root=str(getattr(settings, "parser_temp_root", "") or "") or None,
        deny_python_network=bool(getattr(settings, "parser_deny_network", True)),
        require_kernel_network_isolation=bool(
            getattr(settings, "parser_require_kernel_network_isolation", False)
        ),
    )
