# Untrusted document ingestion

The upload endpoint and ingestion worker treat every source document as hostile.
Only PDFs are admitted. Filename, declared media type, PDF signature and trailer,
encryption, page count, object count, page geometry, image-reference counts,
embedded files, and active-content markers are checked before parsing. The API
performs the gate before object persistence; the worker repeats it after a
bounded object-store read and verifies the stored byte count and SHA-256.

## Parser boundary

The worker parses each admitted PDF in a fresh child process. The child uses a
mode `0700` temporary directory and mode `0600` input/output files, inherits no
datastore or authentication credentials in its environment, sets model libraries to offline mode,
blocks Python socket connections, disables core dumps and privilege gain, and
is constrained by CPU, address-space, file-size, file-descriptor, process-count,
and wall-clock limits. The process group is killed at the deadline and its
temporary directory is removed on every exit path. Only a schema-validated
`ParseResult` crosses back into the long-lived worker.

Expected rejections use stable error codes. Unexpected library exceptions and
source-derived parser details are logged only to the protected worker log; the
durable ingestion status receives `DOCUMENT_PROCESSING_FAILED` or a bounded
parser-isolation code. Do not copy parser stderr or exception strings into an
API response, event payload, or ticket.

## Deployment requirements

Application safeguards do not replace container and kernel controls. Production
must additionally provide all of the following:

- a read-only root filesystem with a dedicated, size-limited, `noexec`,
  `nosuid`, `nodev` parser temporary mount;
- a non-root UID, `no-new-privileges`, all Linux capabilities dropped, a
  default-deny seccomp/AppArmor/SELinux profile, and a strict PID limit;
- default-deny egress for the worker/parser workload. Python socket blocking and
  offline model flags are defense in depth, not a kernel network firewall;
- a parser-specific container or mount namespace that does not mount `/run/secrets`
  or datastore credentials. A subprocess shares the worker filesystem, so the
  environment allowlist alone cannot hide files mounted into the parent;
- preloaded, immutable Docling/model artifacts. Parsing must not download code,
  models, fonts, or OCR data at runtime;
- container memory/CPU quotas below the node's exhaustion threshold, with one
  ingestion job per worker unless a separately load-tested cgroup budget exists;
- malware/content-disarm scanning before promoting an upload beyond quarantine
  if organizational policy requires it.

`PARSER_REQUIRE_KERNEL_NETWORK_ISOLATION=true` makes child startup fail closed
unless `unshare(CLONE_NEWNET)` succeeds. Many production runtimes intentionally
deny that syscall; in those environments leave the flag false and enforce
default-deny egress at the pod/container network-policy layer.

## Operator checks

Before rollout, exercise a normal PDF plus oversized, encrypted, archive,
embedded-file, active-content, excessive-page, excessive-object, and parser
timeout samples. Confirm each run fails before persistence or indexing, the
failure reason contains no source text or host path, no parser temp directory is
left behind, and no egress attempt reaches DNS or the network. Alert on repeated
admission codes and parser resource-limit terminations, but do not attach source
bytes or raw exception content to telemetry.
