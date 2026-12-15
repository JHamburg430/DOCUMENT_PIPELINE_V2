# Supply-chain release gate

This gate is an offline promotion check. It does not pull packages or images,
refresh vulnerability databases, or sign artifacts. A production release is
eligible only after the build system supplies the exact evidence described
below and `create-bundle` exits successfully.

## Enforced invariants

- Production Python dependencies in `requirements.txt` use one exact `==` pin.
  Editable installs, VCS/direct URLs, nested requirements, ranges, and insecure
  package indexes are rejected. The exact manifest bytes are recorded in the
  release bundle.
- The production base image, application image, and every Compose service image
  are immutable `name@sha256:<64 hex>` references. Tags are rejected.
- The final application image has a complete CycloneDX JSON SBOM. The SBOM must
  contain every declared Python dependency and attest
  `manuals-rag:final-image-complete=true`.
- An offline scan report is bound to the SBOM checksum, is recent, uses a recent
  vulnerability database, has complete license results for every SBOM
  component, and contains no affected HIGH or CRITICAL findings. Unknown and
  policy-denied licenses fail the release.
- Every source/build input and evidence artifact is SHA-256 bound into the
  release bundle. The bundle embeds an in-toto Statement v1 using the SLSA
  provenance predicate and binds all promoted image digests.
- Release provenance is generated only for a clean Git checkout. Verification
  rejects a different revision or any changed bound artifact.

The production Dockerfile copies only the application, packages, operational
scripts, and operator-evaluation fixtures. `.dockerignore` excludes local
credentials, reports, caches, temporary corpora, and build output from both the
production and development build contexts.

## Static audit

Run this before building:

```bash
cd manuals_rag
python3 scripts/release/supply_chain_gate.py policy-check
```

The checked-in policy is
`infra/release/supply-chain-policy.json`. Policy changes are themselves bound
into every release bundle.

## Required image lock

Resolve images in trusted build infrastructure, then save a JSON file in the
release evidence directory. Every value must be a real registry digest:

```json
{
  "schema_version": 1,
  "images": {
    "ALERTMANAGER_IMAGE": "registry.example/alertmanager@sha256:<64 hex>",
    "GRAFANA_IMAGE": "registry.example/grafana@sha256:<64 hex>",
    "MANUALS_RAG_IMAGE": "registry.example/manuals-rag@sha256:<64 hex>",
    "MINIO_IMAGE": "registry.example/minio@sha256:<64 hex>",
    "POSTGRES_IMAGE": "registry.example/postgres@sha256:<64 hex>",
    "PROMETHEUS_IMAGE": "registry.example/prometheus@sha256:<64 hex>",
    "QDRANT_IMAGE": "registry.example/qdrant@sha256:<64 hex>",
    "REDIS_IMAGE": "registry.example/redis@sha256:<64 hex>"
  },
  "build_args": {
    "PYTHON_BASE_IMAGE": "registry.example/python@sha256:<64 hex>"
  }
}
```

Pass it to the static audit with `--images-lock PATH` to reject missing, extra,
or tag-based references before a build.

## SBOM generation

The preferred SBOM is produced by a container-aware scanner against the final
`MANUALS_RAG_IMAGE` digest, because it includes both OS and Python transitive
dependencies. Export CycloneDX JSON and add this metadata property only when the
scanner covered the final image filesystem:

```json
{
  "name": "manuals-rag:final-image-complete",
  "value": "true"
}
```

For an offline Python-only image, the built-in inventory command can create the
CycloneDX document without network access:

```bash
python3 scripts/release/supply_chain_gate.py generate-sbom \
  --complete \
  --output release-evidence/manuals-rag.cdx.json
```

`--complete` is an operator attestation. Use it only while executing inside the
final production image. An inventory without that flag is intentionally
ineligible for promotion. A container-aware SBOM remains preferable because a
Python inventory cannot enumerate native libraries installed by the base image
or package manager.

## Normalized offline scan report

Convert the scanner's immutable output to this normalized JSON format while
preserving the original scanner result beside it:

```json
{
  "schema_version": 1,
  "complete": true,
  "generated_at": "2026-10-22T16:00:00Z",
  "sbom_sha256": "<sha256 of exact CycloneDX JSON bytes>",
  "scanner": {
    "name": "scanner-name",
    "version": "scanner-version",
    "database_updated_at": "2026-10-22T15:00:00Z"
  },
  "vulnerabilities": [
    {
      "id": "CVE-YYYY-NNNN",
      "package": "package==version",
      "severity": "LOW",
      "status": "affected"
    }
  ],
  "licenses": [
    {
      "package": "package==version",
      "license_id": "SPDX-LICENSE-ID",
      "status": "allowed"
    }
  ]
}
```

There must be exactly one license result for every SBOM component key
`normalized-name==version`. The gate does not accept an exception/allowlist for
HIGH or CRITICAL findings. Fix the image or record a scanner-supported
`not_affected`/`fixed` status backed by upstream evidence.
Each license also needs an explicit `allowed` decision from the configured
license-policy scan; missing decisions, SPDX `LicenseRef` values, unknown
licenses, and denied licenses fail closed.

## Create and verify release evidence

Run from a clean, committed checkout. Evidence inputs must live beneath the
repository root so subsequent verification can resolve the exact same paths.

```bash
python3 scripts/release/supply_chain_gate.py create-bundle \
  --images-lock release-evidence/images.lock.json \
  --sbom release-evidence/manuals-rag.cdx.json \
  --scan-report release-evidence/scan.normalized.json \
  --builder-id 'https://ci.example/builders/manuals-rag' \
  --invocation-id "$CI_PIPELINE_ID" \
  --output release-evidence/release.bundle.json

python3 scripts/release/supply_chain_gate.py verify-bundle \
  --bundle release-evidence/release.bundle.json
```

Promotion tooling should populate the production Compose variables only from
the verified image lock. Do not copy tag-based values from a developer `.env`.

## Remaining external controls

This repository can generate checksums and unsigned provenance, but cannot
establish a hardware- or identity-backed signature by itself. Production CI
must sign the release bundle and final image digest (for example with an
organization-managed key or keyless workload identity), publish the SBOM and
provenance as registry attestations, and verify them against the deployment
trust policy before promotion. Registry immutability/retention, scanner database
refresh, signing identity, transparency-log requirements, and license-owner
approval are deployment-owner inputs and remain fail-closed until configured.
