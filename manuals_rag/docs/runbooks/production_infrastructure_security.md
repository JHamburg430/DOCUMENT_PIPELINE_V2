# Production infrastructure security

The production stack is `infra/compose/docker-compose.production.yml`. It is a
standalone deployment definition. Do not merge it with `docker-compose.yml`;
that file is deliberately a loopback-only local-development stack with known
bootstrap credentials.

## Release inputs

1. Copy `.env.production.example` to a deployment-owned path outside the
   repository and replace every placeholder.
2. Resolve every container image to an audited `name@sha256:<digest>` reference.
   Build the application image with
   `infra/docker/python-service.production.Dockerfile`, passing an audited
   `PYTHON_BASE_IMAGE=name@sha256:<digest>`, scan it, sign it, and promote its
   resulting digest as `MANUALS_RAG_IMAGE`.
3. Create `SECRETS_DIR` with root-owned mode `0700`. Create the following
   newline-tolerant, mode `0600` files:

   - `postgres_password` and `postgres_dsn`; the DSN must include the same
     password and `sslmode=verify-full` (or `verify-ca`).
   - `redis_password` and `redis_url`; the URL must be `rediss://`, include the
     same password, and include the CA/client-certificate options required by
     the selected Redis client policy.
   - `qdrant_api_key` (at least 32 random bytes).
   - `minio_access_key` (at least 12 random characters) and
     `minio_secret_key` (at least 32 random bytes).
   - `auth_jwt_secret` (at least 32 random bytes).
   - `ui_api_token`, a dedicated, narrowly scoped service JWT accepted by the
     API. Do not reuse an administrator's interactive token.
   - `grafana_admin_password` (a unique random value).
   - `alertmanager_critical_webhook_url` and
     `alertmanager_warning_webhook_url`, each containing one approved external
     HTTPS receiver URL. Keep embedded tokens in these mode `0600` files; never
     put them in `.env`, Compose, or source control.

4. Create `TLS_DIR` with a private deployment CA and service certificates for
   `postgres`, `redis`, `minio`, and `qdrant`. Certificates must contain the
   corresponding Compose DNS name in their SAN. Private keys must be readable
   only by the container identity that consumes them. The directory contains:
   `ca.crt`, `postgres.crt`, `postgres.key`, `redis.crt`, `redis.key`,
   `minio.crt`, `minio.key`, `qdrant.crt`, and `qdrant.key`.
5. Validate release references and secret/certificate permissions, then render
   Compose without starting services:

   ```bash
   set -a
   . /secure/deploy/manuals-rag.env
   set +a
   python3 manuals_rag/scripts/validate_production_infrastructure.py
   docker compose \
     --env-file /secure/deploy/manuals-rag.env \
     -f manuals_rag/infra/compose/docker-compose.production.yml \
     config --quiet
   ```

   The deployment environment must also set the exact, pre-existing
   `MANUALS_REDIS_VOLUME_NAME`, `MANUALS_PROMETHEUS_VOLUME_NAME`, and
   `MANUALS_GRAFANA_VOLUME_NAME` values. Follow
   `docs/runbooks/runtime_volume_persistence.md`; never guess a volume name or
   allow a deployment tool to substitute an empty volume.

The production definition publishes only API, UI, and Grafana, bound to
`127.0.0.1` by default for a host reverse proxy. Postgres, Redis, MinIO,
Qdrant, Prometheus, and Alertmanager have no host ports. The data and metrics networks are
Docker-internal. Changing `INGRESS_BIND_ADDRESS` is an explicit exposure
decision and requires a firewall and TLS termination review.

## Startup rejection policy

When `APP_ENV=production`, API startup fails before accepting traffic if any of
these are true:

- authentication is not HS256 JWT, the signing secret is weak, or issuer or
  audience is missing;
- CORS includes a wildcard, `null`, or a non-HTTPS origin;
- rate limiting or the evidence gate is disabled;
- PostgreSQL lacks a strong credential or verified TLS, Redis lacks password
  authentication or TLS, Qdrant lacks HTTPS or an API key, or MinIO uses
  plaintext/default credentials;
- any configured model/inference endpoint is plaintext, or inference fallback
  is enabled;
- release provenance is incomplete, dirty, malformed, or does not match the
  deployed source tree.

Application credentials support the conventional `<NAME>_FILE` form so Docker
secret contents are read at process startup rather than embedded in images or
the Compose model. Supplying both the direct and file form is rejected.

## Rotation and rollout

Credential and CA rotation cannot be completed safely by a source-code change.
Stage new credentials/certificates, update both server and client material,
validate a canary, then perform a rolling replacement. JWT signing-key rotation
needs an overlap window or an identity-provider key-ring strategy; this HS256
implementation accepts one active secret, so a direct replacement invalidates
all existing tokens. Redis, PostgreSQL, MinIO, and Qdrant credentials must be
rotated in the datastore first or atomically with their dependent services.

Before rollout, separately verify host firewall policy, reverse-proxy TLS and
security headers, certificate issuance/renewal, secret-manager access controls,
backup encryption, image signature/vulnerability policy, GPU device policy,
and off-host observability retention. Compose resource limits require a Docker
Compose implementation that enforces `deploy.resources`; confirm effective
cgroup limits on the target host.

No live service is restarted or credential is rotated by this runbook.
Runtime volume reconciliation is also a separate, explicitly authorized
maintenance operation. The infrastructure preflight and volume planner are
read-only and do not make that change.
