# OpenClaw monitor: PROVIS node discovery

The monitor reads connected PROVIS Inference Node heartbeats from the
inference gateway. It does not require a second GPU-telemetry application on
each node and it does not probe or store per-PC GPU addresses.

## Service configuration

Configure the monitor service with the verified gateway URL and an
administrator-controlled token file:

```ini
Environment=PROVIS_INFERENCE_GATEWAY_URL=https://provis-openclaw-gateway-01.taile64607.ts.net:8445
Environment=PROVIS_INFERENCE_GATEWAY_TOKEN_FILE=/etc/provis/inference-monitor.gateway-token
```

The token file is not part of the application bundle and must be readable only
by the monitor service account. The monitor sends it only as `X-Gateway-Token`
to `GET /v1/nodes`; it never returns or logs the token. An existing
`INFERENCE_GATEWAY_URL` / `INFERENCE_GATEWAY_TOKEN` environment pair is also
accepted for deployments that already provide those values securely.

## Data contract

`GET /v1/nodes` is the authoritative source. Each node heartbeat supplies the
node identity, endpoint, health, inference-enable state, heartbeat timestamp,
GPU UUID/name/VRAM/utilization/temperature, and installed/loaded model
inventory. A node is shown as connected only when its heartbeat is fresh and
the node is healthy with inference enabled. GPU process PIDs are intentionally
not fabricated; the gateway heartbeat does not contain them, so process
telemetry is shown as unavailable for remote nodes.

The monitor exposes the reconciled inventory through `/api/gpus` and
`/api/snapshot`, including `provisNodeDiscovery` status and host records with
`discoverySource: "inference-gateway-heartbeat"`.

## Verification

After installing the service drop-in, restart only the monitor and verify:

```bash
curl -fsS http://127.0.0.1:8501/api/health
curl -fsS http://127.0.0.1:8501/api/gpus
```

The second response should contain `provisNodeDiscovery.online: true`, a
nonzero `connectedCount`, and the GPU UUIDs reported by the gateway. A 401 or
403 is an authorization/configuration issue; it must not be worked around by
making `/v1/nodes` public.
