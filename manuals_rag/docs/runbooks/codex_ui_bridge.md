# Codex response bridge for the Manuals RAG console

The improvement-loop action buttons use a host-side Codex app-server bridge.
The RAG UI remains in Docker; the bridge runs on the host because the
authenticated Codex CLI and Codex home are not mounted into the UI container.

Start it from the repository root:

```bash
python3 manuals_rag/scripts/codex_ui_bridge.py --bind 172.17.0.1 --port 8768
```

The bridge binds only to the Docker host interface used by
`host.docker.internal`, not to the LAN/Tailscale interfaces. It creates a
local bearer token at `manuals_rag/test_reports/.codex_ui_bridge_token`; this
file is ignored by Git and is shared with the mounted UI container. The token
is not a Codex credential.

Codex first returns a bounded JSON action contract (`message`, `options`, and
`recommended_option_id`). The UI renders only those model-generated options;
it does not supply a fixed action menu. Selecting one sends that option back
to the same run-specific Codex thread, and the next response replaces the
menu with newly generated options.

Each turn uses a read-only Codex thread with network disabled and no approval
capability. The UI persists the request and response under
`test_reports/improvement_loop/codex/` and polls it into the same improvement
card. If the bridge is unavailable, the selection remains a durable
`.codex-next.json` handoff and the UI explicitly says that Codex was not
reached.
