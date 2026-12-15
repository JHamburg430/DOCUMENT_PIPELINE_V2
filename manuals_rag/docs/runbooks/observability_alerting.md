# Manuals RAG observability and alerting

This runbook is the activation and acceptance procedure for the Prometheus rules
under `infra/prometheus`. A healthy scrape is not alerting acceptance. Production
acceptance requires loaded and healthy rules, a configured notification receiver,
an acknowledged test notification, and a named owner.

## Current repository contract

Prometheus scrapes `api:8600/metrics` every 15 seconds, loads
`/etc/prometheus/alerts.yml`, and sends alerts to `alertmanager:9093` on the
internal metrics network. Production Compose mounts the Prometheus and
Alertmanager configurations read-only. Grafana provisions the Prometheus
datasource and the read-only `Manuals RAG Operations` dashboard. The repository
does not provision Grafana alert rules or contact points; these Prometheus rules
flow only through the production Alertmanager routes.

The five Prometheus rules cover API availability, dependency readiness, full-query
p95 latency, answer abstentions, and agentic controller errors. The offline rule
tests cover target disappearance, the readiness hold period, and the low-volume
abstention-rate calculation.

Every rule has `owner=manuals-rag-operations`. Critical alerts use
`severity=critical` and `escalation=immediate-page`; warning alerts use
`severity=warning` and `escalation=operations-ticket`. Alertmanager requires all
four service/owner/severity/escalation labels to agree before delivery. Anything
else resolves to the non-delivering `unmatched-alerts` receiver. A firing critical
service alert inhibits warning notifications for that service.

Production receiver URLs are Docker secrets, not environment variables or
source-controlled values:

- `alertmanager_critical_webhook_url` contains one approved HTTPS paging URL;
- `alertmanager_warning_webhook_url` contains one approved HTTPS ticket URL.

The infrastructure preflight rejects plaintext, loopback, userinfo-bearing, or
fragment-bearing production receiver URLs. Local Compose uses
`alertmanager.local.yml`, whose only receiver is non-delivering.

## Required decisions before activation

Record all of these in the deployment change before calling the gate complete:

- the service owner and primary/secondary responder rotation;
- the paging or ticket receiver and its secret-management location;
- warning and critical escalation destinations and acknowledgement targets;
- the production Prometheus retention, image digest, and external storage policy;
- approval of the provisioned operations dashboard and the service SLO/thresholds.

The repository supplies the routing path, not the receiver accounts or the
responder roster. Provision both receiver URL secrets outside source control and
record an explicit owner acceptance before deployment. Do not commit webhook
tokens, mail credentials, or pager keys. Grafana's empty receiver is not a
delivery path for these Prometheus rules.

## Offline validation

Run from `manuals_rag/infra/prometheus` with the same pinned Prometheus image that
will be deployed:

```bash
promtool check rules alerts.yml
promtool check config prometheus.yml
promtool test rules alerts_test.yml
amtool check-config ../alertmanager/alertmanager.yml
python3 ../../scripts/health/verify_alertmanager_delivery.py
```

The Python verifier defaults to a no-network dry run. It checks the complete
rule metadata and route/secret-file contract and reports `external_requests: 0`.
For an isolated delivery proof, provide the Alertmanager binary:

```bash
python3 ../../scripts/health/verify_alertmanager_delivery.py \
  --local-delivery \
  --alertmanager-binary /audited/bin/alertmanager
```

This mode derives a temporary config that removes both production `url_file`
entries, replaces them with an ephemeral `127.0.0.1` capture server, submits one
warning and one critical synthetic alert, and requires both named receivers to
arrive. It never reads receiver secrets and cannot target a non-loopback sink.

Resolve every warning or failure before touching the running service. Also render
the exact production Compose manifest and verify that both files resolve to the
   intended immutable release checkout, not another worktree:

```bash
docker compose -f ../compose/docker-compose.yml config --quiet
docker compose -f ../compose/docker-compose.yml config
   docker inspect compose-prometheus-1 compose-alertmanager-1
```

The inspection must show read-only mounts for both Prometheus files and
`/etc/alertmanager/alertmanager.yml`, the two receiver secrets only on
Alertmanager, and the approved image digests and checkout.

## Controlled activation

1. Announce the change window and confirm the on-call owner is present.
2. Confirm the API target is healthy and capture the pre-change Prometheus config,
   target, rules, and alerts API responses.
3. Deploy Alertmanager and validate its configuration and readiness before
   connecting Prometheus. Confirm neither secret appears in rendered Compose,
   environment output, or logs.
4. Recreate only Prometheus from the intended immutable release manifest. A reload
   is acceptable only when the file is already mounted and the lifecycle endpoint
   is deliberately enabled; this Compose service does not enable it.
5. Wait for two scrape intervals, then verify the API target remains `up`, all five
   rule health values are `ok`, and no unexpected alert is pending or firing.
6. Send an Alertmanager test notification to each production route and obtain an
   acknowledgement from the named responder.
7. Exercise one approved non-disruptive synthetic alert, verify pending-to-firing
   timing and delivery, then remove the synthetic rule and confirm resolution is
   delivered. Never stop the production API to test `ManualsRagApiDown`.
8. Capture API outputs, timestamps, image/config digests, receiver acknowledgement,
   and the rollback result in the change record.

Useful read-only checks:

```bash
curl -fsS http://127.0.0.1:9090/-/ready
curl -fsS http://127.0.0.1:9090/api/v1/status/config
curl -fsS http://127.0.0.1:9090/api/v1/targets
curl -fsS http://127.0.0.1:9090/api/v1/rules
curl -fsS http://127.0.0.1:9090/api/v1/alerts
curl -fsS http://127.0.0.1:9090/api/v1/alertmanagers
```

Alertmanager deliberately has no production host port. Query its readiness and
status from an authenticated administration path or an ephemeral container on
the `metrics` network; do not publish port 9093 to obtain acceptance evidence.

## Acceptance evidence

The gate is closed only when the retained evidence shows:

- the production target is `up` with no scrape error;
- both expected groups and exactly five expected rule names are loaded;
- every loaded rule reports `health: ok` and the config references `alerts.yml`;
- Prometheus reports at least one active Alertmanager target;
- the approved receiver acknowledged a test notification and a synthetic alert;
- each alert has a named owner, escalation policy, and reviewed response procedure;
- a dashboard exposes availability/readiness, traffic, latency, abstention rate,
  and controller errors using the production datasource;
- the rollback restores the prior known-good config without losing scrape health.

Repository validation and loopback delivery do not close the production gate.
Closure still depends on deployment-owned HTTPS receiver secrets, a named
primary and secondary responder, a documented acknowledgement/escalation target,
delivery and resolution acknowledgements from each real receiver, and captured
evidence from the deployed immutable image/config digests.

## Rollback

Restore the previously captured, digest-pinned Prometheus/Alertmanager configs and
recreate only the affected observability services. Re-run the target, rule-health,
and Alertmanager checks. If delivery cannot be restored, keep the production gate
open and route the incident through the declared manual escalation path.
