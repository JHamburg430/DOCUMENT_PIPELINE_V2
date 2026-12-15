from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from http.client import RemoteDisconnected
from json import dumps, loads
from pathlib import Path
import os
import re
import subprocess
import sys
from threading import Thread
from time import monotonic
from time import sleep
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from apps.ui.durable_journal import SQLiteEventJournal
from apps.ui import server as ui_server
from manuals_rag_evals.evaluation_contract import score_evidence_contract
from manuals_rag_evals.retrieval_eval import RetrievalEvalCase


UI_DIR = Path(__file__).resolve().parents[2] / "apps" / "ui"


@pytest.fixture(autouse=True)
def _configured_ui_server_credential(monkeypatch):
    monkeypatch.setattr(ui_server, "UI_UPSTREAM_TOKEN", "unit-test-server-token")


def _serve(handler_cls):
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
    # Existing functional UI tests exercise route behavior under the explicit
    # loopback-only development escape hatch. Security-boundary tests below
    # construct a server without this opt-in.
    httpd.ui_unsafe_local_mode = True
    httpd.ui_bind_host = "127.0.0.1"
    thread = Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    return httpd


class UpstreamHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(b'{"ok":true}')

    def do_HEAD(self):
        self.send_response(204)
        self.send_header("X-Upstream", "head-ok")
        self.end_headers()


class StreamingUpstreamHandler(BaseHTTPRequestHandler):
    def do_POST(self):
        content_length = int(self.headers.get("Content-Length") or "0")
        if content_length:
            self.rfile.read(content_length)
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson")
        self.end_headers()
        self.wfile.write(b'{"event":"eval_queued","run_id":"run-1"}\n')
        self.wfile.flush()
        sleep(0.4)
        self.wfile.write(b'{"event":"eval_started","run_id":"run-1"}\n')
        self.wfile.flush()


class UiHandler(ui_server.ManualsRagUiHandler):
    pass


def test_static_assets_are_served_with_webview_safe_cache_headers():
    httpd = _serve(UiHandler)
    try:
        with urlopen(f"http://127.0.0.1:{httpd.server_port}/app.js", timeout=5) as response:
            assert response.status == 200
            assert response.headers["Cache-Control"] == "no-store, no-cache, must-revalidate, max-age=0"
            assert response.headers["Pragma"] == "no-cache"
            assert response.headers["Expires"] == "0"
    finally:
        httpd.shutdown()


def test_bm25_reconciliation_defaults_to_dry_run_and_registers_ui_contract(monkeypatch, tmp_path):
    started = []

    class DeferredThread:
        def __init__(self, *, target, args, daemon):
            started.append((target, args, daemon))

        def start(self):
            return None

    monkeypatch.setattr(ui_server, "TEST_REPORTS_DIR", tmp_path)
    monkeypatch.setattr(ui_server, "MANUALS_ROOT", tmp_path.parent)
    monkeypatch.setattr(ui_server, "BM25_RECONCILIATION_JOBS", {})
    monkeypatch.setattr(ui_server, "Thread", DeferredThread)
    monkeypatch.setattr(ui_server, "_try_publish_component_event", lambda *args, **kwargs: None)

    job = ui_server._start_bm25_reconciliation_job({"corpus_id": "manuals_test"})

    assert job["mode"] == "dry_run"
    assert job["status"] == "queued"
    assert job["run_id"].startswith("bm25-reconcile-")
    assert job["status_url"].endswith(job["run_id"])
    assert job["event_url"].endswith(f"run_id={job['run_id']}")
    assert job["artifact"].endswith(f"bm25_reconciliation_{job['run_id']}.json")
    assert started == [(ui_server._run_bm25_reconciliation_job, (job["run_id"],), True)]


def test_bm25_apply_requires_an_existing_explicitly_accepted_plan(monkeypatch):
    monkeypatch.setattr(ui_server, "BM25_RECONCILIATION_JOBS", {})

    with pytest.raises(ValueError, match="accepted_plan_sha256"):
        ui_server._start_bm25_reconciliation_job({
            "mode": "apply",
            "corpus_id": "manuals_test",
            "plan_run_id": "bm25-reconcile-000000000001",
            "snapshot_ref": "snapshot-1",
        })


def test_agent_matrix_source_tree_hash_is_deterministic_and_excludes_runtime_reports(tmp_path):
    (tmp_path / "packages").mkdir()
    (tmp_path / "packages" / "module.py").write_text("value = 1\n", encoding="utf-8")
    (tmp_path / "test_reports").mkdir()
    report = tmp_path / "test_reports" / "live.json"
    report.write_text('{"status":"running"}\n', encoding="utf-8")

    first = ui_server._deterministic_source_tree_sha256(tmp_path)
    report.write_text('{"status":"completed"}\n', encoding="utf-8")
    second = ui_server._deterministic_source_tree_sha256(tmp_path)
    (tmp_path / "packages" / "module.py").write_text("value = 2\n", encoding="utf-8")
    third = ui_server._deterministic_source_tree_sha256(tmp_path)

    assert first == second
    assert third != second


def test_agent_matrix_command_propagates_one_run_identity_and_source_provenance(tmp_path):
    job_id = "agent-matrix-contract"
    dataset = tmp_path / "smoke.jsonl"
    report = tmp_path / f"agent_evaluation_matrix_{job_id}.json"
    snapshot = {
        "corpus_id": "manuals_prod_smoke",
        "limit": 16,
        "offset": 0,
        "max_hops": 4,
        "case_concurrency": 1,
        "backend_concurrency": 1,
        "no_llm": False,
    }
    provenance = {
        "revision": "release-revision",
        "branch": "codex/release",
        "dirty": True,
        "content_sha256": "a" * 64,
    }

    command = ui_server._agent_matrix_command(job_id, dataset, report, snapshot, provenance)

    assert command[command.index("--run-id") + 1] == job_id
    assert command[command.index("--source-revision") + 1] == "release-revision"
    assert command[command.index("--source-branch") + 1] == "codex/release"
    assert command[command.index("--source-tree-sha256") + 1] == "a" * 64
    assert "--source-dirty" in command
    assert command[command.index("--output") + 1] == str(report)


def test_agent_matrix_source_provenance_uses_tree_identity_without_git(monkeypatch):
    monkeypatch.delenv("SOURCE_REVISION", raising=False)
    monkeypatch.delenv("SOURCE_BRANCH", raising=False)
    monkeypatch.delenv("SOURCE_DIRTY", raising=False)
    monkeypatch.setattr(ui_server, "_ui_git_output", lambda *_args: "")
    monkeypatch.setattr(ui_server, "_deterministic_source_tree_sha256", lambda _root: "b" * 64)

    provenance = ui_server._agent_matrix_source_provenance()

    assert provenance == {
        "revision": f"tree-sha256:{'b' * 64}",
        "branch": "workspace-tree",
        "dirty": True,
        "content_sha256": "b" * 64,
        "content_hash_kind": "source_tree_sha256",
    }


def test_agent_matrix_terminal_event_reconciles_the_per_run_artifact(monkeypatch, tmp_path):
    job_id = "agent-matrix-artifact"
    dataset = tmp_path / "smoke.jsonl"
    dataset.write_text("{}\n", encoding="utf-8")
    reports = tmp_path / "test_reports"
    reports.mkdir()
    monkeypatch.setattr(ui_server, "MANUALS_ROOT", tmp_path)
    monkeypatch.setattr(ui_server, "TEST_REPORTS_DIR", reports)
    monkeypatch.setattr(
        ui_server,
        "AGENT_MATRIX_JOBS",
        {
            job_id: {
                "id": job_id,
                "status": "queued",
                "dataset": dataset.name,
                "corpus_id": "manuals_prod_smoke",
                "limit": 1,
                "offset": 0,
                "max_hops": 4,
                "case_concurrency": 1,
                "backend_concurrency": 1,
                "completed_questions": 0,
                "no_llm": True,
            }
        },
    )
    monkeypatch.setattr(
        ui_server,
        "_agent_matrix_source_provenance",
        lambda: {
            "revision": "revision",
            "branch": "branch",
            "dirty": False,
            "content_sha256": "c" * 64,
        },
    )
    monkeypatch.setattr(ui_server, "_ui_event_journal", lambda: (_ for _ in ()).throw(RuntimeError("offline")))
    published = []
    monkeypatch.setattr(ui_server, "_try_publish_component_event", lambda *args, **kwargs: published.append((args, kwargs)))

    class Stdout:
        def readline(self):
            return ""

    class Process:
        stdout = Stdout()
        returncode = 0

        def poll(self):
            return 0

        def wait(self, timeout):
            return 0

    monkeypatch.setattr(ui_server.subprocess, "Popen", lambda *args, **kwargs: Process())
    monkeypatch.setattr(ui_server.select, "select", lambda *_args, **_kwargs: ([Process.stdout], [], []))

    ui_server._run_agent_matrix_job(job_id, dataset)

    terminal = next(kwargs for _args, kwargs in published if kwargs.get("phase") == "job_completed")
    assert terminal["artifact_ref"] == f"test_reports/agent_evaluation_matrix_{job_id}.json"
    assert ui_server.AGENT_MATRIX_JOBS[job_id]["results_path"] == terminal["artifact_ref"]


def test_improvement_handoff_next_action_tracks_selected_button():
    assert "focused retrieval" in ui_server._improvement_next_action("target_retrieval")
    assert "grounded-answer" in ui_server._improvement_next_action("target_grounding")
    assert "failure patterns" in ui_server._improvement_next_action("generate_regressions")


def test_improvement_review_persists_one_click_codex_handoff(monkeypatch, tmp_path):
    reports = tmp_path / "test_reports" / "improvement_loop"
    reports.mkdir(parents=True)
    run_id = "retrieval-eval-one-click"
    record_path = reports / f"{run_id}.json"
    record_path.write_text(
        ui_server.json.dumps({
            "run_id": run_id,
            "summary": {"failure_classes": {"retrieval_recall": 2}},
            "review": {"status": "pending"},
            "handoff": {},
            "codex": {"status": "completed", "options": [{"id": "target_retrieval", "label": "Inspect recall", "description": "Inspect the recall failures."}]},
        }),
        encoding="utf-8",
    )
    monkeypatch.setattr(ui_server, "TEST_REPORTS_DIR", tmp_path / "test_reports")
    monkeypatch.setattr(ui_server, "_codex_bridge_request", lambda *args, **kwargs: None)
    httpd = _serve(UiHandler)
    try:
        body = ui_server.json.dumps({"run_id": run_id, "status": "approved", "selected_action": "target_retrieval"}).encode()
        request = Request(
            f"http://127.0.0.1:{httpd.server_port}/local/improvement-loop/review",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(request, timeout=5) as response:
            payload = loads(response.read())
        assert payload["codex_received"] is False
        assert payload["codex"]["status"] == "unavailable"
        handoff = loads((reports / f"{run_id}.codex-next.json").read_text(encoding="utf-8"))
        assert handoff["selected_action"] == "target_retrieval"
        assert "Inspect the recall" in handoff["next_action"]
        assert handoff["delivery"] == "codex_handoff_file"
    finally:
        httpd.shutdown()


def test_improvement_review_queues_real_codex_turn_and_persists_request(monkeypatch, tmp_path):
    reports = tmp_path / "test_reports" / "improvement_loop"
    reports.mkdir(parents=True)
    run_id = "retrieval-eval-codex-bridge"
    (reports / f"{run_id}.json").write_text(
        ui_server.json.dumps({"run_id": run_id, "summary": {"failure_classes": {"retrieval_recall": 1}}, "review": {"status": "pending"}, "handoff": {}, "codex": {"status": "completed", "options": [{"id": "target_retrieval", "label": "Inspect recall", "description": "Inspect the recall failures."}]}}),
        encoding="utf-8",
    )
    monkeypatch.setattr(ui_server, "TEST_REPORTS_DIR", tmp_path / "test_reports")
    monkeypatch.setattr(ui_server, "_codex_bridge_request", lambda method, path, body=None: {"request_id": "a" * 32, "status": "queued"} if method == "POST" else None)
    httpd = _serve(UiHandler)
    try:
        body = ui_server.json.dumps({"run_id": run_id, "status": "approved", "selected_action": "target_retrieval"}).encode()
        request = Request(f"http://127.0.0.1:{httpd.server_port}/local/improvement-loop/review", data=body, headers={"Content-Type": "application/json"}, method="POST")
        with urlopen(request, timeout=5) as response:
            payload = loads(response.read())
        assert payload["codex_received"] is True
        assert payload["codex"]["request_id"] == "a" * 32
        stored = loads((reports / f"{run_id}.json").read_text(encoding="utf-8"))
        assert stored["codex"]["status"] == "queued"
    finally:
        httpd.shutdown()


def test_improvement_review_returns_current_options_for_stale_button(monkeypatch, tmp_path):
    reports = tmp_path / "test_reports" / "improvement_loop"
    reports.mkdir(parents=True)
    run_id = "retrieval-eval-stale-menu"
    (reports / f"{run_id}.json").write_text(
        ui_server.json.dumps({
            "run_id": run_id,
            "summary": {"failure_classes": {"retrieval_recall": 1}},
            "review": {"status": "pending"},
            "handoff": {},
            "codex": {
                "status": "completed",
                "request_id": "b" * 32,
                "options": [{"id": "old_action", "label": "Old action", "description": "No longer current."}],
            },
        }),
        encoding="utf-8",
    )
    monkeypatch.setattr(ui_server, "TEST_REPORTS_DIR", tmp_path / "test_reports")

    def bridge(method, path, body=None):
        if method == "GET" and path.endswith("b" * 32):
            return {
                "request_id": "b" * 32,
                "status": "completed",
                "options": [{"id": "new_action", "label": "New action", "description": "Use the current menu."}],
                "message": "The menu was refreshed.",
            }
        return None

    monkeypatch.setattr(ui_server, "_codex_bridge_request", bridge)
    httpd = _serve(UiHandler)
    try:
        body = ui_server.json.dumps({"run_id": run_id, "status": "approved", "selected_action": "old_action"}).encode()
        request = Request(
            f"http://127.0.0.1:{httpd.server_port}/local/improvement-loop/review",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(HTTPError) as raised:
            urlopen(request, timeout=5)
        assert raised.value.code == 409
        response = loads(raised.value.read())
        assert response["code"] == "stale_codex_option"
        assert [item["id"] for item in response["options"]] == ["new_action"]
        stored = loads((reports / f"{run_id}.json").read_text(encoding="utf-8"))
        assert [item["id"] for item in stored["codex"]["options"]] == ["new_action"]
        assert stored["review"]["status"] == "pending"
    finally:
        httpd.shutdown()


def test_index_cache_buster_matches_app_asset_version():
    app_js = (UI_DIR / "app.js").read_text()
    index_html = (UI_DIR / "index.html").read_text()

    asset_version = re.search(r'ASSET_VERSION = "([^"]+)"', app_js).group(1)
    assert f"/app.js?v={asset_version}" in index_html
    assert f"/styles.css?v={asset_version}" in index_html


def test_production_readiness_timeline_is_top_level_and_live():
    app_js = (UI_DIR / "app.js").read_text()
    index_html = (UI_DIR / "index.html").read_text()
    styles_css = (UI_DIR / "styles.css").read_text()

    assert index_html.index('class="production-readiness"') < index_html.index('id="evaluation"')
    assert 'id="production-readiness-timeline"' in index_html
    assert 'id="production-readiness-summary"' in index_html
    assert "/local/production-readiness" in app_js
    assert "renderProductionReadiness" in app_js
    assert 'const progressText = `${completed}/${total}`' in app_js
    assert "updateProductionReadinessAgentProgress(job)" in app_js
    assert "results remain provisional until reconciliation" in app_js
    assert ".readiness-timeline" in styles_css
    assert ".readiness-step.running" in styles_css
    assert "overflow-x: auto" in styles_css


def test_production_readiness_snapshot_uses_verified_artifacts_and_live_matrix(tmp_path, monkeypatch):
    reports = tmp_path / "test_reports"
    evidence = reports / "retrieval_improvement"
    evidence.mkdir(parents=True)
    (reports / "document_metadata_backfill_20260928_v7_literal.audit.json").write_text(dumps({
        "checks_passed": True,
        "documents": [
            {"audited_grounded_items": 12, "checks_passed": True},
            {"audited_grounded_items": 8, "checks_passed": True},
        ],
    }))
    (evidence / "production_acceptance_test.json").write_text(dumps({
        "accepted": True,
        "dataset": {"case_count": 200},
        "source": {"revision": "abcdef123456"},
    }))
    monkeypatch.setattr(ui_server, "TEST_REPORTS_DIR", reports)
    monkeypatch.setattr(ui_server, "MANUALS_ROOT", tmp_path)
    monkeypatch.setattr(ui_server, "_external_agent_matrix_run", lambda: {
        "artifact_run_id": "agent-matrix-live",
        "status": "running",
        "completed": 81,
        "total": 200,
    })
    monkeypatch.setenv("AGENTIC_RETRIEVAL_ENABLED", "false")

    snapshot = ui_server._build_production_readiness()

    assert snapshot["schema"] == "manuals-rag-production-readiness-v1"
    assert snapshot["complete_count"] == 2
    assert snapshot["active_milestone_id"] == "active-corpus-evidence"
    milestones = {item["id"]: item for item in snapshot["milestones"]}
    assert milestones["corpus-metadata"]["status"] == "complete"
    assert milestones["heldout-benchmark"]["status"] == "complete"
    assert milestones["active-corpus-evidence"]["status"] == "unavailable"
    assert milestones["agent-validation"]["status"] == "running"
    assert milestones["agent-validation"]["completed"] == 81
    assert milestones["agent-validation"]["total"] == 200
    assert milestones["production-enable"]["status"] == "pending"


def test_production_readiness_discovers_corpus_gate_reports_without_live_access(tmp_path, monkeypatch):
    reports = tmp_path / "test_reports"
    reports.mkdir()
    (reports / "corpus_preflight_demo.json").write_text(dumps({
        "run_id": "preflight-demo",
        "status": "blocked",
        "complete": False,
        "reason": "active corpus report is not authoritative",
    }))
    (reports / "current_chunk_content_audit_demo.blocked.json").write_text(dumps({
        "status": "unverified_blocked_before_query",
        "retrieved_count": 0,
        "unique_chunk_id_count": 10,
        "source_text_emitted": False,
    }))
    (reports / "current_facet_binding_reconciliation_demo.json").write_text(dumps({
        "accepted_count": 0,
        "rejected_count": 4,
        "full_corpus_acceptance": False,
    }))
    monkeypatch.setattr(ui_server, "TEST_REPORTS_DIR", reports)
    monkeypatch.setattr(ui_server, "MANUALS_ROOT", tmp_path)
    monkeypatch.setattr(ui_server, "_external_agent_matrix_run", lambda: None)
    snapshot = ui_server._build_production_readiness()
    reports_by_id = {item["id"]: item for item in snapshot["evidence_reports"]}
    assert reports_by_id["active-corpus-preflight"]["status"] == "blocked"
    assert reports_by_id["current-content-audit"]["status"] == "blocked"
    assert reports_by_id["facet-binding-audit"]["status"] == "blocked"
    assert all(item["authority"] == "provisional" for item in reports_by_id.values())
    assert snapshot["milestones"][0]["id"] == "active-corpus-evidence"


def test_readiness_reports_never_fall_back_to_another_selected_corpus(tmp_path, monkeypatch):
    reports = tmp_path / "test_reports"
    reports.mkdir()
    corpus_a = reports / "corpus_preflight_corpus_a.json"
    corpus_b = reports / "corpus_preflight_corpus_b.json"
    corpus_a.write_text(dumps({"run_id": "a", "status": "completed", "complete": True, "corpus_ids": ["corpus-a"]}))
    corpus_b.write_text(dumps({"run_id": "b", "status": "completed", "complete": True, "corpus_ids": ["corpus-b"]}))
    os.utime(corpus_a, ns=(1_000_000_000, 1_000_000_000))
    os.utime(corpus_b, ns=(2_000_000_000, 2_000_000_000))
    (reports / "current_chunk_content_audit_unscoped.json").write_text(dumps({
        "status": "completed", "complete": True, "verified": True,
    }))
    (reports / "current_facet_binding_reconciliation_unscoped.json").write_text(dumps({
        "status": "completed", "complete": True, "verified": True,
    }))
    monkeypatch.setattr(ui_server, "TEST_REPORTS_DIR", reports)
    monkeypatch.setattr(ui_server, "MANUALS_ROOT", tmp_path)

    selected = {item["id"]: item for item in ui_server._discover_readiness_reports("corpus-a")}

    assert selected["active-corpus-preflight"]["status"] == "completed"
    assert selected["active-corpus-preflight"]["evidence"].endswith("corpus_preflight_corpus_a.json")
    assert selected["active-corpus-preflight"]["corpus_id"] == "corpus-a"
    assert selected["current-content-audit"]["status"] == "unavailable"
    assert selected["facet-binding-audit"]["status"] == "unavailable"


def test_production_readiness_formats_structured_preflight_reason(tmp_path, monkeypatch):
    reports = tmp_path / "test_reports"
    reports.mkdir()
    (reports / "corpus_preflight_structured.json").write_text(dumps({
        "run_id": "clean-preflight-demo",
        "status": "blocked",
        "reason": {
            "kind": "corpus_preflight_blocked",
            "message": "corpus preflight blocked: 25 corpus mismatches, 0 invalid fixtures",
        },
    }))
    monkeypatch.setattr(ui_server, "TEST_REPORTS_DIR", reports)
    monkeypatch.setattr(ui_server, "MANUALS_ROOT", tmp_path)
    monkeypatch.setattr(ui_server, "_external_agent_matrix_run", lambda: None)

    snapshot = ui_server._build_production_readiness()
    report = next(item for item in snapshot["evidence_reports"] if item["id"] == "active-corpus-preflight")
    assert report["detail"] == "corpus preflight blocked: 25 corpus mismatches, 0 invalid fixtures Run clean-preflight-demo."


def test_production_readiness_marks_missing_corpus_reports_unavailable(tmp_path, monkeypatch):
    reports = tmp_path / "test_reports"
    reports.mkdir()
    monkeypatch.setattr(ui_server, "TEST_REPORTS_DIR", reports)
    monkeypatch.setattr(ui_server, "MANUALS_ROOT", tmp_path)
    monkeypatch.setattr(ui_server, "_external_agent_matrix_run", lambda: None)
    snapshot = ui_server._build_production_readiness()
    assert {item["status"] for item in snapshot["evidence_reports"]} == {"unavailable"}


def test_production_readiness_counts_live_completed_corpus_evidence(tmp_path, monkeypatch):
    reports = tmp_path / "test_reports"
    reports.mkdir()
    monkeypatch.setattr(ui_server, "TEST_REPORTS_DIR", reports)
    monkeypatch.setattr(ui_server, "MANUALS_ROOT", tmp_path)
    monkeypatch.setattr(ui_server, "_external_agent_matrix_run", lambda: None)
    monkeypatch.setattr(ui_server, "_corpus_readiness_reports", lambda corpus_id=None: [
        {"id": "active-corpus-preflight", "status": "completed", "detail": "live", "evidence": "live", "authority": "live"},
        {"id": "current-content-audit", "status": "completed", "detail": "live", "evidence": "live", "authority": "live"},
    ])

    snapshot = ui_server._build_production_readiness("corpus-test")

    milestone = next(item for item in snapshot["milestones"] if item["id"] == "active-corpus-evidence")
    assert milestone["status"] == "complete"
    assert milestone["completed"] == 1
    assert snapshot["complete_count"] == 1


def test_production_enablement_does_not_count_as_release_ready(tmp_path, monkeypatch):
    reports = tmp_path / "test_reports"
    reports.mkdir()
    monkeypatch.setattr(ui_server, "TEST_REPORTS_DIR", reports)
    monkeypatch.setattr(ui_server, "MANUALS_ROOT", tmp_path)
    monkeypatch.setattr(ui_server, "_external_agent_matrix_run", lambda: None)
    monkeypatch.setenv("AGENTIC_RETRIEVAL_ENABLED", "true")

    snapshot = ui_server._build_production_readiness()
    enablement = next(item for item in snapshot["milestones"] if item["id"] == "production-enable")
    assert snapshot["complete_count"] == 0
    assert enablement["status"] == "blocked"
    assert enablement["completed"] == 0
    assert "enabled in the runtime" in enablement["detail"]


def test_progress_steps_have_clickable_detail_disclosures():
    app_js = (UI_DIR / "app.js").read_text()
    styles_css = (UI_DIR / "styles.css").read_text()

    assert "data-progress-step" in app_js
    assert "setupProgressInteractions()" in app_js
    assert "renderProgressStepDetails" in app_js
    assert "renderProgressPayload" in app_js
    assert "payloadObject" in app_js
    assert "No step payload was received" in app_js
    assert "progressState.details" in app_js
    assert "formatProgressPayload" in app_js
    assert ".progress-details" in styles_css
    assert ".progress-sample" in styles_css
    assert ".progress-payload" in styles_css


def test_eval_matrix_view_is_available():
    app_js = (UI_DIR / "app.js").read_text()
    index_html = (UI_DIR / "index.html").read_text()
    styles_css = (UI_DIR / "styles.css").read_text()

    assert 'class="tab" data-tab="evaluation">Evaluation</button>' in index_html
    assert 'id="evaluation" class="tab-panel active"' not in index_html
    assert 'id="overview" class="tab-panel active"' in index_html
    assert 'id="question-matrix-workspace"' in index_html
    assert 'id="agent-lab"' in index_html
    assert 'id="pipeline-component-suite"' in index_html
    assert 'id="agent-matrix-workspace"' not in index_html
    assert 'id="research-agent-matrix-workspace"' not in index_html
    assert 'id="retrieval-policy-learning-workspace"' not in index_html
    assert 'data-tab="matrix"' not in index_html
    assert "End-to-End Eval" not in index_html
    assert 'data-tab="eval"' not in index_html
    assert 'id="eval"' not in index_html
    assert 'id="matrix-run-all-bank"' in index_html
    assert 'id="matrix-run-column"' in index_html
    assert 'id="matrix-use-model-judge"' in index_html
    assert 'id="matrix-stop-on-answer-failure" type="checkbox" checked' in index_html
    assert 'id="matrix-clear-results"' in index_html
    assert 'id="matrix-generate-questions"' in index_html
    assert 'id="matrix-clear-questions"' in index_html
    assert "Clear Questions" in index_html
    assert 'id="matrix-generation-task"' in index_html
    assert 'data-generation-field="single"' in index_html
    assert 'data-generation-field="multi"' in index_html
    assert 'data-generation-field="single-llm"' in index_html
    assert 'id="matrix-generation-count"' in index_html
    assert 'id="matrix-generation-window"' in index_html
    assert 'id="matrix-generation-per-window"' in index_html
    assert 'id="matrix-generation-num-ctx"' in index_html
    assert 'id="matrix-generation-num-ctx" type="number" min="0" max="262144" value="4096"' in index_html
    assert 'id="matrix-generation-prompt"' in index_html
    assert 'id="agent-chat-generation-count"' in index_html
    assert 'id="agent-chat-generation-task"' in index_html
    assert 'id="agent-chat-generation-timeout"' in index_html
    assert 'id="agent-chat-generation-resume"' in index_html
    assert 'id="agent-chat-question-job-status"' in index_html
    assert "model judged" in index_html
    assert "First use the document context" in index_html
    assert "return NONE" in index_html
    assert 'id="matrix-stop"' in index_html
    assert 'id="matrix-summary"' in index_html
    assert 'id="matrix-table"' in index_html
    assert 'id="matrix-filter-text"' in index_html
    assert 'id="matrix-filter-run"' in index_html
    assert 'id="matrix-filter-type"' in index_html
    assert 'id="matrix-filter-status"' in index_html
    assert 'id="matrix-column-picker"' in index_html
    assert "MATRIX_STAGES" in app_js
    assert "MATRIX_BASE_COLUMNS" in app_js
    assert "generation_review" in app_js
    assert "review_status" in app_js
    assert "review_label" in app_js
    assert "Review" in app_js
    assert "ACCEPT" in app_js
    assert "REJECT" in app_js
    assert "setupMatrixControls()" in app_js
    assert "startMatrixJob" in app_js
    assert "stop_on_answer_failure: stopOnAnswerFailure" in app_js
    assert "if (job.current_row_key) state.selectedMatrixKey = job.current_row_key" in app_js
    assert "stopMatrixJob" in app_js
    assert "clearMatrixResults" in app_js
    clear_generated_body = re.search(r"async function clearGeneratedQuestions\(\) \{(?P<body>.*?)\n\}", app_js, re.S).group("body")
    assert "state.matrixJob = null" in clear_generated_body
    assert "state.matrixJobTimer = null" in clear_generated_body
    assert "state.selectedMatrixKey = null" in clear_generated_body
    assert "resumeControl.checked = false" in clear_generated_body
    assert "saveMatrixGenerationDefaults()" in clear_generated_body
    assert "renderMatrixJobStatus(null)" in clear_generated_body
    assert "/local/question-matrix/clear" in app_js
    assert "/local/question-matrix/generate" in app_js
    assert "/local/question-matrix/questions/clear" in app_js
    assert "questionGenerationPayload" in app_js
    assert 'corpus_id: corpusId' in app_js
    assert "AGENT_CHAT_GENERATION_SETTINGS_KEY" in app_js
    assert "Submitting" in app_js
    assert "selectedPayload?.active_job" in app_js
    assert "MATRIX_GENERATION_DEFAULTS_KEY" in app_js
    assert "MATRIX_GENERATION_DEFAULT_PROMPT" in app_js
    assert "MATRIX_GENERATION_LEGACY_DEFAULT_PROMPTS" in app_js
    assert 'MATRIX_GENERATION_DEFAULT_NUM_CTX = "4096"' in app_js
    assert 'MATRIX_GENERATION_LEGACY_DEFAULT_NUM_CTX = new Set(["32768"])' in app_js
    assert "matrix-generation-prompt" in app_js
    assert "saveMatrixGenerationDefaults" in app_js
    assert "applyMatrixGenerationDefaults" in app_js
    assert "updateMatrixGenerationControlVisibility" in app_js
    assert "setGenerationFieldEnabled" in app_js
    assert "eventDetailText" in app_js
    assert "question_generation_model_stream" in app_js or "preview = Array.isArray(event.preview)" in app_js
    assert 'await loadQuestionMatrix();' in app_js
    assert "matrix-event-tail" in app_js

    assert ".matrix-event-tail" in styles_css
    assert "generated-question-list" in app_js
    assert ".generated-question-list" in styles_css
    assert "liveGeneratedQuestionRows" in app_js
    assert "liveGeneratedQuestionCandidatesFromEvents" in app_js
    assert "matrixItemsWithLiveGeneratedQuestions" in app_js
    assert "question_generation_model_completed" in app_js
    assert "question_review_started" in app_js
    assert "question_generation_rejected" in app_js
    assert "live question generation" in app_js
    assert "document_title" in app_js
    assert "product_model" in app_js
    assert "current-run-cell" in app_js
    assert "loadQuestionMatrix" in app_js
    assert "renderMatrixSummary" in app_js
    assert "renderQuestionMatrix(payload)" in app_js
    assert "updateQuestionMatrixLiveState" in app_js
    assert "getMatrixViewRows" in app_js
    assert "matrixSortButton" in app_js
    assert "matrixRowMatchesFilters" in app_js
    assert "renderMatrixColumnControls" in app_js
    assert "data-matrix-key" in app_js
    assert "data-matrix-stage" in app_js
    assert "data-matrix-sort" in app_js
    assert "data-matrix-visible" in app_js
    assert "data-matrix-stage-filter" in app_js
    poll_body = re.search(r"async function pollMatrixJob\(jobId\) \{(?P<body>.*?)\n\}", app_js, re.S).group("body")
    assert "updateQuestionMatrixLiveState()" in poll_body
    assert "renderQuestionMatrix(state.questionMatrix)" not in poll_body
    assert ".matrix-actions" in styles_css
    assert ".matrix-generation-controls" in styles_css
    assert ".matrix-view-controls" in styles_css
    assert ".matrix-column-options" in styles_css
    assert ".matrix-sort" in styles_css
    assert ".current-run-cell" in styles_css
    assert ".matrix-summary" in styles_css
    assert ".matrix-cell.blank" in styles_css
    assert "#ingestion.tab-panel.active" in styles_css
    assert "#ingestion > .panel" in styles_css


def test_global_corpus_scope_is_persisted_and_propagated():
    app_js = (UI_DIR / "app.js").read_text()
    index_html = (UI_DIR / "index.html").read_text()

    assert 'id="global-corpus-selector"' in index_html
    assert "GLOBAL_CORPUS_SCOPE_KEY" in app_js
    assert "loadCorpusScope" in app_js
    assert "changeGlobalCorpus" in app_js
    assert "applySelectedCorpusToControls" in app_js
    assert "corpusScopedPath" in app_js
    assert 'corpus_id: selectedCorpusId()' in app_js
    assert 'localJson(corpusScopedPath("/local/question-matrix"))' in app_js
    assert 'localJson(corpusScopedPath("/local/agent-matrix"))' in app_js
    assert 'corpus_ids: [selectedCorpusId()]' in app_js


def test_corpus_scope_excludes_unscoped_or_different_dataset_cases(tmp_path):
    dataset = tmp_path / "cases.jsonl"
    dataset.write_text(
        "\n".join(
            ui_server.json.dumps(item)
            for item in [
                {"case_id": "match", "source_metadata": {"corpus_id": "corpus-a"}},
                {"case_id": "other", "source_metadata": {"corpus_id": "corpus-b"}},
                {"case_id": "unknown", "query": "unscoped"},
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    assert ui_server._case_corpus_id({"source_metadata": {"corpus_id": "corpus-a"}}) == "corpus-a"
    assert ui_server._case_corpus_id({"query": "unscoped"}) == ""
    assert ui_server._dataset_matches_corpus({"path": str(dataset)}, "corpus-a") is True
    assert ui_server._dataset_matches_corpus({"path": str(dataset)}, "corpus-b") is True
    assert ui_server._dataset_matches_corpus({"path": str(dataset)}, "corpus-c") is False
    assert ui_server._dataset_matches_corpus({"path": str(dataset)}, "") is True


def test_complete_pipeline_evaluation_view_exposes_corpus_scoped_pipeline_layers():
    app_js = (UI_DIR / "app.js").read_text()
    index_html = (UI_DIR / "index.html").read_text()
    styles_css = (UI_DIR / "styles.css").read_text()

    assert "Complete pipeline evaluation" in index_html
    assert "Agent Backend Comparison" not in index_html
    assert "Research-Agent Acceptance" not in index_html
    assert "Full Pipeline Matrix" in index_html
    assert "Component Suite" in index_html
    assert "100-question release view" in index_html
    assert 'id="overview-model-output"' in index_html
    assert "model-output-feed" in index_html
    assert "data-overview-target" in app_js
    assert "model-output-card" in app_js
    assert 'id="run-pipeline-component-suite"' in index_html
    assert 'id="refresh-pipeline-component-suite"' in index_html
    assert 'id="pipeline-question-selector"' in index_html
    assert 'id="pipeline-suite-selection-detail"' in index_html
    assert 'id="ui-activity-indicator"' in index_html
    assert 'id="pipeline-suite-load-status"' in index_html
    assert 'id="pipeline-suite-run-feedback"' in index_html
    assert "ui-loading-mark" in styles_css
    assert "question_selection" in app_js
    assert "Failed questions" in app_js
    assert "/local/agent-matrix/run" in app_js
    assert "/local/agent-matrix/jobs/" in app_js
    assert "renderAgentMatrix" in app_js
    assert "LangGraph" in app_js
    assert "LlamaIndex" in app_js
    for layer in (
        "tool_selection",
        "candidate_recall",
        "document_retention",
        "hop_dependencies",
        "evidence_sufficiency",
        "grounded_answer",
        "latency_token_cost",
    ):
        assert layer in app_js
    assert ".agent-matrix-grid" in styles_css


def test_evaluation_workflows_use_sse_first_with_polling_fallback_and_terminal_reconciliation():
    app_js = (UI_DIR / "app.js").read_text()

    assert "new EventSource(" in app_js
    assert "/local/run-events/subscribe?run_id=" in app_js
    assert 'source.addEventListener("snapshot"' in app_js
    assert 'source.addEventListener("run-event"' in app_js
    assert "Native EventSource reconnects with Last-Event-ID" in app_js
    assert "consecutiveErrors >= 3" in app_js
    assert "finish(fallback)" in app_js
    assert "finish(reconcile)" in app_js
    assert "streamEvalRunToCompletion" in app_js
    assert "watchMatrixJob" in app_js
    assert "watchExternalEvaluation" in app_js
    assert 'streamKey: "external-evaluation"' in app_js
    assert "current-run questions" in app_js
    assert "watchAgentChatJob" in app_js
    assert "watchAgentLiveJob" in app_js
    assert "watchAgentMatrixJob" in app_js
    assert 'envelope.phase === "agent_matrix_progress"' in app_js
    assert "event.completed_questions != null" in app_js
    assert 'status: "provisional"' in app_js
    assert "provisional until terminal reconciliation" in app_js
    matrix_stage_block = re.search(
        r"const MATRIX_STAGES = \[(?P<body>.*?)\n\];",
        app_js,
        re.S,
    ).group("body")
    assert len(re.findall(r'^\s+key: "', matrix_stage_block, re.M)) == 17


def test_agent_live_runs_are_server_owned_and_reattachable(monkeypatch):
    requests = []

    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def __iter__(self):
            return iter(
                [
                    b'{"event":"plan_completed","policy":"test-policy","plan":{"mode":"single","hops":[]}}\n',
                    b'{"event":"run_completed","result":{"answer":"done"}}\n',
                ]
            )

    def fake_urlopen(request, timeout):
        requests.append(loads(request.data))
        assert timeout == 900
        return FakeResponse()

    monkeypatch.setattr(ui_server, "urlopen", fake_urlopen)
    with ui_server.AGENT_LIVE_LOCK:
        ui_server.AGENT_LIVE_JOBS.clear()
        monkeypatch.setattr(ui_server, "AGENT_LIVE_LATEST_ID", None)

    job = ui_server._start_agent_live_job(
        {
            "query": "Find the component, then its tolerance.",
            "corpus_ids": ["manuals"],
            "backends": ["langgraph_agent", "llamaindex_agent"],
            "max_retrieval_hops": 3,
        }
    )
    deadline = monotonic() + 2
    while monotonic() < deadline:
        with ui_server.AGENT_LIVE_LOCK:
            snapshot = ui_server.deepcopy(ui_server.AGENT_LIVE_JOBS[job["id"]])
        if snapshot["status"] not in {"queued", "running"}:
            break
        sleep(0.01)

    assert snapshot["status"] == "completed"
    assert {request["retrieval_orchestrator"] for request in requests} == {
        "langgraph_agent",
        "llamaindex_agent",
    }
    assert all(run["status"] == "completed" for run in snapshot["runs"].values())
    assert all(run["events"][-1]["event"] == "run_completed" for run in snapshot["runs"].values())
    assert ui_server.AGENT_LIVE_LATEST_ID == job["id"]


def test_agent_live_snapshot_recovers_durable_run_after_ui_restart(monkeypatch, tmp_path):
    run_id = "agent-run-012345abcdef"
    journal = SQLiteEventJournal(tmp_path / "events.sqlite3")
    monkeypatch.setattr(ui_server, "UI_EVENT_JOURNAL", journal)
    with ui_server.AGENT_LIVE_LOCK:
        ui_server.AGENT_LIVE_JOBS.clear()

    journal.publish(
        run_id=run_id,
        workflow="agent_chat",
        phase="job_queued",
        entity_type="run",
        entity_id=run_id,
        status="queued",
        payload={"backends": ["langgraph_agent"], "query": "Which setting applies?"},
    )
    journal.publish(
        run_id=run_id,
        workflow="agent_chat",
        phase="backend_started",
        entity_type="agent_backend",
        entity_id="langgraph_agent",
        status="running",
        payload={"backend": "langgraph_agent", "source": {"event": "run_started"}},
    )

    snapshot = ui_server._component_run_snapshot(run_id)

    assert snapshot["status"] == "failed"
    assert snapshot["error"] == "UI server restarted before the agent run published a terminal result."
    assert snapshot["recovered_from_event_journal"] is True
    assert snapshot["runs"]["langgraph_agent"]["status"] == "failed"
    assert snapshot["runs"]["langgraph_agent"]["events"] == [{"event": "run_started"}]
    journal.close()


def test_agent_chat_page_exposes_grounded_conversation_controls():
    app_js = (UI_DIR / "app.js").read_text()
    index_html = (UI_DIR / "index.html").read_text()
    styles_css = (UI_DIR / "styles.css").read_text()

    for element_id in (
        "agent-chat-form",
        "agent-chat-query",
        "agent-chat-backend",
        "agent-chat-max-hops",
        "agent-chat-max-tools",
        "agent-chat-max-seconds",
        "agent-chat-live-diagnostics",
        "agent-question-drawer-toggle",
        "agent-question-drawer-panel",
        "agent-chat-question-presets",
        "agent-chat-generate-questions",
        "agent-chat-run-all-questions",
        "agent-chat-refresh-questions",
    ):
        assert f'id="{element_id}"' in index_html
    assert 'data-tab="agent-chat"' in index_html
    assert "EVALUATION SET" in index_html
    assert "agentEvaluationQuestionsFromPayload" in app_js
    assert "startWorkbenchQuestionGeneration" in app_js
    assert "startWorkbenchQuestionRun" in app_js
    assert "setupAgentQuestionDrawer" in app_js
    assert "questionBankCollapsed" in app_js
    assert "renderAgentChatQuestionListState" in app_js
    assert "collapseAgentQuestionBank" in app_js
    assert 'id="agent-chat-question-presets-inline"' in app_js
    assert 'localPostJson("/local/question-matrix/generate"' in app_js
    assert 'localPostJson("/local/question-matrix/run"' in app_js
    assert 'localJson(corpusScopedPath("/local/question-matrix"))' in app_js
    assert "data-agent-suggestion" in app_js
    assert ".agent-question-drawer-panel" in styles_css
    assert ".agent-chat-question-list" in styles_css
    assert ".agent-chat-question-outcome" in styles_css
    assert "agent-diagnostics-column" in styles_css


def test_agent_chat_session_memory_is_bounded_and_clearable():
    with ui_server.AGENT_CHAT_SESSION_LOCK:
        ui_server.AGENT_CHAT_SESSIONS.clear()
    session = ui_server._agent_chat_session()
    for index in range(25):
        session = ui_server._update_agent_chat_session(
            session["id"],
            f"question {index}",
            {"answer": f"answer {index}", "memory_updates": [f"memory {index}"]},
            memory_enabled=True,
        )

    assert len(session["history"]) == 12
    assert len(session["memory"]) == 20
    assert session["memory"][0] == "memory 5"


def test_agent_chat_job_carries_session_and_react_controls(monkeypatch):
    class NoopThread:
        def __init__(self, *args, **kwargs):
            pass

        def start(self):
            pass

    monkeypatch.setattr(ui_server, "Thread", NoopThread)
    with ui_server.AGENT_LIVE_LOCK:
        ui_server.AGENT_LIVE_JOBS.clear()
    with ui_server.AGENT_CHAT_SESSION_LOCK:
        ui_server.AGENT_CHAT_SESSIONS.clear()

    job = ui_server._start_agent_live_job(
        {
            "query": "Use the manuals to answer this.",
            "backends": ["langgraph_agent"],
            "max_tool_calls": 5,
            "memory_enabled": False,
        },
        surface="chat",
    )

    assert job["session_id"].startswith("agent-session-")
    assert job["max_tool_calls"] == 5
    assert job["memory_enabled"] is False


def test_agent_chat_and_lab_reattach_to_their_own_latest_jobs():
    with ui_server.AGENT_LIVE_LOCK:
        ui_server.AGENT_LIVE_JOBS.clear()
        ui_server.AGENT_LIVE_JOBS.update(
            {
                "lab-old": {"id": "lab-old", "surface": "lab", "status": "completed"},
                "chat-new": {"id": "chat-new", "surface": "chat", "status": "completed"},
            }
        )

    httpd = _serve(UiHandler)
    try:
        with urlopen(f"http://127.0.0.1:{httpd.server_port}/local/agent-runs/current", timeout=5) as response:
            assert loads(response.read())["job"]["id"] == "lab-old"
        with urlopen(f"http://127.0.0.1:{httpd.server_port}/local/agent-chat/current", timeout=5) as response:
            assert loads(response.read())["job"]["id"] == "chat-new"
    finally:
        httpd.shutdown()
        with ui_server.AGENT_LIVE_LOCK:
            ui_server.AGENT_LIVE_JOBS.clear()


def test_agent_lab_reattaches_without_browser_owned_api_stream():
    app_js = (UI_DIR / "app.js").read_text()

    assert "/local/agent-runs/run" in app_js
    assert "/local/agent-runs/current" in app_js
    assert "pollAgentLiveJob" in app_js
    assert "hydrateAgentLiveJob" in app_js
    assert "state.agentLab.controllers" not in app_js
    assert 'setConnectionStatus("UI synchronized")' in app_js


def test_agent_evaluation_matrix_joins_question_rows_to_backend_results(monkeypatch, tmp_path):
    dataset = tmp_path / "agent-cases.jsonl"
    report = tmp_path / "agent-report.json"
    case = {
        "case_id": "dependent-case",
        "query": "Identify the cable, then find its orientation.",
        "retrieval_task": "multi_step_retrieval",
        "source_document_id": "doc-a",
        "expected_evidence": [
            {"chunk_id": "identify", "source_document_id": "doc-a"},
            {"chunk_id": "orientation", "source_document_id": "doc-b"},
        ],
    }
    dataset.write_text(ui_server.json.dumps(case) + "\n", encoding="utf-8")
    report.write_text(
        ui_server.json.dumps(
            {
                "dataset": str(dataset),
                "summary": {"langgraph": {"agent_matrix_passed": 1}},
                "items": [
                    {
                        "case_id": "dependent-case",
                        "langgraph": {"agent_evaluation": {"passed": True}},
                        "llamaindex": {"agent_evaluation": {"passed": False}},
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(ui_server, "MANUALS_ROOT", tmp_path)
    monkeypatch.setattr(ui_server, "AGENT_MATRIX_REPORT", report)

    payload = ui_server._build_agent_matrix()

    assert payload["schema"] == "manuals-rag-agent-evaluation-matrix-v2"
    assert payload["rows"][0]["question"] == case["query"]
    assert payload["rows"][0]["expected_evidence_count"] == 2
    assert payload["rows"][0]["expected_document_count"] == 2
    assert payload["rows"][0]["result"]["langgraph"]["agent_evaluation"]["passed"] is True
    assert payload["layers"] == [
        "tool_selection",
        "candidate_recall",
        "document_retention",
        "hop_dependencies",
        "evidence_sufficiency",
        "grounded_answer",
        "latency_token_cost",
    ]


def test_agent_matrix_get_accepts_structured_dataset_contract(monkeypatch, tmp_path):
    dataset = tmp_path / "agent-cases.jsonl"
    dataset.write_text(
        ui_server.json.dumps({"case_id": "case-1", "query": "Question?"}) + "\n",
        encoding="utf-8",
    )
    dataset_contract = {
        "path": str(dataset),
        "sha256": "a" * 64,
        # This makes str(dataset_contract) exceed common filename limits and
        # reproduces the former Path(str(contract)).exists() failure.
        "ordered_case_keys": ["case-" + ("x" * 512)],
    }
    snapshot = {
        "id": "external-eval-agent-matrix-structured",
        "status": "running",
        "completed_questions": 0,
        "limit": 1,
        "dataset_path": dataset_contract,
        "report_paths": [],
        "updated_at": "2026-10-22T12:00:00Z",
    }
    monkeypatch.setattr(ui_server, "MANUALS_ROOT", tmp_path)
    monkeypatch.setattr(ui_server, "TEST_REPORTS_DIR", tmp_path / "test_reports")
    monkeypatch.setattr(ui_server, "AGENT_MATRIX_JOBS", {})
    monkeypatch.setattr(ui_server, "_external_agent_matrix_run", lambda: snapshot)

    httpd = _serve(UiHandler)
    try:
        with urlopen(
            f"http://127.0.0.1:{httpd.server_port}/local/agent-matrix",
            timeout=5,
        ) as response:
            payload = loads(response.read())
        assert response.status == 200
        assert payload["dataset"] == dataset.name
        assert payload["rows"][0]["case_id"] == "case-1"
        assert payload["active_job"]["dataset_path"] == dataset_contract
    finally:
        httpd.shutdown()


def test_agent_matrix_dataset_path_preserves_legacy_strings():
    legacy = "tests/fixtures/agentic_retrieval_eval_matrix_v1.jsonl"

    assert ui_server._agent_matrix_dataset_path(legacy) == legacy
    assert ui_server._agent_matrix_dataset_path({"path": legacy, "sha256": "a" * 64}) == legacy


def test_agent_evaluation_matrix_omits_heavy_unrendered_artifact_fields(monkeypatch, tmp_path):
    dataset = tmp_path / "agent-cases.jsonl"
    report = tmp_path / "agent-report.json"
    dataset.write_text(
        ui_server.json.dumps({"case_id": "case-1", "query": "Question?"}) + "\n",
        encoding="utf-8",
    )
    report.write_text(
        ui_server.json.dumps(
            {
                "dataset": str(dataset),
                "items": [
                    {
                        "case_id": "case-1",
                        "agent_case_category": "exact_structured_lookup",
                        "expected_evidence_graph": {"category": "exact_structured_lookup", "mode": "single"},
                        "stage_snapshots": {"huge": "unused" * 1000},
                        "baseline": {"results": ["unused"]},
                        "langgraph": {
                            "stage_snapshots": {"huge": "unused" * 1000},
                            "results": ["unused"],
                            "agent_evaluation": {
                                "passed": True,
                                "cells": {"tool_selection": {"status": "pass", "label": "PASS"}},
                            },
                            "answer": {"answer": "Supported answer"},
                            "elapsed_ms": 123,
                            "trace": {"steps": ["retrieve"]},
                        },
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(ui_server, "MANUALS_ROOT", tmp_path)
    monkeypatch.setattr(ui_server, "AGENT_MATRIX_REPORT", report)

    result = ui_server._build_agent_matrix()["rows"][0]["result"]

    assert result["langgraph"]["agent_evaluation"]["cells"]["tool_selection"]["status"] == "pass"
    assert result["langgraph"]["answer"]["answer"] == "Supported answer"
    assert result["langgraph"]["trace"] == {"steps": ["retrieve"]}
    assert "stage_snapshots" not in result
    assert "baseline" not in result
    assert "stage_snapshots" not in result["langgraph"]
    assert "results" not in result["langgraph"]
    row = ui_server._build_agent_matrix()["rows"][0]
    assert row["agent_case_category"] == "exact_structured_lookup"
    assert row["expected_graph_mode"] == "single"


def test_ingestion_ui_supports_multi_upload_filtering_and_step_details():
    app_js = (UI_DIR / "app.js").read_text()
    index_html = (UI_DIR / "index.html").read_text()
    styles_css = (UI_DIR / "styles.css").read_text()

    assert 'id="ingestion-files" type="file"' in index_html
    assert "multiple" in index_html
    assert 'id="ingestion-ingest-selected"' in index_html
    assert 'id="ingestion-filter-document"' in index_html
    assert 'id="ingestion-filter-text"' in index_html
    assert 'id="ingestion-filter-status"' in index_html
    assert 'id="ingestion-step-detail"' in index_html
    assert "uploadIngestionDocuments" in app_js
    assert "ingestSelectedDocuments" in app_js
    assert "data-ingestion-document" in app_js
    assert "data-ingestion-run" in app_js
    assert "data-ingestion-step" in app_js
    assert "renderIngestionStepDetail" in app_js
    assert "detail_json" in app_js
    assert ".ingestion-step-track" in styles_css
    assert ".ingestion-step-detail" in styles_css


def test_ingestion_ui_uses_sse_updates_with_polling_fallback_and_step_following():
    app_js = (UI_DIR / "app.js").read_text()

    assert "function watchIngestionRun(runId)" in app_js
    assert "function applyIngestionSnapshot(snapshot)" in app_js
    assert "new EventSource(`/local/ingestion-runs/" in app_js
    assert 'source.addEventListener("ingestion-update", applySnapshot)' in app_js
    assert "applyIngestionSnapshot(snapshot)" in app_js
    assert "scheduleIngestionPoll(INGESTION_FALLBACK_POLL_MS)" in app_js
    assert "state.ingestion.followProgress = true" in app_js
    assert 'steps.find((step) => step.status === "running" || step.status === "failed")' in app_js
    assert "setInterval(maybePollIngestion, 5000)" not in app_js


def test_ingestion_sse_stream_emits_changed_snapshots_until_terminal(monkeypatch):
    snapshots = iter([
        {"run_id": "run-1", "status": "queued", "steps": []},
        {"run_id": "run-1", "status": "running", "steps": [{"step_key": "parse", "status": "running"}]},
        {"run_id": "run-1", "status": "completed", "steps": [{"step_key": "parse", "status": "completed"}]},
    ])
    latest = {"value": None}

    def snapshot(_handler, _run_id):
        try:
            latest["value"] = next(snapshots)
        except StopIteration:
            pass
        return latest["value"]

    monkeypatch.setattr(UiHandler, "_query_ingestion_run_snapshot", snapshot)
    monkeypatch.setattr(ui_server, "RUN_EVENT_POLL_SECONDS", 0.01)
    monkeypatch.setattr(ui_server, "RUN_EVENT_STREAM_MAX_SECONDS", 1)
    httpd = _serve(UiHandler)
    try:
        with urlopen(f"http://127.0.0.1:{httpd.server_port}/local/ingestion-runs/run-1/subscribe", timeout=5) as response:
            body = response.read().decode("utf-8")
        assert response.headers["Content-Type"] == "text/event-stream; charset=utf-8"
        assert "event: snapshot" in body
        assert body.count("event: ingestion-update") == 2
        assert '"status":"running"' in body
        assert '"status":"completed"' in body
    finally:
        httpd.shutdown()


def test_ingestion_snapshots_include_recorded_document_version_identity():
    snapshot_sql = " ".join(
        str(value) for value in UiHandler._query_ingestion_run_snapshot.__code__.co_consts
    )
    recent_sql = " ".join(str(value) for value in UiHandler._local_ingestion_runs.__code__.co_consts)

    assert "ir.document_version_id" in snapshot_sql
    assert "ir.document_version_id" in recent_sql


def test_question_matrix_loads_active_bank_and_latest_results(monkeypatch, tmp_path):
    reports = tmp_path / "test_reports"
    reports.mkdir()
    dataset_path = reports / "dataset.jsonl"
    old_dataset_path = reports / "old_dataset.jsonl"
    result_path = reports / "retrieval_eval_results_20260827_120000.jsonl"
    manifest_path = reports / "retrieval_accuracy_question_bank_manifest.json"
    case = {
        "case_id": "case-1",
        "query": "How should the trigger signal error be corrected?",
        "source_filename": "manual.pdf",
    }
    old_dataset_path.write_text('{"case_id":"old","query":"old"}\n', encoding="utf-8")
    dataset_path.write_text(f"{ui_server.json.dumps(case)}\n", encoding="utf-8")
    result_path.write_text(
        ui_server.json.dumps(
            {
                "case": case,
                "evaluation": {
                    "passed": True,
                    "rank": 1,
                    "metadata_document_selection": {"attempted": True, "passed": True, "rank": 1},
                },
                "answer_evaluation": {
                    "passed": False,
                    "failure_reasons": ["expected_terms_missing"],
                    "expected_document_used": True,
                    "missing_document_ids": [],
                    "citation_fidelity": {"checked": True, "passed": True, "checked_quote_count": 0},
                    "term_check": {"passed": False},
                },
                "answer": {
                    "answer": "Reset the trigger signal error.",
                    "warnings": [],
                },
                "query_debug_result": {
                    "answer": {"answer": "Reset the trigger signal error."},
                    "completed_steps": ["generate_answer"],
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (reports / "retrieval_eval_summary_20260827_120000.json").write_text(
        ui_server.json.dumps({"total_queries": 1}),
        encoding="utf-8",
    )
    manifest_path.write_text(
        ui_server.json.dumps(
            {
                "question_bank": {
                    "total_questions": 1,
                    "single_step_questions": 1,
                    "multi_step_questions": 0,
                    "datasets": [
                        {"path": "test_reports/old_dataset.jsonl", "status": "exploratory", "total_questions": 1},
                        {
                            "path": "test_reports/dataset.jsonl",
                            "status": "exploratory",
                            "total_questions": 1,
                            "supersedes": "test_reports/old_dataset.jsonl",
                        },
                        {"path": "test_reports/diagnostic.jsonl", "status": "diagnostic_only_not_promoted", "total_questions": 1},
                    ],
                    "run_exclusions": [],
                }
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(ui_server, "MANUALS_ROOT", tmp_path)
    monkeypatch.setattr(ui_server, "TEST_REPORTS_DIR", reports)

    payload = ui_server._build_question_matrix()

    assert payload["official_total_questions"] == 1
    assert payload["loaded_questions"] == 1
    assert payload["rows"][0]["dataset"] == "test_reports/dataset.jsonl"
    assert payload["rows"][0]["question_type"]["label"] == "Single"
    assert payload["rows"][0]["cells"]["metadata"]["status"] == "pass"
    assert payload["rows"][0]["cells"]["retrieval"]["status"] == "pass"
    assert payload["rows"][0]["cells"]["citations"]["status"] == "pass"
    assert payload["rows"][0]["cells"]["terms"]["status"] == "fail"
    assert payload["rows"][0]["cells"]["answer"]["status"] == "fail"
    assert payload["rows"][0]["latest_result"]["answer"]["answer"] == "Reset the trigger signal error."
    assert payload["rows"][0]["latest_result"]["query_debug_result"]["answer"]["answer"] == "Reset the trigger signal error."


def test_pipeline_component_suite_rolls_up_matrix_stages_and_keeps_stage_timings_scoped(monkeypatch):
    rows = [{
        "latest_result": {
            "run_id": "matrix-test",
            "evaluation": {"passed": True},
            "answer_evaluation": {"passed": True},
            "query_debug_result": {
                "step_timings_ms": {
                    "run_dense_search": 10,
                    "run_sparse_search": 20,
                },
            },
        },
        "cells": {
            "dense": {"status": "pass", "detail": "rank 1"},
            "sparse": {"status": "pass", "detail": "rank 1"},
            "special": {"status": "pass"},
            "fuse": {"status": "pass"},
            "retrieval": {"status": "pass"},
        },
    }]
    monkeypatch.setattr(ui_server, "_build_question_matrix", lambda corpus_id=None, preferred_result_path=None: {
        "rows": rows,
        "active_job": None,
        "current_run": {"run_id": "matrix-test"},
    })
    monkeypatch.setattr(ui_server, "_corpus_readiness_reports", lambda corpus_id=None: [
        {"id": "active-corpus-preflight", "label": "Preflight", "status": "completed"},
        {"id": "current-content-audit", "label": "Content audit", "status": "completed"},
    ])

    payload = ui_server._build_pipeline_component_suite("corpus-test")

    assert payload["schema"] == "manuals-rag-pipeline-component-suite-v1"
    assert payload["corpus_id"] == "corpus-test"
    retrieval = next(item for item in payload["components"] if item["id"] == "candidate_retrieval")
    stages = {stage["key"]: stage for stage in retrieval["summary"]["stages"]}
    assert retrieval["status"] == "pass"
    assert stages["dense"]["mean_duration_ms"] == 10
    assert stages["sparse"]["mean_duration_ms"] == 20
    ingestion = next(item for item in payload["components"] if item["id"] == "ingestion_admission")
    assert ingestion["status"] == "pass"
    assert payload["end_to_end"]["end_to_end"] == {
        "pass": 1,
        "fail": 0,
        "blank": 0,
        "checks": 1,
        "scored": 1,
        "score": 1.0,
    }


def test_pipeline_component_suite_can_select_all_failed_or_one_question(monkeypatch):
    rows = [
        {
            "key": "dataset.jsonl::case-pass",
            "question_number": 1,
            "dataset": "dataset.jsonl",
            "case": {"question": "How do I reset the profiler?"},
            "latest_result": {"run_id": "matrix-test"},
            "cells": {"dense": {"status": "pass"}, "retrieval": {"status": "pass"}},
        },
        {
            "key": "dataset.jsonl::case-fail",
            "question_number": 2,
            "dataset": "dataset.jsonl",
            "case": {"question": "What is the maximum scan rate?"},
            "latest_result": {"run_id": "matrix-test"},
            "cells": {"dense": {"status": "fail"}, "retrieval": {"status": "fail"}},
        },
    ]
    monkeypatch.setattr(ui_server, "_pipeline_component_suite_result_path", lambda corpus_id=None: None)
    monkeypatch.setattr(ui_server, "_build_question_matrix", lambda corpus_id=None, preferred_result_path=None: {
        "rows": rows,
        "active_job": None,
        "current_run": {"run_id": "matrix-test"},
    })
    monkeypatch.setattr(ui_server, "_corpus_readiness_reports", lambda corpus_id=None: [])

    all_payload = ui_server._build_pipeline_component_suite("corpus-test")
    failed_payload = ui_server._build_pipeline_component_suite("corpus-test", question_selection="failed")
    one_payload = ui_server._build_pipeline_component_suite("corpus-test", question_selection=rows[1]["key"])

    assert all_payload["question_selection"] == "all"
    assert all_payload["question_count"] == 2
    assert all_payload["total_question_count"] == 2
    assert all_payload["failed_question_count"] == 1
    assert failed_payload["question_selection"] == "failed"
    assert failed_payload["question_count"] == 1
    assert failed_payload["selected_question"] is None
    retrieval = next(item for item in failed_payload["components"] if item["id"] == "candidate_retrieval")
    assert retrieval["summary"]["fail"] == 2
    assert one_payload["question_selection"] == rows[1]["key"]
    assert one_payload["selected_question"]["question_number"] == 2
    assert one_payload["question_count"] == 1


def test_pipeline_component_definitions_cover_each_component_contract():
    definitions = {item["id"]: item for item in ui_server.PIPELINE_COMPONENT_DEFINITIONS}
    expected = {
        "ingestion_admission": ("full", (), ("active-corpus-preflight", "current-content-audit")),
        "metadata_scope": ("column", ("metadata",), ("live-metadata-index",)),
        "query_understanding": ("column", ("query_classify", "filters"), ()),
        "candidate_retrieval": ("column", ("dense", "sparse", "special", "fuse", "retrieval"), ()),
        "rerank_evidence": ("column", ("rerank", "assemble", "relevance"), ()),
        "answer_grounding": ("column", ("summaries", "generation", "answer_docs", "citations", "terms", "answer"), ()),
    }

    assert set(definitions) == set(expected)
    assert len(definitions) == len(ui_server.PIPELINE_COMPONENT_DEFINITIONS)
    seen_stage_keys = []
    for component_id, (run_mode, stage_keys, evidence_ids) in expected.items():
        definition = definitions[component_id]
        assert definition["label"]
        assert definition["description"]
        assert definition["run_mode"] == run_mode
        assert tuple(definition["stage_keys"]) == stage_keys
        assert tuple(definition["evidence_ids"]) == evidence_ids
        assert bool(stage_keys or evidence_ids)
        assert set(stage_keys).issubset(set(ui_server.MATRIX_STAGE_KEYS))
        seen_stage_keys.extend(stage_keys)

    assert len(seen_stage_keys) == len(set(seen_stage_keys))
    assert set(seen_stage_keys) == set(ui_server.MATRIX_STAGE_KEYS)


def test_pipeline_component_stage_stats_score_all_matrix_backed_components():
    stage_keys = tuple(
        key
        for definition in ui_server.PIPELINE_COMPONENT_DEFINITIONS
        for key in definition["stage_keys"]
    )
    timings = {
        step: float(index + 1)
        for index, (step, matrix_key) in enumerate(ui_server.DEBUG_STEP_TO_MATRIX_KEY.items())
        if matrix_key in stage_keys
    }
    row = {
        "cells": {key: {"status": "pass", "detail": f"{key} ok"} for key in stage_keys},
        "latest_result": {"query_debug_result": {"step_timings_ms": timings}},
    }

    for definition in ui_server.PIPELINE_COMPONENT_DEFINITIONS:
        if not definition["stage_keys"]:
            continue
        summary = ui_server._pipeline_component_stage_stats([row], definition["stage_keys"])
        assert [stage["key"] for stage in summary["stages"]] == list(definition["stage_keys"])
        assert summary["pass"] == len(definition["stage_keys"])
        assert summary["fail"] == 0
        assert summary["blank"] == 0
        assert summary["score"] == 1
        timed_stage_keys = {
            matrix_key for matrix_key in ui_server.DEBUG_STEP_TO_MATRIX_KEY.values()
            if matrix_key in definition["stage_keys"]
        }
        for stage in summary["stages"]:
            if stage["key"] in timed_stage_keys:
                assert stage["mean_duration_ms"] is not None
            else:
                assert stage["mean_duration_ms"] is None


def test_pipeline_component_stage_stats_distinguish_fail_blank_and_bad_timings():
    rows = [
        {
            "cells": {
                "dense": {"status": "pass", "detail": "dense retained"},
                "sparse": {"status": "fail", "detail": "sparse lost the chunk"},
                "special": {"status": "blank"},
            },
            "latest_result": {
                "query_debug_result": {
                    "step_timings_ms": {"run_dense_search": 10, "run_sparse_search": "bad"},
                },
            },
        },
        {
            "cells": {
                "dense": {"final_status": "fail", "detail": "dense document-only"},
                "sparse": {"status": "pass", "detail": "sparse retained"},
            },
            "latest_result": {
                "query_debug_result": {
                    "step_timings_ms": {"run_dense_search": 30},
                },
            },
        },
    ]

    summary = ui_server._pipeline_component_stage_stats(rows, ("dense", "sparse", "special"))
    stages = {stage["key"]: stage for stage in summary["stages"]}

    assert summary["pass"] == 2
    assert summary["fail"] == 2
    assert summary["blank"] == 2
    assert summary["score"] == 0.5
    assert stages["dense"]["mean_duration_ms"] == 20
    assert stages["sparse"]["mean_duration_ms"] is None
    assert stages["sparse"]["failure_examples"] == ["sparse lost the chunk"]
    assert stages["special"]["score"] is None


def test_pipeline_component_evidence_scores_pass_fail_and_unavailable_separately():
    evidence = ui_server._pipeline_component_evidence(
        ("preflight", "metadata", "unavailable", "unknown"),
        [
            {"id": "preflight", "status": "completed", "detail": "ready"},
            {"id": "metadata", "status": "blocked", "detail": "metadata stale"},
            {"id": "unavailable", "status": "unavailable", "detail": "not collected"},
        ],
    )

    assert evidence["checks"] == 3
    assert evidence["pass"] == 1
    assert evidence["fail"] == 1
    assert evidence["blank"] == 1
    assert evidence["scored"] == 2
    assert evidence["score"] == 0.5
    assert [report["id"] for report in evidence["reports"]] == ["preflight", "metadata", "unavailable"]


def test_pipeline_component_suite_rollup_exposes_all_components_and_failure_scope(monkeypatch):
    rows = [{
        "latest_result": {"run_id": "component-run"},
        "cells": {
            "dense": {"status": "fail", "detail": "dense document-only"},
            "sparse": {"status": "pass", "detail": "sparse ok"},
            "special": {"status": "pass", "detail": "special ok"},
            "fuse": {"status": "pass", "detail": "fuse ok"},
            "retrieval": {"status": "fail", "detail": "retrieval missing chunk"},
            "rerank": {"status": "pass", "detail": "rerank ok"},
            "assemble": {"status": "pass", "detail": "assemble ok"},
            "relevance": {"status": "pass", "detail": "relevance ok"},
            "answer_docs": {"status": "pass", "detail": "answer docs ok"},
            "citations": {"status": "fail", "detail": "citation missing"},
            "terms": {"status": "pass", "detail": "terms ok"},
            "answer": {"status": "fail", "detail": "answer not grounded"},
        },
    }]
    monkeypatch.setattr(ui_server, "_build_question_matrix", lambda corpus_id=None, preferred_result_path=None: {
        "rows": rows,
        "active_job": None,
        "current_run": {"run_id": "component-run"},
    })
    monkeypatch.setattr(ui_server, "_corpus_readiness_reports", lambda corpus_id=None: [
        {"id": "active-corpus-preflight", "status": "completed", "detail": "ready"},
        {"id": "current-content-audit", "status": "completed", "detail": "audited"},
        {"id": "live-metadata-index", "status": "completed", "detail": "indexed"},
    ])
    monkeypatch.setattr(ui_server, "PIPELINE_COMPONENT_SUITE_JOBS", {})
    monkeypatch.setattr(ui_server, "PIPELINE_COMPONENT_SUITE_JOBS_LOADED", True)

    payload = ui_server._build_pipeline_component_suite("corpus-test")
    components = {component["id"]: component for component in payload["components"]}

    assert set(components) == {
        "ingestion_admission",
        "metadata_scope",
        "query_understanding",
        "candidate_retrieval",
        "rerank_evidence",
        "answer_grounding",
    }
    assert components["ingestion_admission"]["status"] == "pass"
    assert components["metadata_scope"]["status"] == "pass"
    assert components["metadata_scope"]["source"] == "question_matrix+readiness_evidence"
    assert components["metadata_scope"]["summary"]["readiness"]["score"] == 1
    assert components["candidate_retrieval"]["status"] == "fail"
    assert components["candidate_retrieval"]["issues"] == ["dense document-only", "retrieval missing chunk"]
    assert components["answer_grounding"]["status"] == "fail"
    assert components["answer_grounding"]["issues"] == ["citation missing", "answer not grounded"]


def test_pipeline_component_suite_dataset_validation_rejects_invalid_scope(monkeypatch, tmp_path):
    reports = tmp_path / "test_reports"
    reports.mkdir()
    dataset_path = reports / "questions.jsonl"
    dataset_path.write_text('{"case_id":"case-1","query":"q"}\n', encoding="utf-8")
    monkeypatch.setattr(ui_server, "MANUALS_ROOT", tmp_path)
    monkeypatch.setattr(ui_server, "TEST_REPORTS_DIR", reports)

    with pytest.raises(ValueError, match="invalid corpus_id"):
        ui_server._pipeline_component_suite_datasets({"corpus_id": "bad/corpus"})
    with pytest.raises(ValueError, match="dataset_path must be an existing file"):
        ui_server._pipeline_component_suite_datasets({"dataset_path": "../outside.jsonl"})

    corpus_id, datasets = ui_server._pipeline_component_suite_datasets({
        "corpus_id": "corpus-test",
        "dataset_path": "test_reports/questions.jsonl",
    })
    assert corpus_id == "corpus-test"
    assert datasets == [{
        "path": "test_reports/questions.jsonl",
        "total_questions": 1,
        "corpus_id": "corpus-test",
    }]


def test_pipeline_component_suite_rejects_duplicate_active_jobs(monkeypatch, tmp_path):
    reports = tmp_path / "test_reports"
    reports.mkdir()
    monkeypatch.setattr(ui_server, "MANUALS_ROOT", tmp_path)
    monkeypatch.setattr(ui_server, "TEST_REPORTS_DIR", reports)
    monkeypatch.setattr(ui_server, "_pipeline_component_suite_datasets", lambda payload: (
        "corpus-test",
        [{"path": "questions.jsonl", "total_questions": 1, "corpus_id": "corpus-test"}],
    ))
    monkeypatch.setattr(ui_server, "Thread", lambda target, args, daemon: type("DeferredThread", (), {"start": lambda self: None})())
    monkeypatch.setattr(ui_server, "PIPELINE_COMPONENT_SUITE_JOBS", {})
    monkeypatch.setattr(ui_server, "PIPELINE_COMPONENT_SUITE_JOBS_LOADED", True)

    first = ui_server._start_pipeline_component_suite_job({"corpus_id": "corpus-test"})
    assert first["status"] == "queued"
    with pytest.raises(ValueError, match="already running"):
        ui_server._start_pipeline_component_suite_job({"corpus_id": "corpus-test"})


def test_pipeline_component_suite_runner_persists_success_and_failure_terminal_events(monkeypatch, tmp_path):
    reports = tmp_path / "test_reports"
    reports.mkdir()
    dataset_path = tmp_path / "questions.jsonl"
    dataset_path.write_text('{"case_id":"case-1","query":"q"}\n', encoding="utf-8")
    monkeypatch.setattr(ui_server, "MANUALS_ROOT", tmp_path)
    monkeypatch.setattr(ui_server, "TEST_REPORTS_DIR", reports)
    monkeypatch.setattr(ui_server, "PIPELINE_COMPONENT_SUITE_JOBS", {})
    monkeypatch.setattr(ui_server, "PIPELINE_COMPONENT_SUITE_JOBS_LOADED", True)

    def add_job(job_id):
        ui_server.PIPELINE_COMPONENT_SUITE_JOBS[job_id] = {
            "id": job_id,
            "status": "queued",
            "corpus_id": "corpus-test",
            "events": [],
            "completed_questions": 0,
            "total_questions": 1,
            "completed_datasets": 0,
        }

    add_job("pipeline-suite-success")
    monkeypatch.setattr(ui_server, "_run_answer_matrix_dataset", lambda *args: None)
    ui_server._run_pipeline_component_suite_job("pipeline-suite-success", [{"path": "questions.jsonl", "total_questions": 1}])
    success = ui_server.PIPELINE_COMPONENT_SUITE_JOBS["pipeline-suite-success"]
    assert success["status"] == "completed"
    assert success["returncode"] == 0
    assert success["events"][-1]["event"] == "job_completed"

    add_job("pipeline-suite-failure")
    monkeypatch.setattr(ui_server, "_run_answer_matrix_dataset", lambda *args: (_ for _ in ()).throw(RuntimeError("stream ended")))
    ui_server._run_pipeline_component_suite_job("pipeline-suite-failure", [{"path": "questions.jsonl", "total_questions": 1}])
    failure = ui_server.PIPELINE_COMPONENT_SUITE_JOBS["pipeline-suite-failure"]
    assert failure["status"] == "failed"
    assert failure["returncode"] == 1
    assert "stream ended" in failure["error"]
    assert failure["events"][-1]["event"] == "job_failed"


def test_question_matrix_artifact_integrity_requires_ordered_complete_results():
    expected_cases = [
        {"case_id": "case-1", "query": "first"},
        {"case_id": "case-2", "query": "second"},
    ]
    valid_results = [{"case": case, "evaluation": {"passed": True}} for case in expected_cases]

    ui_server._validate_completed_question_matrix_artifact(valid_results, expected_cases, "questions.jsonl")

    with pytest.raises(RuntimeError, match="1 results for 2 questions"):
        ui_server._validate_completed_question_matrix_artifact(valid_results[:1], expected_cases, "questions.jsonl")
    with pytest.raises(RuntimeError, match="out of order or mismatched"):
        ui_server._validate_completed_question_matrix_artifact(valid_results[::-1], expected_cases, "questions.jsonl")
    with pytest.raises(RuntimeError, match="has no case record"):
        ui_server._validate_completed_question_matrix_artifact([{} , valid_results[1]], expected_cases, "questions.jsonl")


def test_query_debug_stream_records_incomplete_terminal_event(monkeypatch):
    class IncompleteResponse:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def __iter__(self):
            yield b'{"event":"run_started"}\n'

    monkeypatch.setattr(ui_server, "urlopen", lambda request, timeout: IncompleteResponse())
    ui_server.MATRIX_JOBS.clear()
    ui_server.MATRIX_JOBS["matrix-incomplete"] = {
        "id": "matrix-incomplete",
        "status": "running",
        "events": [],
        "live_cells": {},
    }

    with pytest.raises(RuntimeError, match="ended without run_completed"):
        ui_server._run_query_debug_stream(
            "matrix-incomplete",
            "case-1",
            1,
            "What is the answer?",
            eval_case={},
        )

    event = ui_server.MATRIX_JOBS["matrix-incomplete"]["events"][-1]
    assert event["event"] == "query_stream_incomplete"
    assert event["case_id"] == "case-1"
    assert any(event["event"] == "query_stream_retry" for event in ui_server.MATRIX_JOBS["matrix-incomplete"]["events"])
    ui_server.MATRIX_JOBS.clear()


def test_query_debug_stream_retries_transient_eof_then_completes(monkeypatch):
    responses = [
        [
            {"event": "run_started"},
        ],
        [
            {"event": "run_completed", "result": {"answer": {"text": "24 VDC"}}},
        ],
    ]
    calls = []

    class FakeResponse:
        def __init__(self, events):
            self.events = events

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def __iter__(self):
            for event in self.events:
                yield (ui_server.json.dumps(event) + "\n").encode("utf-8")

    def fake_urlopen(request, timeout):
        calls.append((request, timeout))
        return FakeResponse(responses.pop(0))

    monkeypatch.setattr(ui_server, "urlopen", fake_urlopen)
    ui_server.MATRIX_JOBS.clear()
    ui_server.MATRIX_JOBS["matrix-retry"] = {
        "id": "matrix-retry",
        "status": "running",
        "events": [],
        "live_cells": {},
    }

    debug_result, evaluation = ui_server._run_query_debug_stream(
        "matrix-retry",
        "case-1",
        1,
        "What voltage does MODEL-1 use?",
        eval_case={},
    )

    assert evaluation is None
    assert debug_result["answer"]["text"] == "24 VDC"
    assert len(calls) == 2
    events = ui_server.MATRIX_JOBS["matrix-retry"]["events"]
    retry = next(event for event in events if event["event"] == "query_stream_retry")
    assert retry["attempt"] == 2
    assert retry["previous_attempt"] == 1
    assert any(event["event"] == "query_stream_completed" for event in events)
    ui_server.MATRIX_JOBS.clear()


def test_query_debug_stream_does_not_retry_upstream_run_failure(monkeypatch):
    class FailedResponse:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def __iter__(self):
            yield b'{"event":"run_failed","error":"upstream rejected query"}\n'

    calls = []
    monkeypatch.setattr(ui_server, "urlopen", lambda request, timeout: calls.append(request) or FailedResponse())
    ui_server.MATRIX_JOBS.clear()
    ui_server.MATRIX_JOBS["matrix-no-retry"] = {
        "id": "matrix-no-retry",
        "status": "running",
        "events": [],
        "live_cells": {},
    }

    with pytest.raises(RuntimeError, match="upstream rejected query"):
        ui_server._run_query_debug_stream(
            "matrix-no-retry",
            "case-1",
            1,
            "What is the answer?",
            eval_case={},
        )

    assert len(calls) == 1
    assert not any(event["event"] == "query_stream_retry" for event in ui_server.MATRIX_JOBS["matrix-no-retry"]["events"])
    ui_server.MATRIX_JOBS.clear()


def test_pipeline_component_suite_stop_persists_cancellation_request(monkeypatch, tmp_path):
    reports = tmp_path / "test_reports"
    reports.mkdir()
    monkeypatch.setattr(ui_server, "TEST_REPORTS_DIR", reports)
    monkeypatch.setattr(ui_server, "PIPELINE_COMPONENT_SUITE_JOBS", {
        "pipeline-suite-stop": {
            "id": "pipeline-suite-stop",
            "status": "running",
            "cancel_requested": False,
            "events": [],
        },
    })
    monkeypatch.setattr(ui_server, "PIPELINE_COMPONENT_SUITE_JOBS_LOADED", True)

    job = ui_server._stop_pipeline_component_suite_job("pipeline-suite-stop")

    assert job["status"] == "stopping"
    assert job["cancel_requested"] is True
    assert job["events"][-1]["event"] == "stop_requested"


def test_pipeline_component_suite_route_returns_corpus_scoped_payload(monkeypatch):
    expected = {
        "schema": "manuals-rag-pipeline-component-suite-v1",
        "corpus_id": "corpus-test",
        "components": [{"id": "candidate_retrieval", "status": "fail"}],
    }
    monkeypatch.setattr(ui_server, "_build_pipeline_component_suite", lambda corpus_id=None: expected)
    httpd = _serve(UiHandler)
    try:
        with urlopen(
            f"http://127.0.0.1:{httpd.server_port}/local/pipeline-component-suite?corpus_id=corpus-test",
            timeout=5,
        ) as response:
            payload = loads(response.read())
        assert payload == expected
    finally:
        httpd.shutdown()


def test_run_event_stream_rejects_capacity_exhaustion_with_retryable_503(monkeypatch):
    class ExhaustedSlots:
        def acquire(self, blocking=False):
            assert blocking is False
            return False

        def release(self):
            pytest.fail("an unacquired stream slot must not be released")

    handler = object.__new__(UiHandler)
    rejected = []
    handler._send_json_error = lambda status, detail, **_kwargs: rejected.append((status, detail))
    monkeypatch.setattr(ui_server, "RUN_EVENT_STREAM_SLOTS", ExhaustedSlots())

    handler._local_run_event_stream("run-1", after=0, limit=10)

    assert rejected == [(503, "Too many live event streams; retry shortly.")]


def test_pipeline_component_suite_job_is_independent_from_full_matrix_job(monkeypatch, tmp_path):
    reports = tmp_path / "test_reports"
    reports.mkdir()
    monkeypatch.setattr(ui_server, "MANUALS_ROOT", tmp_path)
    monkeypatch.setattr(ui_server, "TEST_REPORTS_DIR", reports)
    monkeypatch.setattr(ui_server, "_pipeline_component_suite_datasets", lambda payload: (
        "corpus-test",
        [{"path": "questions.jsonl", "total_questions": 1, "corpus_id": "corpus-test"}],
    ))
    monkeypatch.setattr(ui_server, "_run_pipeline_component_suite_job", lambda job_id, datasets: None)

    class NoopThread:
        def __init__(self, target, args=(), daemon=False):
            self.target = target
            self.args = args

        def start(self):
            return None

    monkeypatch.setattr(ui_server, "Thread", NoopThread)
    monkeypatch.setattr(ui_server, "PIPELINE_COMPONENT_SUITE_JOBS", {})
    monkeypatch.setattr(ui_server, "PIPELINE_COMPONENT_SUITE_JOBS_LOADED", True)
    monkeypatch.setattr(ui_server, "MATRIX_JOBS", {"matrix-active": {"status": "running"}})

    job = ui_server._start_pipeline_component_suite_job({"corpus_id": "corpus-test"})

    assert job["id"].startswith("pipeline-suite-")
    assert job["agent_controller"] is False
    assert job["evaluation_engine"] == "debug_pipeline"
    assert job["response_mode"] == "answer_with_citations"
    assert "matrix-active" in ui_server.MATRIX_JOBS


def test_pipeline_component_suite_payload_exposes_component_and_matrix_activity_separately(monkeypatch):
    monkeypatch.setattr(ui_server, "_build_question_matrix", lambda corpus_id=None, preferred_result_path=None: {
        "rows": [],
        "active_job": {"id": "matrix-active", "status": "running", "corpus_id": "corpus-test"},
        "current_run": None,
    })
    monkeypatch.setattr(ui_server, "_corpus_readiness_reports", lambda corpus_id=None: [])
    monkeypatch.setattr(ui_server, "PIPELINE_COMPONENT_SUITE_JOBS", {
        "pipeline-suite-active": {"id": "pipeline-suite-active", "status": "running", "corpus_id": "corpus-test", "events": []},
    })
    monkeypatch.setattr(ui_server, "PIPELINE_COMPONENT_SUITE_JOBS_LOADED", True)

    payload = ui_server._build_pipeline_component_suite("corpus-test")

    assert payload["active_component_job"]["id"] == "pipeline-suite-active"
    assert payload["matrix_active_job"]["id"] == "matrix-active"


def test_pipeline_component_suite_prefers_its_own_result_artifact(monkeypatch, tmp_path):
    reports = tmp_path / "test_reports"
    reports.mkdir()
    component_result = reports / "retrieval_eval_results_component.jsonl"
    component_result.write_text("{}\n", encoding="utf-8")
    monkeypatch.setattr(ui_server, "MANUALS_ROOT", tmp_path)
    monkeypatch.setattr(ui_server, "TEST_REPORTS_DIR", reports)
    monkeypatch.setattr(ui_server, "PIPELINE_COMPONENT_SUITE_JOBS", {
        "pipeline-suite-component": {
            "id": "pipeline-suite-component",
            "status": "completed",
            "corpus_id": "corpus-test",
            "results_path": "test_reports/retrieval_eval_results_component.jsonl",
            "updated_at": "2026-10-28T13:14:04Z",
            "events": [],
        },
    })
    monkeypatch.setattr(ui_server, "PIPELINE_COMPONENT_SUITE_JOBS_LOADED", True)
    observed = {}

    def build_matrix(corpus_id=None, preferred_result_path=None):
        observed["corpus_id"] = corpus_id
        observed["preferred_result_path"] = preferred_result_path
        return {"rows": [], "active_job": None, "current_run": None}

    monkeypatch.setattr(ui_server, "_build_question_matrix", build_matrix)
    monkeypatch.setattr(ui_server, "_corpus_readiness_reports", lambda corpus_id=None: [])

    ui_server._build_pipeline_component_suite("corpus-test")

    assert observed["corpus_id"] == "corpus-test"
    assert observed["preferred_result_path"] == component_result


def test_unavailable_component_evidence_is_unscored_not_zero(monkeypatch):
    evidence = ui_server._pipeline_component_evidence(
        ("active-corpus-preflight", "current-content-audit"),
        [
            {"id": "active-corpus-preflight", "status": "unavailable"},
            {"id": "current-content-audit", "status": "unavailable"},
        ],
    )

    assert evidence["checks"] == 2
    assert evidence["scored"] == 0
    assert evidence["blank"] == 2
    assert evidence["score"] is None


def test_pipeline_stage_scoring_uses_full_manifest_not_preview_window():
    cells = ui_server._build_row_cells(
        {
            "case": {
                "source_document_id": "doc-expected",
                "source_chunk_id": "chunk-expected",
                "page_from": 7,
                "page_to": 7,
            },
            "query_debug_result": {
                "completed_steps": ["run_dense_search"],
                "stages": [
                    {
                        "name": "run_dense_search",
                        "candidate_count": 7,
                        "candidate_manifest": [
                            {
                                "rank": 1,
                                "chunk_id": "chunk-broad",
                                "source_document_id": "doc-expected",
                                "pages": [2],
                            },
                            *[
                                {
                                    "rank": rank,
                                    "chunk_id": f"chunk-{rank}",
                                    "source_document_id": "doc-expected",
                                    "pages": [rank],
                                }
                                for rank in range(2, 7)
                            ],
                            {
                                "rank": 7,
                                "chunk_id": "chunk-expected",
                                "source_document_id": "doc-expected",
                                "pages": [7],
                            },
                        ],
                        "preview_samples": [
                            {
                                "chunk_id": "chunk-broad",
                                "source_document_id": "doc-expected",
                                "pages": [2],
                            }
                        ],
                        "samples": [
                            {
                                "chunk_id": "chunk-broad",
                                "source_document_id": "doc-expected",
                                "pages": [2],
                            }
                        ],
                    }
                ],
            },
            "evaluation": {},
        }
    )

    assert cells["dense"]["status"] == "pass"
    assert "candidate pool recall@40" in cells["dense"]["detail"]


def test_react_controller_evidence_merges_short_quote_with_rich_duplicate():
    chunk_id = "chunk-min-match"
    result = {
        "retrieval_trace": {
            "verification_facets": [{
                "required": True,
                "status": "confirmed",
                "evidence": [{
                    "chunk_id": chunk_id,
                    "document_id": "doc-1",
                    "quote": "When lowered too much, errors increase.",
                    "pages": [138],
                }],
            }],
        },
        "related_evidence": [{
            "chunk_id": chunk_id,
            "source_document_id": "doc-1",
            "document_version_id": "version-1",
            "pages": [138],
            "content_excerpt": "Full source row: When the value is lowered too much, the number of erroneous detections increases.",
        }],
    }

    evidence = ui_server._react_controller_evidence(result)

    assert len(evidence) == 1
    assert evidence[0]["document_version_id"] == "version-1"
    assert evidence[0]["content"].startswith("Full source row:")


def test_pipeline_stage_stats_keep_preview_metric_distinct_from_manifest_recall():
    case = {
        "source_document_id": "doc-expected",
        "source_chunk_id": "chunk-expected",
        "page_from": 7,
        "page_to": 7,
    }
    stage = {
        "name": "run_dense_search",
        "candidate_manifest": [
            {
                "rank": 4,
                "chunk_id": "chunk-expected",
                "source_document_id": "doc-expected",
                "pages": [7],
            }
        ],
        "preview_samples": [
            {"chunk_id": "chunk-other", "source_document_id": "doc-expected", "pages": [2]}
        ],
    }
    stats = ui_server._pipeline_component_stage_stats(
        [
            {
                "case": case,
                "cells": {"dense": {"status": "pass"}},
                "latest_result": {"query_debug_result": {"stages": [stage]}},
            }
        ],
        ("dense",),
    )

    assert stats["score"] == 1.0
    assert stats["stages"][0]["score"] == 1.0
    assert stats["stages"][0]["preview_score"] == 0.0
    assert stats["stages"][0]["recall_k"] == 40


def test_readiness_summary_reports_total_available_and_unscored_counts():
    evidence = ui_server._pipeline_component_evidence(
        ("active-corpus-preflight", "current-content-audit"),
        [
            {"id": "active-corpus-preflight", "status": "passed"},
            {"id": "current-content-audit", "status": "unavailable"},
        ],
    )

    assert evidence["checks"] == 2
    assert evidence["total"] == 2
    assert evidence["available"] == 1
    assert evidence["scored"] == 1
    assert evidence["unscored"] == 1
    assert evidence["blank"] == 1
    assert evidence["score"] == 1.0


def test_live_ingestion_evidence_scores_selected_corpus_and_metadata():
    reports = ui_server._live_ingestion_evidence_from_status(
        {
            "recent_documents": [
                {
                    "corpus_id": "corpus-test",
                    "ingest_status": "indexed",
                    "page_count": 12,
                    "chunk_count": 34,
                }
            ],
            "recent_runs": [
                {
                    "run_id": "run-test",
                    "corpus_id": "corpus-test",
                    "status": "completed",
                    "updated_at": "2026-10-28T14:00:00Z",
                    "steps": [
                        {"step_key": "metadata", "status": "completed"},
                        {"step_key": "index_metadata", "status": "completed"},
                    ],
                }
            ],
        },
        "corpus-test",
    )

    reports_by_id = {item["id"]: item for item in reports}
    assert {item["status"] for item in reports} == {"completed"}
    assert reports_by_id["active-corpus-preflight"]["authoritative"] is True
    assert reports_by_id["current-content-audit"]["detail"].startswith("1/1 indexed document")
    assert reports_by_id["live-metadata-index"]["status"] == "completed"


def test_question_matrix_active_job_is_scoped_to_selected_corpus():
    job = {"id": "matrix-a", "corpus_id": "corpus-a", "status": "running"}

    assert ui_server._scope_question_matrix_job(job, "corpus-a") == job
    assert ui_server._scope_question_matrix_job(job, "corpus-b") is None
    assert ui_server._scope_question_matrix_job(job, None) == job


def test_corpus_matrix_load_uses_newest_complete_manifest_only(tmp_path, monkeypatch):
    reports = tmp_path / "test_reports"
    reports.mkdir()
    old_result = reports / "retrieval_eval_results_old.jsonl"
    new_result = reports / "retrieval_eval_results_new.jsonl"
    old_result.write_text("{}\n")
    new_result.write_text("{}\n")
    os.utime(old_result, ns=(1_000_000_000, 1_000_000_000))
    os.utime(new_result, ns=(2_000_000_000, 2_000_000_000))
    (reports / "retrieval_eval_manifest_old.json").write_text(dumps({
        "corpus_id": "corpus-a", "status": "completed", "completed": True,
        "processed_questions": 1, "total_questions": 1,
        "results_path": "/workspace/manuals_rag/test_reports/retrieval_eval_results_old.jsonl",
    }))
    (reports / "retrieval_eval_manifest_new.json").write_text(dumps({
        "corpus_id": "corpus-a", "status": "completed", "completed": True,
        "processed_questions": 2, "total_questions": 2,
        "results_path": "/workspace/manuals_rag/test_reports/retrieval_eval_results_new.jsonl",
    }))
    (reports / "retrieval_eval_manifest_other.json").write_text(dumps({
        "corpus_id": "corpus-b", "status": "completed", "completed": True,
        "processed_questions": 3, "total_questions": 3,
        "results_path": "/workspace/manuals_rag/test_reports/retrieval_eval_results_other.jsonl",
    }))
    monkeypatch.setattr(ui_server, "TEST_REPORTS_DIR", reports)
    monkeypatch.setattr(ui_server, "MANUALS_ROOT", tmp_path)

    assert ui_server._corpus_scoped_result_paths("corpus-a") == [new_result]


def test_question_matrix_prefers_current_external_200_question_run(monkeypatch, tmp_path):
    reports = tmp_path / "test_reports"
    reports.mkdir()
    bank = reports / "bank.jsonl"
    bank.write_text("\n".join(ui_server.json.dumps({"case_id": f"old-{index}", "query": "old"}) for index in range(198)) + "\n", encoding="utf-8")
    (reports / "retrieval_accuracy_question_bank_manifest.json").write_text(
        ui_server.json.dumps(
            {"question_bank": {"total_questions": 198, "datasets": [{"path": "test_reports/bank.jsonl", "status": "generated"}]}}
        ),
        encoding="utf-8",
    )
    cases = [{"case_id": f"current-{index}", "query": f"Current question {index}?"} for index in range(200)]
    dataset = reports / "retrieval_eval_dataset_20260924_192816.jsonl"
    dataset.write_text("\n".join(ui_server.json.dumps(case) for case in cases) + "\n", encoding="utf-8")
    partial = reports / "retrieval_eval_results_20260924_192816.partial.jsonl"
    partial.write_text(
        "\n".join(
            ui_server.json.dumps({"case": case, "evaluation": {"passed": True, "rank": 1}})
            for case in cases[:2]
        )
        + "\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(ui_server, "MANUALS_ROOT", tmp_path)
    monkeypatch.setattr(ui_server, "TEST_REPORTS_DIR", reports)

    payload = ui_server._build_question_matrix()

    assert payload["loaded_questions"] == 200
    assert payload["current_run"]["id"] == "external-eval-20260924_192816"
    assert payload["current_run"]["status"] == "running"
    assert payload["current_run"]["completed"] == 2
    assert payload["rows"][0]["latest_result"]["run_id"] == "20260924_192816"
    assert payload["rows"][0]["cells"]["retrieval"]["status"] == "provisional"
    assert payload["rows"][0]["cells"]["retrieval"]["final_status"] == "pass"
    assert payload["rows"][2]["latest_result"] is None

    (reports / "retrieval_eval_results_20260924_192816.jsonl").write_text(
        "\n".join(
            ui_server.json.dumps({"case": case, "evaluation": {"passed": True, "rank": 1}})
            for case in cases
        )
        + "\n",
        encoding="utf-8",
    )
    (reports / "retrieval_eval_summary_20260924_192816.json").write_text('{"total_queries":200}', encoding="utf-8")
    reconciled = ui_server._build_question_matrix()

    assert reconciled["current_run"]["status"] == "completed"
    assert reconciled["rows"][0]["cells"]["retrieval"]["status"] == "pass"
    assert "final_status" not in reconciled["rows"][0]["cells"]["retrieval"]


def test_question_matrix_ignores_stale_partial_and_uses_latest_completed_run(monkeypatch, tmp_path):
    reports = tmp_path / "test_reports"
    reports.mkdir()
    bank = reports / "bank.jsonl"
    bank.write_text(ui_server.json.dumps({"case_id": "bank-case", "query": "Bank question?"}) + "\n", encoding="utf-8")
    (reports / "retrieval_accuracy_question_bank_manifest.json").write_text(
        ui_server.json.dumps(
            {"question_bank": {"total_questions": 1, "datasets": [{"path": "test_reports/bank.jsonl", "status": "generated"}]}}
        ),
        encoding="utf-8",
    )
    stale_cases = [{"case_id": "stale-case", "query": "Abandoned question?"}]
    stale_dataset = reports / "retrieval_eval_dataset_stale.jsonl"
    stale_partial = reports / "retrieval_eval_results_stale.partial.jsonl"
    stale_dataset.write_text(ui_server.json.dumps(stale_cases[0]) + "\n", encoding="utf-8")
    stale_partial.write_text("", encoding="utf-8")
    old = 1_600_000_000
    import os
    os.utime(stale_dataset, (old, old))
    os.utime(stale_partial, (old, old))

    completed_cases = [{"case_id": "done-case", "query": "Completed question?"}]
    completed_dataset = reports / "retrieval_eval_dataset_done.jsonl"
    completed_results = reports / "retrieval_eval_results_done.jsonl"
    completed_summary = reports / "retrieval_eval_summary_done.json"
    completed_dataset.write_text(ui_server.json.dumps(completed_cases[0]) + "\n", encoding="utf-8")
    completed_results.write_text(
        ui_server.json.dumps({"case": completed_cases[0], "evaluation": {"passed": True}}) + "\n",
        encoding="utf-8",
    )
    completed_summary.write_text('{"total_queries":1}', encoding="utf-8")

    monkeypatch.setattr(ui_server, "MANUALS_ROOT", tmp_path)
    monkeypatch.setattr(ui_server, "TEST_REPORTS_DIR", reports)

    payload = ui_server._build_question_matrix()

    assert payload["current_run"]["artifact_run_id"] == "done"
    assert payload["current_run"]["status"] == "completed"
    assert payload["rows"][0]["latest_result"]["run_id"] == "done"


def test_external_evaluation_progress_events_are_change_driven_and_terminal(monkeypatch, tmp_path):
    reports = tmp_path / "test_reports"
    reports.mkdir()
    cases = [{"case_id": f"case-{index}", "query": f"Question {index}?"} for index in range(3)]
    dataset = reports / "retrieval_eval_dataset_live.jsonl"
    dataset.write_text("\n".join(ui_server.json.dumps(case) for case in cases) + "\n", encoding="utf-8")
    partial = reports / "retrieval_eval_results_live.partial.jsonl"
    partial.write_text(ui_server.json.dumps({"case": cases[0], "evaluation": {"passed": True}}) + "\n", encoding="utf-8")
    journal = ui_server.SQLiteEventJournal(tmp_path / "events.sqlite3")
    monkeypatch.setattr(ui_server, "MANUALS_ROOT", tmp_path)
    monkeypatch.setattr(ui_server, "TEST_REPORTS_DIR", reports)
    monkeypatch.setattr(ui_server, "UI_EVENT_JOURNAL", journal)
    with ui_server.EXTERNAL_EVAL_LOCK:
        ui_server.EXTERNAL_EVAL_OBSERVATIONS.clear()

    run_id = "external-eval-live"
    ui_server._sync_external_eval_event(run_id)
    ui_server._sync_external_eval_event(run_id)
    first_page = journal.replay(run_id)
    assert len(first_page.events) == 1
    assert first_page.events[0].phase == "evaluation_progress"
    assert first_page.events[0].payload["completed_questions"] == 1
    assert first_page.events[0].artifact_ref is None

    (reports / "retrieval_eval_results_live.jsonl").write_text(
        "\n".join(ui_server.json.dumps({"case": case, "evaluation": {"passed": True}}) for case in cases) + "\n",
        encoding="utf-8",
    )
    (reports / "retrieval_eval_summary_live.json").write_text('{"total_queries":3}', encoding="utf-8")
    ui_server._sync_external_eval_event(run_id)
    final_page = journal.replay(run_id)
    assert [event.phase for event in final_page.events] == ["evaluation_progress", "job_completed"]
    assert final_page.events[-1].completed is True
    assert final_page.events[-1].provisional is False
    assert final_page.events[-1].artifact_ref == "test_reports/retrieval_eval_results_live.jsonl"
    journal.close()


def test_question_generation_artifacts_are_not_reported_as_external_eval(monkeypatch, tmp_path):
    reports = tmp_path / "test_reports"
    reports.mkdir()
    dataset = reports / "retrieval_eval_dataset_generated.jsonl"
    partial = reports / "retrieval_eval_results_generated.partial.jsonl"
    summary = reports / "retrieval_eval_summary_generated.json"
    dataset.write_text('{"case_id":"generated-1","query":"Question?"}\n', encoding="utf-8")
    partial.write_text("", encoding="utf-8")
    summary.write_text('{"total_questions":1,"evaluation_skipped":true}\n', encoding="utf-8")
    monkeypatch.setattr(ui_server, "MANUALS_ROOT", tmp_path)
    monkeypatch.setattr(ui_server, "TEST_REPORTS_DIR", reports)

    assert ui_server._legacy_external_eval_run() is None


def test_ui_event_journal_preserves_unwritable_history_and_uses_fallback(monkeypatch, tmp_path):
    configured = tmp_path / "prior-container-journal.sqlite3"
    configured.write_bytes(b"not replaced")
    configured.chmod(0o444)
    fallback = tmp_path / "current-ui-journal.sqlite3"
    monkeypatch.setattr(ui_server, "UI_EVENT_JOURNAL", None)
    monkeypatch.setattr(ui_server, "UI_EVENT_JOURNAL_ACTIVE_PATH", None)
    monkeypatch.setattr(ui_server, "UI_EVENT_JOURNAL_PATH", str(configured))
    monkeypatch.setattr(ui_server, "UI_EVENT_JOURNAL_FALLBACK_PATH", str(fallback))

    journal = ui_server._ui_event_journal()
    journal.publish(
        run_id="journal-fallback-run",
        workflow="test",
        phase="job_started",
        entity_type="run",
        entity_id="journal-fallback-run",
        status="running",
        payload={"safe": True},
    )

    assert ui_server.UI_EVENT_JOURNAL_ACTIVE_PATH == fallback
    assert configured.read_bytes() == b"not replaced"
    assert len(journal.replay("journal-fallback-run").events) == 1
    journal.close()


def test_external_agent_matrix_artifacts_bridge_running_48_of_200_and_reconcile(monkeypatch, tmp_path):
    reports = tmp_path / "test_reports"
    artifacts = reports / "retrieval_improvement"
    dataset_dir = tmp_path / "datasets"
    artifacts.mkdir(parents=True)
    dataset_dir.mkdir()
    cases = [
        {
            "case_id": f"case-{index}",
            "query": f"Question {index}?",
            "expected_evidence_graph": {"category": "single_hop", "mode": "single"},
        }
        for index in range(200)
    ]
    dataset_path = dataset_dir / "heldout-v54.jsonl"
    dataset_path.write_text("\n".join(ui_server.json.dumps(case) for case in cases) + "\n", encoding="utf-8")
    digest = ui_server.hashlib.sha256(dataset_path.read_bytes()).hexdigest()
    keys = [f"{digest}:case-{index}" for index in range(200)]

    def item(index):
        cells = {"tool_selection": {"status": "pass", "label": "PASS", "detail": "tool selected"}}
        return {
            "case_id": f"case-{index}",
            "agent_case_category": "single_hop",
            "langgraph": {"agent_evaluation": {"passed": True, "cells": ui_server.deepcopy(cells)}},
            "llamaindex": {"agent_evaluation": {"passed": True, "cells": ui_server.deepcopy(cells)}},
        }

    def provenance(run_id, offset, ordered_keys):
        return {
            "artifact_schema_version": ui_server.AGENT_MATRIX_ARTIFACT_SCHEMA,
            "run_id": run_id,
            "dataset": {
                "path": str(dataset_path),
                "sha256": digest,
                "offset": offset,
                "limit": len(ordered_keys),
                "ordered_case_keys": ordered_keys,
            },
        }

    prior = provenance("agent_matrix_v54-first43", 0, keys[:43])
    (artifacts / "agent_matrix_v54-first43.json").write_text(
        ui_server.json.dumps(
            {
                **prior,
                "complete": True,
                "provenance": prior,
                "case_count": 43,
                "items": [item(index) for index in range(43)],
                "process_exit_status": 0,
            }
        ),
        encoding="utf-8",
    )
    decoy = artifacts / "unrelated_historical_matrix.json"
    decoy.write_text("{not-json", encoding="utf-8")

    run_id = "agent_matrix_v54-remainder43-f5d8a11"
    launch = provenance(run_id, 43, keys[43:])
    (artifacts / f"{run_id}.launch.json").write_text(
        ui_server.json.dumps({**launch, "state": "launched"}),
        encoding="utf-8",
    )
    (artifacts / f"{run_id}.lock").write_text(
        ui_server.json.dumps({"run_id": run_id, "pid": 12345}),
        encoding="utf-8",
    )
    partial_items = [item(index) for index in range(43, 48)]
    (artifacts / f"{run_id}.partial.json").write_text(
        ui_server.json.dumps(
            {
                "artifact_schema_version": ui_server.AGENT_MATRIX_ARTIFACT_SCHEMA,
                "run_id": run_id,
                "complete": False,
                "completed_cases": 5,
                "expected_cases": 157,
                "completed_case_keys": keys[43:48],
                "provenance": launch,
                "items": partial_items,
            }
        ),
        encoding="utf-8",
    )
    live = {"value": True}
    monkeypatch.setattr(ui_server, "MANUALS_ROOT", tmp_path)
    monkeypatch.setattr(ui_server, "TEST_REPORTS_DIR", reports)
    monkeypatch.setattr(ui_server, "_agent_matrix_lock_is_live", lambda path, artifact_run_id: live["value"])
    original_artifact_reader = ui_server._agent_matrix_artifact_json
    inspected_paths = []

    def tracking_artifact_reader(path):
        inspected_paths.append(path)
        return original_artifact_reader(path)

    monkeypatch.setattr(ui_server, "_agent_matrix_artifact_json", tracking_artifact_reader)

    snapshot = ui_server._external_agent_matrix_run()
    assert snapshot["id"] == f"external-eval-{run_id}"
    assert snapshot["status"] == "running"
    assert snapshot["completed_questions"] == 48
    assert snapshot["limit"] == 200
    assert snapshot["segment_completed"] == 5
    assert decoy not in inspected_paths
    matrix = ui_server._build_agent_matrix()
    assert matrix["active_job"]["id"] == snapshot["id"]
    assert matrix["latest_job"]["id"] == snapshot["id"]
    assert len(matrix["rows"]) == 200
    assert matrix["rows"][0]["result"]["langgraph"]["agent_evaluation"]["cells"]["tool_selection"]["status"] == "pass"
    live_cell = matrix["rows"][43]["result"]["langgraph"]["agent_evaluation"]["cells"]["tool_selection"]
    assert live_cell["status"] == "provisional"
    assert live_cell["final_status"] == "pass"

    journal = ui_server.SQLiteEventJournal(tmp_path / "events.sqlite3")
    monkeypatch.setattr(ui_server, "UI_EVENT_JOURNAL", journal)
    with ui_server.EXTERNAL_EVAL_LOCK:
        ui_server.EXTERNAL_EVAL_OBSERVATIONS.clear()
    ui_server._sync_external_eval_event(snapshot["id"])
    progress = journal.replay(snapshot["id"]).events
    assert len(progress) == 1
    assert progress[0].workflow == "agent_matrix"
    assert progress[0].phase == "agent_matrix_progress"
    assert progress[0].payload["completed_questions"] == 48

    final_items = [item(index) for index in range(43, 200)]
    (artifacts / f"{run_id}.json").write_text(
        ui_server.json.dumps(
            {
                "artifact_schema_version": ui_server.AGENT_MATRIX_ARTIFACT_SCHEMA,
                "run_id": run_id,
                "complete": True,
                "provenance": launch,
                "case_count": 157,
                "items": final_items,
                "summary": {"langgraph": {"agent_matrix_passed": 157}},
                "process_exit_status": 0,
            }
        ),
        encoding="utf-8",
    )
    (artifacts / f"{run_id}.exit").write_text("0\n", encoding="utf-8")
    live["value"] = False
    reconciled = ui_server._external_agent_matrix_run(snapshot["id"])
    assert reconciled["status"] == "completed"
    assert reconciled["completed_questions"] == 200
    final_matrix = ui_server._build_agent_matrix()
    assert final_matrix["active_job"] is None
    assert final_matrix["latest_job"]["status"] == "completed"
    final_cell = final_matrix["rows"][43]["result"]["langgraph"]["agent_evaluation"]["cells"]["tool_selection"]
    assert final_cell["status"] == "pass"
    assert "final_status" not in final_cell
    ui_server._sync_external_eval_event(snapshot["id"])
    replay = journal.replay(snapshot["id"]).events
    assert [event.phase for event in replay] == ["agent_matrix_progress", "job_completed"]
    assert replay[-1].completed is True
    journal.close()


def test_agent_matrix_surfaces_latest_failed_external_run(monkeypatch):
    snapshot = {
        "id": "external-eval-agent_matrix_failed",
        "status": "failed",
        "completed_questions": 7,
        "limit": 200,
        "exit_code": 137,
        "dataset_path": "tests/fixtures/heldout.jsonl",
        "updated_at": "2026-09-28T19:58:19Z",
    }
    monkeypatch.setattr(ui_server, "_external_agent_matrix_run", lambda: snapshot)
    monkeypatch.setattr(
        ui_server,
        "_external_agent_matrix_report",
        lambda value: {"dataset": value["dataset_path"], "items": []},
    )
    monkeypatch.setattr(ui_server, "_read_jsonl", lambda path: [])

    matrix = ui_server._build_agent_matrix()

    assert matrix["active_job"] is None
    assert matrix["latest_job"] == snapshot


def test_external_agent_matrix_resume_surfaces_predecessor_partial_as_checkpoint(monkeypatch, tmp_path):
    reports = tmp_path / "test_reports"
    artifacts = reports / "retrieval_improvement"
    datasets = tmp_path / "datasets"
    artifacts.mkdir(parents=True)
    datasets.mkdir()
    cases = [{"case_id": f"case-{index}", "query": f"Question {index}?"} for index in range(8)]
    dataset_path = datasets / "heldout-v99.jsonl"
    dataset_path.write_text("\n".join(ui_server.json.dumps(case) for case in cases) + "\n", encoding="utf-8")
    digest = ui_server.hashlib.sha256(dataset_path.read_bytes()).hexdigest()
    keys = [f"{digest}:case-{index}" for index in range(8)]

    def provenance(run_id, offset, ordered_keys, revision):
        return {
            "artifact_schema_version": ui_server.AGENT_MATRIX_ARTIFACT_SCHEMA,
            "run_id": run_id,
            "source": {"revision": revision, "dirty": False},
            "dataset": {
                "path": str(dataset_path),
                "sha256": digest,
                "offset": offset,
                "limit": len(ordered_keys),
                "ordered_case_keys": ordered_keys,
            },
        }

    def item(index):
        cells = {"tool_selection": {"status": "pass", "label": "PASS", "detail": "tool selected"}}
        return {
            "case_id": f"case-{index}",
            "langgraph": {"agent_evaluation": {"passed": True, "cells": ui_server.deepcopy(cells)}},
            "llamaindex": {"agent_evaluation": {"passed": True, "cells": ui_server.deepcopy(cells)}},
        }

    predecessor_id = "agent_matrix_v99"
    predecessor = provenance(predecessor_id, 0, keys, "old-revision")
    (artifacts / f"{predecessor_id}.launch.json").write_text(
        ui_server.json.dumps({**predecessor, "state": "launched"}), encoding="utf-8"
    )
    (artifacts / f"{predecessor_id}.partial.json").write_text(
        ui_server.json.dumps(
            {
                "artifact_schema_version": ui_server.AGENT_MATRIX_ARTIFACT_SCHEMA,
                "run_id": predecessor_id,
                "complete": False,
                "completed_cases": 4,
                "expected_cases": 8,
                "completed_case_keys": keys[:4],
                "provenance": predecessor,
                "items": [item(index) for index in range(4)],
            }
        ),
        encoding="utf-8",
    )

    current_id = "agent_matrix_v99-remainder-newrev"
    current = provenance(current_id, 4, keys[4:], "new-revision")
    current_launch_path = artifacts / f"{current_id}.launch.json"
    current_launch_path.write_text(ui_server.json.dumps({**current, "state": "launched"}), encoding="utf-8")
    (artifacts / f"{current_id}.partial.json").write_text(
        ui_server.json.dumps(
            {
                "artifact_schema_version": ui_server.AGENT_MATRIX_ARTIFACT_SCHEMA,
                "run_id": current_id,
                "complete": False,
                "completed_cases": 1,
                "expected_cases": 4,
                "completed_case_keys": keys[4:5],
                "provenance": current,
                "items": [item(4)],
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(ui_server, "MANUALS_ROOT", tmp_path)
    monkeypatch.setattr(ui_server, "TEST_REPORTS_DIR", reports)
    monkeypatch.setattr(ui_server, "_agent_matrix_lock_is_live", lambda path, artifact_run_id: artifact_run_id == current_id)

    snapshot = ui_server._external_agent_matrix_candidate(current_launch_path)
    assert snapshot["checkpoint_report_path"].endswith(f"{predecessor_id}.partial.json")
    assert snapshot["completed_questions"] == 5
    report = ui_server._external_agent_matrix_report(snapshot)
    by_case = {item["case_id"]: item for item in report["items"]}
    assert by_case["case-3"]["_ui_artifact_state"] == "checkpoint"
    assert by_case["case-3"]["_ui_source_revision"] == "old-revision"
    assert by_case["case-4"]["_ui_artifact_state"] == "current"
    assert report["summary"]["langgraph"]["cases"] == 1
    assert report["summary"]["langgraph"]["agent_matrix_passed"] == 1


def test_external_agent_matrix_excludes_stale_and_malformed_artifacts(monkeypatch, tmp_path):
    reports = tmp_path / "test_reports"
    artifacts = reports / "retrieval_improvement"
    artifacts.mkdir(parents=True)
    dataset = tmp_path / "dataset.jsonl"
    dataset.write_text('{"case_id":"case-1","query":"Question?"}\n', encoding="utf-8")
    digest = ui_server.hashlib.sha256(dataset.read_bytes()).hexdigest()
    run_id = "stale-run"
    launch = {
        "artifact_schema_version": ui_server.AGENT_MATRIX_ARTIFACT_SCHEMA,
        "run_id": run_id,
        "state": "launched",
        "dataset": {
            "path": str(dataset),
            "sha256": digest,
            "offset": 0,
            "limit": 1,
            "ordered_case_keys": [f"{digest}:case-1"],
        },
    }
    (artifacts / f"{run_id}.launch.json").write_text(ui_server.json.dumps(launch), encoding="utf-8")
    (artifacts / f"{run_id}.lock").write_text(ui_server.json.dumps({"run_id": run_id, "pid": 1}), encoding="utf-8")
    monkeypatch.setattr(ui_server, "MANUALS_ROOT", tmp_path)
    monkeypatch.setattr(ui_server, "TEST_REPORTS_DIR", reports)
    monkeypatch.setattr(ui_server, "_agent_matrix_lock_is_live", lambda path, artifact_run_id: False)
    assert ui_server._external_agent_matrix_run() is None

    (artifacts / f"{run_id}.partial.json").write_text('{"complete":false}', encoding="utf-8")
    monkeypatch.setattr(ui_server, "_agent_matrix_lock_is_live", lambda path, artifact_run_id: True)
    assert ui_server._external_agent_matrix_run() is None


def test_external_agent_matrix_stops_after_newest_valid_terminal_candidate(monkeypatch, tmp_path):
    reports = tmp_path / "test_reports"
    artifacts = reports / "retrieval_improvement"
    artifacts.mkdir(parents=True)
    older = artifacts / "older.launch.json"
    newer = artifacts / "newer.launch.json"
    older.write_text("{}", encoding="utf-8")
    newer.write_text("{}", encoding="utf-8")
    os.utime(older, (1, 1))
    os.utime(newer, (2, 2))
    calls = []

    def candidate(path):
        calls.append(path.name)
        if path == newer:
            return {"artifact_run_id": "newer", "status": "completed"}
        raise AssertionError("older history should not be parsed after the newest valid result")

    monkeypatch.setattr(ui_server, "TEST_REPORTS_DIR", reports)
    monkeypatch.setattr(ui_server, "_agent_matrix_lock_is_live", lambda path, artifact_run_id: False)
    monkeypatch.setattr(ui_server, "_external_agent_matrix_candidate", candidate)

    assert ui_server._external_agent_matrix_run()["artifact_run_id"] == "newer"
    assert calls == ["newer.launch.json"]


def test_external_agent_matrix_lock_requires_live_validated_writer(tmp_path):
    run_id = "live-lock-run"
    lock_path = tmp_path / f"{run_id}.lock"
    script = (
        "import fcntl,json,os,sys,time;"
        "path=sys.argv[1];run_id=sys.argv[2];"
        "handle=open(path,'w+',encoding='utf-8');"
        "fcntl.flock(handle.fileno(),fcntl.LOCK_EX);"
        "handle.write(json.dumps({'run_id':run_id,'pid':os.getpid()}));"
        "handle.flush();os.fsync(handle.fileno());"
        "print('ready',flush=True);time.sleep(30)"
    )
    process = subprocess.Popen(
        [sys.executable, "-c", script, str(lock_path), run_id, "compare_agentic_retrieval.py"],
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert process.stdout is not None
        assert process.stdout.readline().strip() == "ready"
        assert ui_server._agent_matrix_lock_is_live(lock_path, run_id) is True
    finally:
        process.terminate()
        process.wait(timeout=5)
    assert ui_server._agent_matrix_lock_is_live(lock_path, run_id) is False


def test_external_agent_matrix_lock_resolves_container_pid_namespace(tmp_path):
    run_id = "container-lock-run"
    lock_path = tmp_path / f"{run_id}.lock"
    script = (
        "import fcntl,json,sys,time;"
        "path=sys.argv[1];run_id=sys.argv[2];"
        "handle=open(path,'w+',encoding='utf-8');"
        "fcntl.flock(handle.fileno(),fcntl.LOCK_EX);"
        "handle.write(json.dumps({'run_id':run_id,'pid':999999999}));"
        "handle.flush();print('ready',flush=True);time.sleep(30)"
    )
    process = subprocess.Popen(
        [sys.executable, "-c", script, str(lock_path), run_id, "compare_agentic_retrieval.py"],
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert process.stdout is not None
        assert process.stdout.readline().strip() == "ready"
        assert ui_server._agent_matrix_lock_is_live(lock_path, run_id) is True
    finally:
        process.terminate()
        process.wait(timeout=5)
    assert ui_server._agent_matrix_lock_is_live(lock_path, run_id) is False


def test_question_matrix_qualifies_duplicate_case_ids_by_dataset(monkeypatch, tmp_path):
    reports = tmp_path / "test_reports"
    reports.mkdir()
    first_rel = "test_reports/first.jsonl"
    second_rel = "test_reports/second.jsonl"
    first_case = {"case_id": "shared-case", "query": "First question?"}
    second_case = {"case_id": "shared-case", "query": "Second question?"}
    (reports / "first.jsonl").write_text(ui_server.json.dumps(first_case) + "\n", encoding="utf-8")
    (reports / "second.jsonl").write_text(ui_server.json.dumps(second_case) + "\n", encoding="utf-8")
    (reports / "retrieval_eval_results_20260901_120000.jsonl").write_text(
        "\n".join(
            [
                ui_server.json.dumps({"dataset": first_rel, "case": first_case, "evaluation": {"passed": True, "rank": 1}}),
                ui_server.json.dumps({"dataset": second_rel, "case": second_case, "evaluation": {"passed": False}}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    (reports / "retrieval_eval_summary_20260901_120000.json").write_text(
        ui_server.json.dumps({"total_queries": 2}),
        encoding="utf-8",
    )
    (reports / "retrieval_accuracy_question_bank_manifest.json").write_text(
        ui_server.json.dumps(
            {
                "question_bank": {
                    "datasets": [
                        {"path": first_rel, "status": "generated", "total_questions": 1},
                        {"path": second_rel, "status": "generated", "total_questions": 1},
                    ]
                }
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(ui_server, "MANUALS_ROOT", tmp_path)
    monkeypatch.setattr(ui_server, "TEST_REPORTS_DIR", reports)

    payload = ui_server._build_question_matrix()

    assert payload["loaded_questions"] == 2
    assert len({row["key"] for row in payload["rows"]}) == 2
    assert payload["rows"][0]["key"] == f"{first_rel}::shared-case"
    assert payload["rows"][1]["key"] == f"{second_rel}::shared-case"
    assert payload["rows"][0]["latest_result"]["evaluation"]["passed"] is True
    assert payload["rows"][1]["latest_result"]["evaluation"]["passed"] is False


def test_question_matrix_ignores_newer_incomplete_result_artifact(monkeypatch, tmp_path):
    reports = tmp_path / "test_reports"
    reports.mkdir()
    case = {"case_id": "case-1", "query": "What should be checked?"}
    dataset_rel = "test_reports/dataset.jsonl"
    (reports / "dataset.jsonl").write_text(ui_server.json.dumps(case) + "\n", encoding="utf-8")
    (reports / "retrieval_accuracy_question_bank_manifest.json").write_text(
        ui_server.json.dumps(
            {"question_bank": {"datasets": [{"path": dataset_rel, "status": "generated", "total_questions": 1}]}}
        ),
        encoding="utf-8",
    )
    (reports / "retrieval_eval_results_20260901_120000.jsonl").write_text(
        ui_server.json.dumps(
            {"dataset": dataset_rel, "case": case, "evaluation": {"passed": True, "rank": 1}}
        )
        + "\n",
        encoding="utf-8",
    )
    (reports / "retrieval_eval_summary_20260901_120000.json").write_text(
        ui_server.json.dumps({"total_queries": 1}),
        encoding="utf-8",
    )
    (reports / "retrieval_eval_results_20260901_130000_partial.jsonl").write_text(
        ui_server.json.dumps(
            {"dataset": dataset_rel, "case": case, "evaluation": {"passed": False, "rank": None}}
        )
        + "\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(ui_server, "MANUALS_ROOT", tmp_path)
    monkeypatch.setattr(ui_server, "TEST_REPORTS_DIR", reports)

    payload = ui_server._build_question_matrix()

    assert payload["rows"][0]["latest_result"]["run_id"] == "20260901_120000"
    assert payload["rows"][0]["latest_result"]["evaluation"]["passed"] is True


def test_question_matrix_marks_reviewed_generated_dataset_rows(monkeypatch, tmp_path):
    reports = tmp_path / "test_reports"
    reports.mkdir()
    dataset_path = reports / "generated.jsonl"
    manifest_path = reports / "retrieval_accuracy_question_bank_manifest.json"
    view_path = reports / ".question_matrix_question_view.json"
    case = {
        "case_id": "case-generated",
        "query": "Which tab must I click to set the judgment value?",
        "source_filename": "manual.pdf",
        "generation_method": "reviewed_llm:procedure",
        "benchmark_quality": "model_reviewed",
    }
    dataset_path.write_text(f"{ui_server.json.dumps(case)}\n", encoding="utf-8")
    manifest_path.write_text(
        ui_server.json.dumps(
            {
                "question_bank": {
                    "total_questions": 0,
                    "single_step_questions": 0,
                    "multi_step_questions": 0,
                    "datasets": [],
                    "run_exclusions": [],
                }
            }
        ),
        encoding="utf-8",
    )
    view_path.write_text(
        ui_server.json.dumps(
            {
                "hide_bank_questions": True,
                "generated_datasets": [
                    {"path": "test_reports/generated.jsonl", "status": "generated", "total_questions": 1}
                ],
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(ui_server, "MANUALS_ROOT", tmp_path)
    monkeypatch.setattr(ui_server, "TEST_REPORTS_DIR", reports)

    payload = ui_server._build_question_matrix()

    assert payload["loaded_questions"] == 1
    assert payload["rows"][0]["generation_review"]["status"] == "pass"
    assert payload["rows"][0]["generation_review"]["label"] == "ACCEPT"
    assert payload["rows"][0]["generation_review"]["detail"] == "accepted by generation reviewer"


def test_question_matrix_includes_active_job_for_page_refresh(monkeypatch, tmp_path):
    reports = tmp_path / "test_reports"
    reports.mkdir()
    dataset_path = reports / "dataset.jsonl"
    manifest_path = reports / "retrieval_accuracy_question_bank_manifest.json"
    dataset_path.write_text('{"case_id":"case-1","query":"q"}\n', encoding="utf-8")
    manifest_path.write_text(
        ui_server.json.dumps(
            {
                "question_bank": {
                    "datasets": [{"path": "test_reports/dataset.jsonl", "status": "promoted", "total_questions": 1}],
                    "run_exclusions": [],
                }
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(ui_server, "MANUALS_ROOT", tmp_path)
    monkeypatch.setattr(ui_server, "TEST_REPORTS_DIR", reports)
    ui_server.MATRIX_JOBS.clear()
    ui_server.MATRIX_JOBS["matrix-running"] = {
        "id": "matrix-running",
        "status": "running",
        "mode": "all_bank",
        "dataset_count": 1,
        "completed_datasets": 0,
        "live_cells": {},
    }

    try:
        payload = ui_server._build_question_matrix()
    finally:
        ui_server.MATRIX_JOBS.clear()

    assert payload["active_job"]["id"] == "matrix-running"
    assert payload["active_job"]["status"] == "running"


def test_question_matrix_summary_uses_null_when_no_live_job(monkeypatch):
    monkeypatch.setattr(ui_server, "_active_question_matrix_job_id", lambda: None)

    assert ui_server._question_matrix_summary_active_job() is None


def test_question_matrix_summary_rejects_empty_recovered_job(monkeypatch):
    monkeypatch.setattr(ui_server, "_active_question_matrix_job_id", lambda: "matrix-empty")
    monkeypatch.setattr(ui_server, "_question_matrix_job_snapshot", lambda job_id: {})

    assert ui_server._question_matrix_summary_active_job() is None


def test_question_matrix_recovers_active_job_from_state_file(monkeypatch, tmp_path):
    reports = tmp_path / "test_reports"
    reports.mkdir()
    dataset_path = reports / "dataset.jsonl"
    manifest_path = reports / "retrieval_accuracy_question_bank_manifest.json"
    dataset_path.write_text('{"case_id":"case-1","query":"q"}\n', encoding="utf-8")
    manifest_path.write_text(
        ui_server.json.dumps(
            {
                "question_bank": {
                    "datasets": [{"path": "test_reports/dataset.jsonl", "status": "promoted", "total_questions": 1}],
                    "run_exclusions": [],
                }
            }
        ),
        encoding="utf-8",
    )
    (reports / ".question_matrix_jobs.json").write_text(
        ui_server.json.dumps(
            {
                "jobs": {
                    "matrix-recovered": {
                        "id": "matrix-recovered",
                        "status": "running",
                        "mode": "column",
                        "column": "retrieval",
                        "dataset_count": 1,
                        "completed_datasets": 0,
                        "pid": 1234,
                        "live_cells": {},
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(ui_server, "MANUALS_ROOT", tmp_path)
    monkeypatch.setattr(ui_server, "TEST_REPORTS_DIR", reports)
    monkeypatch.setattr(ui_server, "_pid_is_running", lambda pid: pid == 1234)
    ui_server.MATRIX_JOBS.clear()
    ui_server.MATRIX_PROCESSES.clear()
    monkeypatch.setattr(ui_server, "MATRIX_JOBS_LOADED", False)

    try:
        payload = ui_server._build_question_matrix()
    finally:
        ui_server.MATRIX_JOBS.clear()
        ui_server.MATRIX_PROCESSES.clear()
        ui_server.MATRIX_JOBS_LOADED = True

    assert payload["active_job"]["id"] == "matrix-recovered"
    assert payload["active_job"]["status"] == "running"
    assert payload["active_job"]["recovered"] is True


def test_question_matrix_persistence_keeps_only_current_live_row(monkeypatch, tmp_path):
    reports = tmp_path / "test_reports"
    reports.mkdir()
    monkeypatch.setattr(ui_server, "TEST_REPORTS_DIR", reports)
    ui_server.MATRIX_JOBS.clear()
    ui_server.MATRIX_JOBS["matrix-running"] = {
        "id": "matrix-running",
        "status": "running",
        "current_row_key": "dataset::case-2",
        "live_cells": {
            "dataset::case-1": {"answer": {"status": "pass"}},
            "dataset::case-2": {"answer": {"status": "fail"}},
        },
        "live_results": {
            "dataset::case-1": {"answer": {"answer": "old"}},
            "dataset::case-2": {"answer": {"answer": "current"}},
        },
        "events": [{"event": "progress", "number": number} for number in range(75)],
    }

    with ui_server.MATRIX_JOBS_LOCK:
        ui_server._persist_question_matrix_jobs_locked()

    persisted = ui_server._read_json(reports / ".question_matrix_jobs.json")["jobs"]["matrix-running"]
    assert list(persisted["live_cells"]) == ["dataset::case-2"]
    assert list(persisted["live_results"]) == ["dataset::case-2"]
    assert len(persisted["events"]) == ui_server.MATRIX_JOB_PERSISTED_EVENT_TAIL_LIMIT
    assert persisted["events"][0]["number"] == 25
    assert len(ui_server.MATRIX_JOBS["matrix-running"]["live_results"]) == 2
    ui_server.MATRIX_JOBS.clear()


def test_question_matrix_marks_orphaned_active_job_failed(monkeypatch, tmp_path):
    reports = tmp_path / "test_reports"
    reports.mkdir()
    dataset_path = reports / "dataset.jsonl"
    manifest_path = reports / "retrieval_accuracy_question_bank_manifest.json"
    dataset_path.write_text('{"case_id":"case-1","query":"q"}\n', encoding="utf-8")
    manifest_path.write_text(
        ui_server.json.dumps(
            {
                "question_bank": {
                    "datasets": [{"path": "test_reports/dataset.jsonl", "status": "promoted", "total_questions": 1}],
                    "run_exclusions": [],
                }
            }
        ),
        encoding="utf-8",
    )
    (reports / ".question_matrix_jobs.json").write_text(
        ui_server.json.dumps(
            {
                "jobs": {
                    "matrix-orphaned": {
                        "id": "matrix-orphaned",
                        "status": "running",
                        "pid": 1234,
                        "started_at": "2026-08-31T22:33:52Z",
                        "updated_at": "2026-08-31T22:42:54Z",
                        "live_cells": {},
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(ui_server, "MANUALS_ROOT", tmp_path)
    monkeypatch.setattr(ui_server, "TEST_REPORTS_DIR", reports)
    monkeypatch.setattr(ui_server, "_pid_is_running", lambda pid: False)
    ui_server.MATRIX_JOBS.clear()
    ui_server.MATRIX_PROCESSES.clear()
    monkeypatch.setattr(ui_server, "MATRIX_JOBS_LOADED", False)

    try:
        payload = ui_server._build_question_matrix()
        job = dict(ui_server.MATRIX_JOBS["matrix-orphaned"])
    finally:
        ui_server.MATRIX_JOBS.clear()
        ui_server.MATRIX_PROCESSES.clear()
        ui_server.MATRIX_JOBS_LOADED = True

    assert payload["active_job"] is None
    assert job["status"] == "failed"
    assert job["error"] == "UI server restarted before this matrix job finished; no active worker process was found."


def test_question_matrix_marks_recovered_queued_job_without_controller_failed(monkeypatch, tmp_path):
    reports = tmp_path / "test_reports"
    reports.mkdir()
    (reports / ".question_matrix_jobs.json").write_text(
        ui_server.json.dumps(
            {
                "jobs": {
                    "matrix-orphaned-queued": {
                        "id": "matrix-orphaned-queued",
                        "status": "queued",
                        "started_at": None,
                        "pid": None,
                        "live_cells": {},
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(ui_server, "TEST_REPORTS_DIR", reports)
    ui_server.MATRIX_JOBS.clear()
    ui_server.MATRIX_PROCESSES.clear()
    monkeypatch.setattr(ui_server, "MATRIX_JOBS_LOADED", False)

    try:
        assert ui_server._active_question_matrix_job_id() is None
        job = dict(ui_server.MATRIX_JOBS["matrix-orphaned-queued"])
    finally:
        ui_server.MATRIX_JOBS.clear()
        ui_server.MATRIX_PROCESSES.clear()
        ui_server.MATRIX_JOBS_LOADED = True

    assert job["status"] == "failed"
    assert job["error"] == "UI server restarted before this matrix job finished; no active worker process was found."


def test_question_matrix_requeues_answer_job_without_pid_for_restart_recovery(monkeypatch):
    ui_server.MATRIX_JOBS.clear()
    ui_server.MATRIX_JOBS["matrix-answer-recover"] = {
        "id": "matrix-answer-recover",
        "status": "running",
        "response_mode": "answer_with_citations",
        "completed_questions": 7,
        "completed_datasets": 0,
        "current_question_number": 8,
        "current_stage_key": "answer",
        "live_cells": {"row": {"answer": {"status": "running"}}},
        "live_results": {"row": {"answer": {"answer": "partial"}}},
        "events": [{"event": "case_completed", "question_number": 7}],
        "outputs": [{"dataset": "partial", "returncode": 0}],
    }
    monkeypatch.setattr(ui_server, "_persist_question_matrix_jobs_locked", lambda: None)
    try:
        recovered = ui_server._refresh_recovered_question_matrix_jobs_locked()
        job = ui_server.MATRIX_JOBS["matrix-answer-recover"]
    finally:
        ui_server.MATRIX_JOBS.clear()

    assert recovered == ["matrix-answer-recover"]
    assert job["status"] == "queued"
    assert job["recovered"] is True
    assert job["recovery_count"] == 1
    assert job["completed_questions"] == 7
    assert job["events"] == [{"event": "case_completed", "question_number": 7}]
    assert job["outputs"] == [{"dataset": "partial", "returncode": 0}]


def test_question_matrix_job_runs_active_bank_with_llm_answer_judge(monkeypatch, tmp_path):
    reports = tmp_path / "test_reports"
    reports.mkdir()
    dataset_path = reports / "dataset.jsonl"
    manifest_path = reports / "retrieval_accuracy_question_bank_manifest.json"
    dataset_path.write_text('{"case_id":"case-1","query":"q"}\n', encoding="utf-8")
    manifest_path.write_text(
        ui_server.json.dumps(
            {
                "question_bank": {
                    "datasets": [{"path": "test_reports/dataset.jsonl", "status": "promoted", "total_questions": 1}],
                    "run_exclusions": [],
                }
            }
        ),
        encoding="utf-8",
    )
    calls = []

    class ImmediateThread:
        def __init__(self, target, args, daemon):
            self.target = target
            self.args = args
            self.daemon = daemon

        def start(self):
            self.target(*self.args)

    def fake_run_answer_dataset(job_id, dataset_rel, dataset_path_arg, case_numbers, dataset_index):
        calls.append((job_id, dataset_rel, dataset_path_arg, case_numbers, dataset_index))
        ui_server._update_question_matrix_job(
            job_id,
            current_dataset=dataset_rel,
            current_case_id="case-1",
            current_question_number=1,
            current_stage_key="answer",
            completed_datasets=dataset_index,
            returncode=0,
        )

    monkeypatch.setattr(ui_server, "MANUALS_ROOT", tmp_path)
    monkeypatch.setattr(ui_server, "TEST_REPORTS_DIR", reports)
    monkeypatch.setattr(ui_server, "Thread", ImmediateThread)
    monkeypatch.setattr(ui_server, "_run_answer_matrix_dataset", fake_run_answer_dataset)
    ui_server.MATRIX_JOBS.clear()

    job = ui_server._start_question_matrix_job({"mode": "column", "column": "answer", "use_model_judge": True})

    assert job["status"] == "completed"
    assert job["response_mode"] == "answer_with_citations"
    assert job["use_model_judge"] is True
    assert job["stop_on_answer_failure"] is True
    assert job["current_stage_key"] == "answer"
    assert len(calls) == 1
    assert calls[0][1] == "test_reports/dataset.jsonl"
    assert calls[0][3] == {"case-1": 1}


def test_question_matrix_model_judge_is_not_default_on():
    index_html = (ui_server.MANUALS_ROOT / "apps" / "ui" / "index.html").read_text(encoding="utf-8")

    assert 'id="matrix-use-model-judge" type="checkbox"' in index_html
    assert 'id="matrix-use-model-judge" type="checkbox" checked' not in index_html


def test_question_matrix_preserves_duplicate_case_rows_for_progress():
    cases = [{"case_id": "same"}, {"case_id": "other"}, {"case_id": "same"}]
    numbers = ui_server._case_number_map(cases)

    assert numbers == {"same": [1, 3], "other": 2}
    assert ui_server._case_number_for_occurrence(numbers, "same", 0) == 1
    assert ui_server._case_number_for_occurrence(numbers, "same", 1) == 3
    assert ui_server._matrix_row_key("dataset.jsonl", "same", 0) == "dataset.jsonl::same"
    assert ui_server._matrix_row_key("dataset.jsonl", "same", 1) == "dataset.jsonl::same::2"


def test_question_matrix_stop_on_answer_failure_is_default_on():
    index_html = (ui_server.MANUALS_ROOT / "apps" / "ui" / "index.html").read_text(encoding="utf-8")

    assert 'id="matrix-stop-on-answer-failure" type="checkbox" checked' in index_html


def test_question_matrix_rejects_invalid_question_offset():
    with pytest.raises(ValueError, match="question_offset must be a non-negative integer"):
        ui_server._start_question_matrix_job({"mode": "all_bank", "question_offset": -1})


def test_question_matrix_accepts_explicit_target_dataset_path(monkeypatch, tmp_path):
    reports = tmp_path / "test_reports"
    reports.mkdir()
    dataset_path = reports / "targeted.jsonl"
    dataset_path.write_text('{"case_id":"target-1","query":"q"}\n', encoding="utf-8")
    calls = []

    class ImmediateThread:
        def __init__(self, target, args, daemon):
            self.target = target
            self.args = args

        def start(self):
            self.target(*self.args)

    def run_targeted_dataset(job_id, dataset_rel, dataset_path_arg, case_numbers, dataset_index):
        calls.append((dataset_rel, dataset_path_arg, case_numbers, dataset_index))
        ui_server._update_question_matrix_job(job_id, completed_datasets=dataset_index, returncode=0)

    monkeypatch.setattr(ui_server, "MANUALS_ROOT", tmp_path)
    monkeypatch.setattr(ui_server, "TEST_REPORTS_DIR", reports)
    monkeypatch.setattr(ui_server, "Thread", ImmediateThread)
    monkeypatch.setattr(ui_server, "_run_answer_matrix_dataset", run_targeted_dataset)
    ui_server.MATRIX_JOBS.clear()

    job = ui_server._start_question_matrix_job(
        {
            "mode": "all_bank",
            "dataset_path": "test_reports/targeted.jsonl",
            "corpus_id": "target-corpus",
        }
    )

    assert job["status"] == "completed"
    assert job["dataset_count"] == 1
    assert job["total_questions"] == 1
    assert calls == [("test_reports/targeted.jsonl", dataset_path, {"target-1": 1}, 1)]


def test_question_matrix_job_preserves_failed_answer_row_for_polling(monkeypatch, tmp_path):
    reports = tmp_path / "test_reports"
    reports.mkdir()
    dataset_path = reports / "dataset.jsonl"
    manifest_path = reports / "retrieval_accuracy_question_bank_manifest.json"
    dataset_path.write_text('{"case_id":"case-1","query":"q"}\n', encoding="utf-8")
    manifest_path.write_text(
        ui_server.json.dumps(
            {
                "question_bank": {
                    "datasets": [{"path": "test_reports/dataset.jsonl", "status": "promoted", "total_questions": 1}],
                    "run_exclusions": [],
                }
            }
        ),
        encoding="utf-8",
    )

    class ImmediateThread:
        def __init__(self, target, args, daemon):
            self.target = target
            self.args = args

        def start(self):
            self.target(*self.args)

    def fail_first_answer(job_id, dataset_rel, dataset_path_arg, case_numbers, dataset_index):
        ui_server._update_question_matrix_job(
            job_id,
            current_dataset=dataset_rel,
            current_case_id="case-1",
            current_row_key=f"{dataset_rel}::case-1",
            current_question_number=1,
            current_stage_key="answer",
            returncode=1,
        )
        raise ui_server.MatrixAnswerFailure("Stopped on answer failure at question 1 (case-1): expected_terms_missing")

    monkeypatch.setattr(ui_server, "MANUALS_ROOT", tmp_path)
    monkeypatch.setattr(ui_server, "TEST_REPORTS_DIR", reports)
    monkeypatch.setattr(ui_server, "Thread", ImmediateThread)
    monkeypatch.setattr(ui_server, "_run_answer_matrix_dataset", fail_first_answer)
    ui_server.MATRIX_JOBS.clear()

    job = ui_server._start_question_matrix_job({"mode": "all_bank"})

    assert job["status"] == "failed"
    assert job["stop_on_answer_failure"] is True
    assert job["current_case_id"] == "case-1"
    assert job["current_row_key"] == "test_reports/dataset.jsonl::case-1"
    assert job["current_question_number"] == 1
    assert "expected_terms_missing" in job["error"]
    assert [event["event"] for event in job["events"][:2]] == ["job_queued", "job_started"]
    assert job["events"][-1]["event"] == "job_stopped_on_answer_failure"


def test_question_matrix_retrieval_column_uses_retrieval_only(monkeypatch, tmp_path):
    reports = tmp_path / "test_reports"
    reports.mkdir()
    dataset_path = reports / "dataset.jsonl"
    manifest_path = reports / "retrieval_accuracy_question_bank_manifest.json"
    dataset_path.write_text('{"case_id":"case-1","query":"q"}\n', encoding="utf-8")
    manifest_path.write_text(
        ui_server.json.dumps(
            {
                "question_bank": {
                    "datasets": [{"path": "test_reports/dataset.jsonl", "status": "promoted", "total_questions": 1}],
                    "run_exclusions": [],
                }
            }
        ),
        encoding="utf-8",
    )
    calls = []

    class ImmediateThread:
        def __init__(self, target, args, daemon):
            self.target = target
            self.args = args
            self.daemon = daemon

        def start(self):
            self.target(*self.args)

    class FakeProcess:
        stdout = ['  "case_id": "case-1",\n']

        def wait(self, timeout):
            return 0

    monkeypatch.setattr(ui_server, "MANUALS_ROOT", tmp_path)
    monkeypatch.setattr(ui_server, "TEST_REPORTS_DIR", reports)
    monkeypatch.setattr(ui_server, "Thread", ImmediateThread)
    monkeypatch.setattr(ui_server.subprocess, "Popen", lambda cmd, **kwargs: calls.append((cmd, kwargs)) or FakeProcess())
    ui_server.MATRIX_JOBS.clear()

    job = ui_server._start_question_matrix_job({"mode": "column", "column": "retrieval", "use_model_judge": True})

    assert job["status"] == "completed"
    assert job["response_mode"] == "retrieval_only"
    assert job["use_model_judge"] is False
    assert job["stop_on_answer_failure"] is False
    assert job["current_stage_key"] == "retrieval"
    cmd = calls[0][0]
    assert cmd[cmd.index("--response-mode") + 1] == "retrieval_only"
    assert "--use-llm-answer-judge" not in cmd


def test_question_matrix_retrieval_progress_counts_questions_across_datasets(monkeypatch, tmp_path):
    reports = tmp_path / "test_reports"
    reports.mkdir()
    first = reports / "first.jsonl"
    second = reports / "second.jsonl"
    first.write_text(
        '{"case_id":"first-1","query":"q1"}\n'
        '{"case_id":"first-2","query":"q2"}\n',
        encoding="utf-8",
    )
    second.write_text('{"case_id":"second-1","query":"q3"}\n', encoding="utf-8")
    manifest_path = reports / "retrieval_accuracy_question_bank_manifest.json"
    manifest_path.write_text(
        ui_server.json.dumps(
            {
                "question_bank": {
                    "datasets": [
                        {"path": "test_reports/first.jsonl", "status": "promoted", "total_questions": 2},
                        {"path": "test_reports/second.jsonl", "status": "promoted", "total_questions": 1},
                    ],
                    "run_exclusions": [],
                }
            }
        ),
        encoding="utf-8",
    )

    class ImmediateThread:
        def __init__(self, target, args, daemon):
            self.target = target
            self.args = args

        def start(self):
            self.target(*self.args)

    class FakeProcess:
        def __init__(self, case_id):
            self.stdout = [f'  "case_id": "{case_id}",\n']

        def wait(self, timeout):
            return 0

    process_cases = iter(["first-1", "second-1"])
    monkeypatch.setattr(ui_server, "MANUALS_ROOT", tmp_path)
    monkeypatch.setattr(ui_server, "TEST_REPORTS_DIR", reports)
    monkeypatch.setattr(ui_server, "Thread", ImmediateThread)
    monkeypatch.setattr(ui_server.subprocess, "Popen", lambda cmd, **kwargs: FakeProcess(next(process_cases)))
    ui_server.MATRIX_JOBS.clear()

    job = ui_server._start_question_matrix_job({"mode": "column", "column": "retrieval"})

    assert job["status"] == "completed"
    assert job["completed_datasets"] == 2
    assert job["total_questions"] == 3
    assert job["completed_questions"] == 3


def test_answer_matrix_stops_after_persisting_first_answer_failure(monkeypatch, tmp_path):
    from manuals_rag_evals import retrieval_eval

    reports = tmp_path / "test_reports"
    reports.mkdir()
    dataset_path = reports / "dataset.jsonl"
    cases = [
        {
            "case_id": f"case-{index}",
            "query": f"What voltage does MODEL-{index} use?",
            "source_document_id": "doc-1",
            "document_version_id": "ver-1",
            "source_chunk_id": f"chunk-{index}",
            "source_title": "Manual",
            "source_filename": "manual.pdf",
            "chunk_type": "spec_record",
            "section_path": "Specifications",
            "page_from": index,
            "page_to": index,
            "expected_terms": ["24", "vdc"],
            "expected_snippet": "Power supply voltage: 24 VDC",
            "generation_method": "unit_test",
            "source_metadata": {"product_model": f"MODEL-{index}"},
        }
        for index in (1, 2)
    ]
    dataset_path.write_text("".join(ui_server.json.dumps(case) + "\n" for case in cases), encoding="utf-8")

    monkeypatch.setattr(ui_server, "MANUALS_ROOT", tmp_path)
    monkeypatch.setattr(ui_server, "TEST_REPORTS_DIR", reports)
    monkeypatch.setattr(
        ui_server,
        "_run_query_debug_stream",
        lambda *args, **kwargs: (
            {"answer": {"answer": "12 VDC", "citations": []}, "completed_steps": ["generate_answer"]},
            {"passed": True, "rank": 1},
        ),
    )
    monkeypatch.setattr(ui_server, "_debug_top_results", lambda debug_result: [])
    monkeypatch.setattr(
        retrieval_eval,
        "score_answer_response",
        lambda *args, **kwargs: {"passed": False, "failure_reasons": ["expected_terms_missing"]},
    )
    ui_server.MATRIX_JOBS.clear()
    ui_server.MATRIX_JOBS["matrix-stop"] = {
        "id": "matrix-stop",
        "status": "running",
        "use_model_judge": True,
        "stop_on_answer_failure": True,
        "outputs": [],
        "events": [],
        "live_cells": {},
        "live_results": {},
    }

    with pytest.raises(ui_server.MatrixAnswerFailure, match=r"question 1 .*expected_terms_missing"):
        ui_server._run_answer_matrix_dataset(
            "matrix-stop",
            "test_reports/dataset.jsonl",
            dataset_path,
            {"case-1": 1, "case-2": 2},
            1,
        )

    result_paths = list(reports.glob("retrieval_eval_results_*.jsonl"))
    manifest_paths = list(reports.glob("retrieval_eval_manifest_*.json"))
    assert len(result_paths) == 1
    assert len(ui_server._read_jsonl(result_paths[0])) == 1
    manifest = ui_server._read_json(manifest_paths[0])
    assert manifest["status"] == "stopped_on_answer_failure"
    assert manifest["completed"] is False
    assert manifest["processed_questions"] == 1
    assert manifest["total_questions"] == 2
    assert manifest["failure"]["case_id"] == "case-1"
    assert manifest["failure"]["failure_reasons"] == ["expected_terms_missing"]
    job = ui_server.MATRIX_JOBS["matrix-stop"]
    assert job["current_case_id"] == "case-1"
    assert job["current_row_key"].endswith("::case-1")
    assert job["live_results"][job["current_row_key"]]["answer_evaluation"]["passed"] is False
    assert job["outputs"][0]["partial"] is True
    assert job["events"][-1]["event"] == "answer_failure_stop"
    assert ui_server._result_run_id(result_paths[0]) not in ui_server._completed_result_run_ids()


def test_answer_matrix_stop_gate_also_stops_when_retrieval_blocks_answer(monkeypatch, tmp_path):
    reports = tmp_path / "test_reports"
    reports.mkdir()
    dataset_path = reports / "dataset.jsonl"
    case = {
        "case_id": "case-1",
        "query": "What voltage does MODEL-1 use?",
        "source_document_id": "doc-1",
        "document_version_id": "ver-1",
        "source_chunk_id": "chunk-1",
        "source_title": "Manual",
        "source_filename": "manual.pdf",
        "chunk_type": "spec_record",
        "section_path": "Specifications",
        "page_from": 1,
        "page_to": 1,
        "expected_terms": ["24", "vdc"],
        "expected_snippet": "Power supply voltage: 24 VDC",
        "generation_method": "unit_test",
        "source_metadata": {"product_model": "MODEL-1"},
    }
    dataset_path.write_text(ui_server.json.dumps(case) + "\n", encoding="utf-8")

    monkeypatch.setattr(ui_server, "MANUALS_ROOT", tmp_path)
    monkeypatch.setattr(ui_server, "TEST_REPORTS_DIR", reports)
    monkeypatch.setattr(
        ui_server,
        "_run_query_debug_stream",
        lambda *args, **kwargs: (
            {"answer": {}, "completed_steps": ["retrieve"]},
            {"passed": False, "failure_reasons": ["expected_source_missing"]},
        ),
    )
    monkeypatch.setattr(ui_server, "_debug_top_results", lambda debug_result: [])
    ui_server.MATRIX_JOBS.clear()
    ui_server.MATRIX_JOBS["matrix-retrieval-stop"] = {
        "id": "matrix-retrieval-stop",
        "status": "running",
        "use_model_judge": True,
        "stop_on_answer_failure": True,
        "outputs": [],
        "events": [],
        "live_cells": {},
        "live_results": {},
    }

    with pytest.raises(ui_server.MatrixAnswerFailure, match="expected_source_missing"):
        ui_server._run_answer_matrix_dataset(
            "matrix-retrieval-stop",
            "test_reports/dataset.jsonl",
            dataset_path,
            {"case-1": 1},
            1,
        )

    job = ui_server.MATRIX_JOBS["matrix-retrieval-stop"]
    record = next(iter(job["live_results"].values()))
    assert record["evaluation"]["passed"] is False
    assert record["answer"] == {}
    assert job["outputs"][0]["partial"] is True
    assert job["events"][-1]["event"] == "answer_failure_stop"


def test_answer_matrix_continues_when_stop_on_answer_failure_is_disabled(monkeypatch, tmp_path):
    from manuals_rag_evals import retrieval_eval

    reports = tmp_path / "test_reports"
    reports.mkdir()
    dataset_path = reports / "dataset.jsonl"
    case = {
        "case_id": "case-1",
        "query": "What voltage does MODEL-1 use?",
        "source_document_id": "doc-1",
        "document_version_id": "ver-1",
        "source_chunk_id": "chunk-1",
        "source_title": "Manual",
        "source_filename": "manual.pdf",
        "chunk_type": "spec_record",
        "section_path": "Specifications",
        "page_from": 1,
        "page_to": 1,
        "expected_terms": ["24", "vdc"],
        "expected_snippet": "Power supply voltage: 24 VDC",
        "generation_method": "unit_test",
        "source_metadata": {"product_model": "MODEL-1"},
    }
    dataset_path.write_text(ui_server.json.dumps(case) + "\n", encoding="utf-8")
    monkeypatch.setattr(ui_server, "MANUALS_ROOT", tmp_path)
    monkeypatch.setattr(ui_server, "TEST_REPORTS_DIR", reports)
    monkeypatch.setattr(
        ui_server,
        "_run_query_debug_stream",
        lambda *args, **kwargs: (
            {"answer": {"answer": "12 VDC", "citations": []}, "completed_steps": ["generate_answer"]},
            {"passed": True, "rank": 1},
        ),
    )
    monkeypatch.setattr(ui_server, "_debug_top_results", lambda debug_result: [])
    monkeypatch.setattr(
        retrieval_eval,
        "score_answer_response",
        lambda *args, **kwargs: {"passed": False, "failure_reasons": ["expected_terms_missing"]},
    )
    ui_server.MATRIX_JOBS.clear()
    ui_server.MATRIX_JOBS["matrix-continue"] = {
        "id": "matrix-continue",
        "status": "running",
        "use_model_judge": True,
        "stop_on_answer_failure": False,
        "outputs": [],
        "events": [],
        "live_cells": {},
        "live_results": {},
    }

    ui_server._run_answer_matrix_dataset(
        "matrix-continue",
        "test_reports/dataset.jsonl",
        dataset_path,
        {"case-1": 1},
        1,
    )

    manifest = ui_server._read_json(next(reports.glob("retrieval_eval_manifest_*.json")))
    job = ui_server.MATRIX_JOBS["matrix-continue"]
    assert manifest["status"] == "completed"
    assert manifest["completed"] is True
    assert manifest["processed_questions"] == 1
    assert job["completed_datasets"] == 1
    assert job["returncode"] == 0
    assert job["events"][-1]["event"] == "dataset_completed"


def test_debug_answer_evidence_includes_all_serialized_answer_inputs():
    context_results = [
        {"chunk_id": "split-cause", "content": "Cause: fan is not operating"},
        {"chunk_id": "split-action", "content": "Action: replace CA-F100"},
    ]
    debug_result = {
        "answer_generation_inputs": {
            "samples": [
                context_results[0],
                {
                    "chunk_id": "combined-row",
                    "content": "Cause: fan is not operating; Corrective Action: replace CA-F100",
                },
            ]
        }
    }

    evidence = ui_server._debug_answer_evidence_results(debug_result, context_results)

    assert [item["chunk_id"] for item in evidence] == ["split-cause", "split-action", "combined-row"]


def test_question_matrix_job_uses_visible_generated_questions(monkeypatch, tmp_path):
    reports = tmp_path / "test_reports"
    reports.mkdir()
    official_path = reports / "official.jsonl"
    generated_path = reports / "generated.jsonl"
    manifest_path = reports / "retrieval_accuracy_question_bank_manifest.json"
    view_path = reports / ".question_matrix_question_view.json"
    official_path.write_text('{"case_id":"official-case","query":"official"}\n', encoding="utf-8")
    generated_path.write_text('{"case_id":"generated-case","query":"generated"}\n', encoding="utf-8")
    manifest_path.write_text(
        ui_server.json.dumps(
            {
                "question_bank": {
                    "datasets": [{"path": "test_reports/official.jsonl", "status": "promoted", "total_questions": 1}],
                    "run_exclusions": [],
                }
            }
        ),
        encoding="utf-8",
    )
    view_path.write_text(
        ui_server.json.dumps(
            {
                "hide_bank_questions": True,
                "generated_datasets": [
                    {"path": "test_reports/generated.jsonl", "status": "generated_candidate", "total_questions": 1}
                ],
            }
        ),
        encoding="utf-8",
    )
    calls = []

    class ImmediateThread:
        def __init__(self, target, args, daemon):
            self.target = target
            self.args = args
            self.daemon = daemon

        def start(self):
            self.target(*self.args)

    class FakeProcess:
        stdout = ['{"case_id":"generated-case"}\n']

        def wait(self, timeout):
            return 0

    monkeypatch.setattr(ui_server, "MANUALS_ROOT", tmp_path)
    monkeypatch.setattr(ui_server, "TEST_REPORTS_DIR", reports)
    monkeypatch.setattr(ui_server, "Thread", ImmediateThread)
    monkeypatch.setattr(ui_server.subprocess, "Popen", lambda cmd, **kwargs: calls.append((cmd, kwargs)) or FakeProcess())
    ui_server.MATRIX_JOBS.clear()

    job = ui_server._start_question_matrix_job({"mode": "column", "column": "retrieval"})

    assert job["status"] == "completed"
    assert job["dataset_count"] == 1
    cmd = calls[0][0]
    assert str(generated_path) in cmd
    assert str(official_path) not in cmd


def test_question_matrix_rejects_second_active_job(monkeypatch, tmp_path):
    reports = tmp_path / "test_reports"
    reports.mkdir()
    dataset_path = reports / "dataset.jsonl"
    manifest_path = reports / "retrieval_accuracy_question_bank_manifest.json"
    dataset_path.write_text('{"case_id":"case-1","query":"q"}\n', encoding="utf-8")
    manifest_path.write_text(
        ui_server.json.dumps(
            {
                "question_bank": {
                    "datasets": [{"path": "test_reports/dataset.jsonl", "status": "promoted", "total_questions": 1}],
                    "run_exclusions": [],
                }
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(ui_server, "MANUALS_ROOT", tmp_path)
    monkeypatch.setattr(ui_server, "TEST_REPORTS_DIR", reports)
    ui_server.MATRIX_JOBS.clear()
    ui_server.MATRIX_JOBS["matrix-active"] = {"id": "matrix-active", "status": "running"}

    with pytest.raises(ValueError, match="already running"):
        ui_server._start_question_matrix_job({"mode": "column", "column": "retrieval"})

    ui_server.MATRIX_JOBS.clear()


def test_question_matrix_stop_marks_job_and_terminates_process(monkeypatch, tmp_path):
    class FakeProcess:
        def __init__(self):
            self.terminated = False

        def poll(self):
            return None

        def terminate(self):
            self.terminated = True

    process = FakeProcess()
    reports = tmp_path / "test_reports"
    reports.mkdir()
    monkeypatch.setattr(ui_server, "TEST_REPORTS_DIR", reports)
    ui_server.MATRIX_JOBS.clear()
    ui_server.MATRIX_PROCESSES.clear()
    ui_server.MATRIX_JOBS["matrix-stop-me"] = {"id": "matrix-stop-me", "status": "running"}
    ui_server.MATRIX_PROCESSES["matrix-stop-me"] = process

    job = ui_server._stop_question_matrix_job("matrix-stop-me")

    assert job["status"] == "stopping"
    assert job["cancel_requested"] is True
    assert process.terminated is True
    ui_server.MATRIX_JOBS.clear()
    ui_server.MATRIX_PROCESSES.clear()


def test_question_matrix_stop_recovered_job_by_pid(monkeypatch, tmp_path):
    reports = tmp_path / "test_reports"
    reports.mkdir()
    (reports / ".question_matrix_jobs.json").write_text(
        ui_server.json.dumps(
            {
                "jobs": {
                    "matrix-stop-pid": {
                        "id": "matrix-stop-pid",
                        "status": "running",
                        "pid": 4321,
                        "live_cells": {},
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    killed = []

    monkeypatch.setattr(ui_server, "TEST_REPORTS_DIR", reports)
    monkeypatch.setattr(ui_server, "_pid_is_running", lambda pid: pid == 4321)
    monkeypatch.setattr(ui_server.os, "kill", lambda pid, sig: killed.append((pid, sig)))
    ui_server.MATRIX_JOBS.clear()
    ui_server.MATRIX_PROCESSES.clear()
    monkeypatch.setattr(ui_server, "MATRIX_JOBS_LOADED", False)

    try:
        job = ui_server._stop_question_matrix_job("matrix-stop-pid")
    finally:
        ui_server.MATRIX_JOBS.clear()
        ui_server.MATRIX_PROCESSES.clear()
        ui_server.MATRIX_JOBS_LOADED = True

    assert job["status"] == "stopping"
    assert job["cancel_requested"] is True
    assert killed == [(4321, ui_server.signal.SIGTERM)]


def test_question_matrix_clear_results_deletes_saved_outputs(monkeypatch, tmp_path):
    reports = tmp_path / "test_reports"
    reports.mkdir()
    keep = reports / "retrieval_accuracy_question_bank_manifest.json"
    keep.write_text("{}", encoding="utf-8")
    for filename in (
        "retrieval_eval_results_20260101_000000.jsonl",
        "retrieval_eval_manifest_20260101_000000.json",
        "retrieval_eval_summary_20260101_000000.json",
        "question_matrix_job_matrix-old_events.jsonl",
    ):
        (reports / filename).write_text("{}", encoding="utf-8")
    (reports / ".question_matrix_jobs.json").write_text('{"jobs": {"old": {"status": "completed"}}}', encoding="utf-8")

    monkeypatch.setattr(ui_server, "TEST_REPORTS_DIR", reports)
    ui_server.MATRIX_JOBS.clear()
    ui_server.MATRIX_PROCESSES.clear()
    monkeypatch.setattr(ui_server, "MATRIX_JOBS_LOADED", False)

    try:
        result = ui_server._clear_question_matrix_results()
    finally:
        ui_server.MATRIX_JOBS.clear()
        ui_server.MATRIX_PROCESSES.clear()
        ui_server.MATRIX_JOBS_LOADED = True

    assert result["deleted"] == {"results": 1, "manifests": 1, "summaries": 1, "job_events": 1}
    assert result["total_deleted"] == 4
    assert keep.exists()
    assert not (reports / ".question_matrix_jobs.json").exists()


def test_question_matrix_clear_results_rejects_active_job(monkeypatch, tmp_path):
    reports = tmp_path / "test_reports"
    reports.mkdir()
    monkeypatch.setattr(ui_server, "TEST_REPORTS_DIR", reports)
    ui_server.MATRIX_JOBS.clear()
    ui_server.MATRIX_JOBS["matrix-active"] = {"id": "matrix-active", "status": "running"}
    monkeypatch.setattr(ui_server, "MATRIX_JOBS_LOADED", True)

    try:
        with pytest.raises(ValueError, match="Stop matrix job matrix-active"):
            ui_server._clear_question_matrix_results()
    finally:
        ui_server.MATRIX_JOBS.clear()


def test_question_generation_job_builds_tuned_command(monkeypatch, tmp_path):
    reports = tmp_path / "test_reports"
    reports.mkdir()
    dataset_path = reports / "dataset.jsonl"
    manifest_path = reports / "retrieval_accuracy_question_bank_manifest.json"
    dataset_path.write_text(
        '{"case_id":"case-1","query":"What voltage is required?","source_chunk_id":"chunk-1"}\n',
        encoding="utf-8",
    )
    manifest_path.write_text(
        ui_server.json.dumps(
            {
                "question_bank": {
                    "datasets": [{"path": "test_reports/dataset.jsonl", "status": "exploratory", "total_questions": 1}],
                    "run_exclusions": [],
                }
            }
        ),
        encoding="utf-8",
    )
    calls = []

    class ImmediateThread:
        def __init__(self, target, args, daemon):
            self.target = target
            self.args = args
            self.daemon = daemon

        def start(self):
            self.target(*self.args)

    class FakeProcess:
        stdout = [
            '{"event":"question_generation_model_started","chunk_id":"chunk-1","source_filename":"manual.pdf","snippet_chars":128,"parent_context_chars":64,"context_window_chars":512,"section_context_chars":576}\n',
            '{"event":"question_generation_accepted","chunk_id":"chunk-1","source_filename":"manual.pdf","document_title":"MODEL-1 User Manual","product_model":"MODEL-1","question":"What voltage is required?","accepted_count":1,"snippet_chars":128,"parent_context_chars":64,"context_window_chars":512,"section_context_chars":576}\n',
            '{"case_id":"generated-case"}\n',
            '{"dataset_path":"test_reports/retrieval_eval_dataset_20260828_130000.jsonl"}\n',
        ]

        def wait(self, timeout):
            return 0

    monkeypatch.setattr(ui_server, "MANUALS_ROOT", tmp_path)
    monkeypatch.setattr(ui_server, "TEST_REPORTS_DIR", reports)
    monkeypatch.setattr(ui_server, "Thread", ImmediateThread)
    monkeypatch.setattr(ui_server.subprocess, "Popen", lambda cmd, **kwargs: calls.append((cmd, kwargs)) or FakeProcess())
    ui_server.MATRIX_JOBS.clear()
    monkeypatch.setattr(ui_server, "MATRIX_JOBS_LOADED", True)

    job = ui_server._start_question_generation_job(
        {
            "corpus_id": "rag_canary_ljs8000_docling_20261022_v2",
            "retrieval_task": "single_step_retrieval",
            "multi_step_case_family": "cross_document",
            "max_questions": 12,
            "chunk_offset": 20,
            "chunk_window": 50,
            "questions_per_window": 2,
            "num_ctx": 65536,
            "prompt_guidance": "Prefer realistic technician phrasing.",
            "resume_previous_questions": True,
                "use_llm_generation": True,
        }
    )

    assert job["status"] == "completed"
    assert job["mode"] == "generate_questions"
    assert job["current_dataset"] == "test_reports/retrieval_eval_dataset_20260828_130000.jsonl"
    cmd = calls[0][0]
    assert cmd[cmd.index("--existing-corpus-id") + 1] == "rag_canary_ljs8000_docling_20261022_v2"
    assert cmd[cmd.index("--retrieval-task") + 1] == "single_step_retrieval"
    assert "--multi-step-case-family" not in cmd
    assert cmd[cmd.index("--max-queries") + 1] == "12"
    assert cmd[cmd.index("--generation-chunk-offset") + 1] == "20"
    assert cmd[cmd.index("--generation-chunk-window") + 1] == "50"
    assert cmd[cmd.index("--questions-per-window") + 1] == "2"
    assert cmd[cmd.index("--question-generation-num-ctx") + 1] == "65536"
    assert cmd[cmd.index("--question-generation-timeout-seconds") + 1] == "180"
    assert "--question-generation-guidance" in cmd
    assert "--previous-questions-dataset" in cmd
    assert "--disable-llm-query-generation" not in cmd
    assert "--skip-evaluation" in cmd
    assert job["generation"]["use_llm_generation"] is True
    assert str(dataset_path) in cmd
    assert calls[0][1]["env"]["MANUALS_RAG_EVAL_QUESTION_TRACE"] == "1"
    assert any(event["event"] == "question_generation_accepted" for event in job["events"])
    model_started = next(event for event in job["events"] if event["event"] == "question_generation_model_started")
    assert model_started["snippet_chars"] == 128
    assert model_started["parent_context_chars"] == 64
    assert model_started["context_window_chars"] == 512
    assert model_started["section_context_chars"] == 576
    assert job["generated_question_count"] == 1
    assert job["generated_questions"][0]["question"] == "What voltage is required?"
    assert job["generated_questions"][0]["document_title"] == "MODEL-1 User Manual"
    assert job["generated_questions"][0]["product_model"] == "MODEL-1"
    assert job["generation"]["question_generation_timeout_seconds"] == 180
    assert job["generation"]["corpus_id"] == "rag_canary_ljs8000_docling_20261022_v2"
    assert job["generation"]["method"] == "llm_source_backed_reviewed"


def test_question_generation_rejects_multiple_corpora(monkeypatch, tmp_path):
    reports = tmp_path / "test_reports"
    reports.mkdir()
    monkeypatch.setattr(ui_server, "MANUALS_ROOT", tmp_path)
    monkeypatch.setattr(ui_server, "TEST_REPORTS_DIR", reports)
    ui_server.MATRIX_JOBS.clear()
    monkeypatch.setattr(ui_server, "MATRIX_JOBS_LOADED", True)

    with pytest.raises(ValueError, match="exactly one valid corpus_id"):
        ui_server._start_question_generation_job({"corpus_id": "corpus-a,corpus-b", "max_questions": 5})

    with pytest.raises(ValueError, match="corpus_id is required"):
        ui_server._start_question_generation_job({"corpus_id": "", "max_questions": 5})


def test_question_generation_job_accepts_dedicated_generation_timeout(monkeypatch, tmp_path):
    reports = tmp_path / "test_reports"
    reports.mkdir()
    manifest_path = reports / "retrieval_accuracy_question_bank_manifest.json"
    manifest_path.write_text(
        ui_server.json.dumps({"question_bank": {"datasets": [], "run_exclusions": []}}),
        encoding="utf-8",
    )
    calls = []

    class ImmediateThread:
        def __init__(self, target, args, daemon):
            self.target = target
            self.args = args
            self.daemon = daemon

        def start(self):
            self.target(*self.args)

    class FakeProcess:
        stdout = []

        def wait(self, timeout):
            return 0

    monkeypatch.setattr(ui_server, "MANUALS_ROOT", tmp_path)
    monkeypatch.setattr(ui_server, "TEST_REPORTS_DIR", reports)
    monkeypatch.setattr(ui_server, "Thread", ImmediateThread)
    monkeypatch.setattr(ui_server.subprocess, "Popen", lambda cmd, **kwargs: calls.append((cmd, kwargs)) or FakeProcess())
    ui_server.MATRIX_JOBS.clear()
    monkeypatch.setattr(ui_server, "MATRIX_JOBS_LOADED", True)

    job = ui_server._start_question_generation_job(
        {
            "retrieval_task": "single_step_retrieval",
            "per_query_timeout_seconds": 60,
            "question_generation_timeout_seconds": 240,
        }
    )

    cmd = calls[0][0]
    assert cmd[cmd.index("--per-query-timeout-seconds") + 1] == "60"
    assert cmd[cmd.index("--question-generation-timeout-seconds") + 1] == "240"
    assert job["generation"]["question_generation_timeout_seconds"] == 240


def test_question_matrix_clear_questions_shows_bank_and_preserves_files(monkeypatch, tmp_path):
    reports = tmp_path / "test_reports"
    reports.mkdir()
    generated = reports / "retrieval_eval_dataset_20260828_130000.jsonl"
    curated = reports / "retrieval_accuracy_question_bank_20260828_130000.jsonl"
    manifest_listed_dataset = reports / "retrieval_eval_dataset_20260824_062714.jsonl"
    generated.write_text("{}", encoding="utf-8")
    curated.write_text('{"case_id":"case-1","query":"old question"}\n', encoding="utf-8")
    manifest_listed_dataset.write_text('{"case_id":"case-2","query":"bank question"}\n', encoding="utf-8")
    (reports / "retrieval_accuracy_question_bank_manifest.json").write_text(
        ui_server.json.dumps(
            {
                "question_bank": {
                    "total_questions": 2,
                    "datasets": [
                        {"path": "test_reports/retrieval_accuracy_question_bank_20260828_130000.jsonl", "status": "exploratory", "total_questions": 1},
                        {"path": "test_reports/retrieval_eval_dataset_20260824_062714.jsonl", "status": "exploratory", "total_questions": 1},
                    ],
                }
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(ui_server, "MANUALS_ROOT", tmp_path)
    monkeypatch.setattr(ui_server, "TEST_REPORTS_DIR", reports)
    ui_server.MATRIX_JOBS.clear()
    ui_server.MATRIX_JOBS["matrix-generate-old"] = {
        "id": "matrix-generate-old",
        "status": "completed",
        "mode": "generate_questions",
        "generated_questions": [{"question": "Generated stale question?"}],
        "generated_question_count": 1,
        "current_dataset": "test_reports/retrieval_eval_dataset_20260828_130000.jsonl",
    }
    monkeypatch.setattr(ui_server, "MATRIX_JOBS_LOADED", True)

    result = ui_server._clear_question_matrix_generated_questions()
    payload = ui_server._build_question_matrix()

    assert result["total_deleted"] == 1
    assert result["deleted"]["generated_question_job_snapshots"] == 1
    assert result["hide_bank_questions"] is False
    assert not generated.exists()
    assert curated.exists()
    assert manifest_listed_dataset.exists()
    assert payload["loaded_questions"] == 2
    assert payload["question_view"]["hide_bank_questions"] is False
    assert ui_server.MATRIX_JOBS.get("matrix-generate-old", {}).get("generated_questions") == []
    assert ui_server.MATRIX_JOBS.get("matrix-generate-old", {}).get("generated_question_count") == 0
    ui_server.MATRIX_JOBS.clear()


def test_question_matrix_reset_bank_moves_manifest_datasets(monkeypatch, tmp_path):
    reports = tmp_path / "test_reports"
    reports.mkdir()
    bank_one = reports / "bank_one.jsonl"
    bank_two = reports / "bank_two.jsonl"
    generated = reports / "retrieval_eval_dataset_20260828_130000.jsonl"
    bank_one.write_text('{"case_id":"case-1","query":"bank one"}\n', encoding="utf-8")
    bank_two.write_text('{"case_id":"case-2","query":"bank two"}\n', encoding="utf-8")
    generated.write_text('{"case_id":"generated","query":"generated"}\n', encoding="utf-8")
    manifest_path = reports / "retrieval_accuracy_question_bank_manifest.json"
    manifest_path.write_text(
        ui_server.json.dumps(
            {
                "question_bank": {
                    "total_questions": 2,
                    "single_step_questions": 1,
                    "multi_step_questions": 1,
                    "datasets": [
                        {"path": "test_reports/bank_one.jsonl", "status": "exploratory", "total_questions": 1},
                        {"path": "test_reports/bank_two.jsonl", "status": "promoted", "total_questions": 1},
                    ],
                    "run_exclusions": [{"run_id": "old"}],
                },
                "run_exclusions": [{"run_id": "old"}],
            }
        ),
        encoding="utf-8",
    )
    (reports / ".question_matrix_question_view.json").write_text(
        ui_server.json.dumps(
            {
                "hide_bank_questions": True,
                "generated_datasets": [
                    {"path": "test_reports/retrieval_eval_dataset_20260828_130000.jsonl", "status": "generated_candidate"}
                ],
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(ui_server, "MANUALS_ROOT", tmp_path)
    monkeypatch.setattr(ui_server, "TEST_REPORTS_DIR", reports)
    ui_server.MATRIX_JOBS.clear()
    monkeypatch.setattr(ui_server, "MATRIX_JOBS_LOADED", True)

    result = ui_server._reset_question_matrix_bank()
    manifest = ui_server._read_json(manifest_path)
    payload = ui_server._build_question_matrix()

    assert result["total_moved"] == 2
    assert not bank_one.exists()
    assert not bank_two.exists()
    assert generated.exists()
    backup_dir = tmp_path / result["backup_dir"]
    assert (backup_dir / "test_reports" / "bank_one.jsonl").exists()
    assert (backup_dir / "test_reports" / "bank_two.jsonl").exists()
    assert (tmp_path / result["manifest_backup"]).exists()
    assert manifest["question_bank"]["datasets"] == []
    assert manifest["question_bank"]["total_questions"] == 0
    assert manifest["question_bank"]["single_step_questions"] == 0
    assert manifest["question_bank"]["multi_step_questions"] == 0
    assert manifest["question_bank"]["run_exclusions"] == []
    assert manifest["run_exclusions"] == []
    assert payload["loaded_questions"] == 0
    assert payload["question_view"]["hide_bank_questions"] is False
    assert payload["question_view"]["generated_datasets"] == []


def test_question_matrix_blanks_answer_steps_after_retrieval_failure():
    cells = ui_server._build_row_cells(
        {
            "case": {
                "source_document_id": "doc-1",
                "source_chunk_id": "chunk-1",
            },
            "query_debug_result": {
                "completed_steps": [
                    "classify_query",
                    "build_filters",
                    "run_dense_search",
                    "assemble_context",
                    "judge_answer_inputs",
                    "summarize_answer_inputs",
                    "generate_answer",
                ]
            },
            "evaluation": {
                "passed": False,
                "failure_category": "expected_evidence_missing",
                "metadata_document_selection": {"attempted": True, "passed": True, "rank": 1},
            },
            "answer_evaluation": {"passed": True, "expected_document_used": True},
        }
    )

    assert cells["query_classify"]["status"] == "pass"
    assert cells["retrieval"]["status"] == "fail"
    assert cells["relevance"]["status"] == "blank"
    assert cells["summaries"]["status"] == "blank"
    assert cells["generation"]["status"] == "blank"
    assert cells["answer"]["status"] == "blank"


def test_question_matrix_labels_stage_target_retention():
    cells = ui_server._build_row_cells(
        {
            "case": {
                "source_document_id": "doc-expected",
                "source_chunk_id": "chunk-expected",
            },
            "query_debug_result": {
                "completed_steps": [
                    "classify_query",
                    "build_filters",
                    "run_dense_search",
                    "run_sparse_search",
                    "fuse_results",
                    "assemble_context",
                ],
                "stages": [
                    {"name": "run_dense_search", "samples": [{"source_document_id": "doc-expected", "chunk_id": "chunk-other"}]},
                    {"name": "run_sparse_search", "samples": [{"source_document_id": "doc-other", "chunk_id": "chunk-other"}]},
                    {"name": "fuse_results", "samples": [{"source_document_id": "doc-other", "chunk_id": "chunk-other"}]},
                    {"name": "assemble_context", "samples": [{"source_document_id": "doc-other", "chunk_id": "chunk-other"}]},
                ],
            },
            "evaluation": {
                "passed": False,
                "failure_category": "ranking_or_context_loss",
                "metadata_document_selection": {"attempted": False},
            },
        }
    )

    assert cells["query_classify"]["label"] == "DONE"
    assert cells["filters"]["label"] == "SET"
    assert cells["dense"]["label"] == "DOC_ONLY"
    assert cells["dense"]["status"] == "fail"
    assert cells["sparse"]["label"] == "DROPPED"
    assert cells["fuse"]["label"] == "NO"
    assert cells["retrieval"]["label"] == "FAIL"


def test_question_matrix_retrieval_requires_expected_chunk_when_chunk_target_exists():
    cells = ui_server._build_row_cells(
        {
            "case": {
                "source_document_id": "doc-expected",
                "source_chunk_id": "chunk-expected",
                "page_from": 7,
                "page_to": 7,
            },
            "query_debug_result": {
                "completed_steps": [
                    "classify_query",
                    "build_filters",
                    "run_sparse_search",
                    "fuse_results",
                    "rerank_results",
                    "assemble_context",
                ],
                "stages": [
                    {"name": "run_sparse_search", "samples": [{"source_document_id": "doc-expected", "chunk_id": "chunk-other", "pages": [3]}]},
                    {"name": "fuse_results", "samples": [{"source_document_id": "doc-expected", "chunk_id": "chunk-other", "pages": [3]}]},
                    {"name": "rerank_results", "samples": [{"source_document_id": "doc-expected", "chunk_id": "chunk-other", "pages": [3]}]},
                    {"name": "assemble_context", "samples": [{"source_document_id": "doc-expected", "chunk_id": "chunk-other", "pages": [3]}]},
                ],
            },
            "evaluation": {
                "passed": False,
                "failure_category": "ranking_or_context_loss",
                "candidate_recall": True,
                "metadata_document_selection": {"attempted": False},
            },
        }
    )

    assert cells["assemble"]["label"] == "DOC_ONLY"
    assert cells["retrieval"]["status"] == "fail"
    assert cells["retrieval"]["label"] == "FAIL"
    assert cells["relevance"]["status"] == "blank"


def test_react_controller_evidence_uses_nested_primary_tool_evidence_for_contract():
    case = RetrievalEvalCase(
        case_id="ljs8000-baud-rates",
        query="What baud rates are available for the LJ-S8000 RS-232C interface?",
        source_document_id="doc-lj-s8000",
        document_version_id="version-lj-s8000",
        source_chunk_id="chunk-baud-rates",
        source_title="LJ-S8000 Series User's Manual",
        source_filename="manual.pdf",
        chunk_type="spec_record",
        section_path="3 Change the settings as necessary.",
        page_from=249,
        page_to=249,
        expected_terms=["select", "232c", "interface", "9600"],
        expected_snippet="Select the baud rate for the RS: 232C interface from 9600",
        generation_method="unit",
        source_metadata={},
        evaluation_contract_enabled=True,
        expected_evidence=[
            {
                "chunk_id": "chunk-baud-rates",
                "source_document_id": "doc-lj-s8000",
                "document_version_id": "version-lj-s8000",
                "field": "spec_record",
                "snippet": "Select the baud rate for the RS: 232C interface from 9600",
                "expected_terms": ["select", "232c", "interface", "9600"],
            }
        ],
        require_provenance=True,
        min_recall_at_k=1.0,
    )
    controller_result = {
        "used_documents": [
            {
                "document_id": "doc-lj-s8000",
                "version": "version-lj-s8000",
                "pages": [249],
            }
        ],
        "related_evidence": [
            {
                "chunk_id": "supporting-chunk",
                "source_document_id": "doc-lj-s8000",
                "document_version_id": "version-lj-s8000",
                "pages": [486],
                "content_excerpt": "Unrelated RS-232C error information.",
            }
        ],
        "debug_final_decision_context": {
            "tool_observations": [
                {
                    "result": {
                        "evidence_results": [
                            {
                                "chunk_id": "chunk-baud-rates",
                                "source_document_id": "doc-lj-s8000",
                                "document_version_id": "version-lj-s8000",
                                "pages": [249],
                                "content": "Select the baud rate for the RS: 232C interface from 9600 (initial configuration value) or from 19200, 38400, 57600, 115200 and 230400 (bps).",
                            }
                        ]
                    }
                }
            ]
        },
    }

    evidence = ui_server._react_controller_evidence(controller_result)
    evaluation = score_evidence_contract(case, evidence)

    assert evidence[0]["chunk_id"] == "chunk-baud-rates"
    assert evaluation["passed"] is True


def test_question_matrix_trusts_completed_saved_retrieval_evaluation_without_live_trace():
    cells = ui_server._build_row_cells(
        {
            "case": {
                "source_document_id": "doc-expected",
                "source_chunk_id": "chunk-expected",
            },
            "evaluation": {
                "passed": True,
                "rank": 2,
                "candidate_recall": True,
                "metadata_document_selection": {"attempted": True, "passed": True, "rank": 1},
            },
            "answer_evaluation": {
                "passed": True,
                "expected_document_used": True,
                "citation_fidelity": {"checked": True, "passed": True, "checked_quote_count": 0},
                "term_check": {"passed": True},
            },
        }
    )

    assert cells["retrieval"] == {
        "status": "pass",
        "detail": "completed saved evaluation; rank 2",
        "label": "PASS",
    }
    assert cells["answer"]["status"] == "pass"


def test_question_matrix_accepts_scored_equivalent_evidence_without_exact_anchor():
    cells = ui_server._build_row_cells(
        {
            "case": {
                "source_document_id": "doc-expected",
                "source_chunk_id": "chunk-expected",
                "page_from": 7,
                "page_to": 7,
            },
            "query_debug_result": {
                "completed_steps": ["assemble_context"],
                "stages": [
                    {
                        "name": "assemble_context",
                        "samples": [
                            {
                                "source_document_id": "doc-expected",
                                "chunk_id": "equivalent-answer-chunk",
                                "pages": [9],
                            }
                        ],
                    }
                ],
            },
            "evaluation": {
                "passed": True,
                "match_reason": "same_document_snippet_evidence",
                "candidate_recall": True,
                "metadata_document_selection": {"attempted": False},
            },
        }
    )

    assert cells["assemble"]["label"] == "DOC_ONLY"
    assert cells["retrieval"]["status"] == "pass"
    assert cells["retrieval"]["label"] == "EQUIV"


def test_question_matrix_retrieval_passes_when_expected_page_reaches_context():
    cells = ui_server._build_row_cells(
        {
            "case": {
                "source_document_id": "doc-expected",
                "source_chunk_id": "chunk-expected",
                "page_from": 12,
                "page_to": 12,
            },
            "query_debug_result": {
                "completed_steps": [
                    "classify_query",
                    "build_filters",
                    "run_dense_search",
                    "fuse_results",
                    "rerank_results",
                    "assemble_context",
                ],
                "stages": [
                    {"name": "run_dense_search", "samples": [{"source_document_id": "doc-expected", "chunk_id": "chunk-other", "pages": [12]}]},
                    {"name": "fuse_results", "samples": [{"source_document_id": "doc-expected", "chunk_id": "chunk-other", "pages": [12]}]},
                    {"name": "rerank_results", "samples": [{"source_document_id": "doc-expected", "chunk_id": "chunk-other", "pages": [12]}]},
                    {"name": "assemble_context", "samples": [{"source_document_id": "doc-expected", "chunk_id": "chunk-other", "pages": [12]}]},
                ],
            },
            "evaluation": {
                "passed": True,
                "match_reason": "same_page_evidence",
                "candidate_recall": True,
                "metadata_document_selection": {"attempted": False},
            },
        }
    )

    assert cells["dense"]["status"] == "pass"
    assert cells["dense"]["label"] == "YES"
    assert cells["rerank"]["status"] == "pass"
    assert "page" in cells["rerank"]["detail"]
    assert cells["assemble"]["status"] == "pass"
    assert cells["retrieval"]["status"] == "pass"
    assert cells["retrieval"]["label"] == "PASS"


def test_question_matrix_blocks_answer_steps_when_context_retention_fails():
    cells = ui_server._build_row_cells(
        {
            "case": {
                "source_document_id": "doc-expected",
                "source_chunk_id": "chunk-expected",
            },
            "query_debug_result": {
                "completed_steps": [
                    "classify_query",
                    "build_filters",
                    "run_sparse_search",
                    "fuse_results",
                    "rerank_results",
                    "assemble_context",
                    "judge_answer_inputs",
                    "summarize_answer_inputs",
                    "generate_answer",
                ],
                "stages": [
                    {"name": "run_sparse_search", "samples": [{"source_document_id": "doc-expected", "chunk_id": "chunk-expected"}]},
                    {"name": "fuse_results", "samples": [{"source_document_id": "doc-expected", "chunk_id": "chunk-expected"}]},
                    {"name": "rerank_results", "samples": [{"source_document_id": "doc-expected", "chunk_id": "chunk-expected"}]},
                    {"name": "assemble_context", "samples": [{"source_document_id": "wrong-doc", "chunk_id": "wrong-chunk"}]},
                ],
            },
            "evaluation": {
                "passed": True,
                "candidate_recall": True,
                "metadata_document_selection": {"attempted": False},
            },
            "answer_evaluation": {
                "passed": True,
                "expected_document_used": True,
                "citation_fidelity": {"checked": True, "passed": True, "checked_quote_count": 1},
                "term_check": {"passed": True},
            },
        }
    )

    assert cells["retrieval"]["status"] == "fail"
    assert cells["retrieval"]["label"] == "FAIL"
    for key in ("relevance", "summaries", "generation", "answer_docs", "citations", "terms", "answer"):
        assert cells[key]["status"] == "blank"
        assert "blocked" in cells[key]["detail"]


def test_question_matrix_populates_answer_cells_after_answer_doc_failure():
    cells = ui_server._build_row_cells(
        {
            "case": {
                "source_document_id": "doc-expected",
                "source_chunk_id": "chunk-expected",
            },
            "query_debug_result": {
                "completed_steps": [
                    "classify_query",
                    "build_filters",
                    "run_sparse_search",
                    "fuse_results",
                    "rerank_results",
                    "assemble_context",
                    "judge_answer_inputs",
                    "summarize_answer_inputs",
                    "generate_answer",
                ],
                "stages": [
                    {"name": "run_sparse_search", "samples": [{"source_document_id": "doc-expected", "chunk_id": "chunk-expected"}]},
                    {"name": "fuse_results", "samples": [{"source_document_id": "doc-expected", "chunk_id": "chunk-expected"}]},
                    {"name": "rerank_results", "samples": [{"source_document_id": "doc-expected", "chunk_id": "chunk-expected"}]},
                    {"name": "assemble_context", "samples": [{"source_document_id": "doc-expected", "chunk_id": "chunk-expected"}]},
                ],
            },
            "evaluation": {
                "passed": True,
                "metadata_document_selection": {"attempted": False},
            },
            "answer_evaluation": {
                "passed": False,
                "expected_document_used": False,
                "missing_document_ids": ["doc-expected"],
                "citation_fidelity": {"checked": True, "passed": False, "checked_quote_count": 0},
                "term_check": {"passed": False},
                "failure_reasons": ["insufficient_evidence", "expected_document_not_cited_or_used"],
            },
        }
    )

    assert cells["answer_docs"]["status"] == "fail"
    assert cells["citations"]["status"] == "fail"
    assert cells["terms"]["status"] == "fail"
    assert cells["answer"]["status"] == "fail"


def test_question_matrix_live_result_preserves_answer_detail(tmp_path, monkeypatch):
    reports = tmp_path / "test_reports"
    reports.mkdir()
    monkeypatch.setattr(ui_server, "TEST_REPORTS_DIR", reports)
    ui_server.MATRIX_JOBS.clear()
    ui_server.MATRIX_JOBS["matrix-live"] = {
        "id": "matrix-live",
        "status": "running",
        "live_cells": {},
        "live_results": {},
    }

    record = {
        "evaluation": {"passed": True},
        "answer": {
            "answer": "Set Height Number Format to Decimal.",
            "citations": [{"document_id": "doc-1", "chunk_id": "chunk-1"}],
        },
        "answer_evaluation": {
            "passed": False,
            "failure_reasons": ["expected_terms_missing"],
            "term_check": {
                "passed": False,
                "llm_judged": True,
                "llm_required_information": {
                    "checked": True,
                    "passed": False,
                    "reason": "The answer omitted the expected numeric format value.",
                },
            },
        },
        "query_debug_result": {"completed_steps": ["generate_answer"]},
    }

    ui_server._update_question_matrix_live_result("matrix-live", "case-1", record)

    live_result = ui_server.MATRIX_JOBS["matrix-live"]["live_results"]["case-1"]
    assert live_result["answer"]["answer"] == "Set Height Number Format to Decimal."
    assert live_result["answer_evaluation"]["term_check"]["llm_judged"] is True
    assert live_result["answer_evaluation"]["term_check"]["llm_required_information"]["checked"] is True
    ui_server.MATRIX_JOBS.clear()


def test_matrix_retrieval_evaluation_requires_evidence_when_context_retained():
    normalized = ui_server._matrix_retrieval_evaluation(
        {
            "passed": False,
            "failure_category": "ranking_or_context_loss",
            "failure_reasons": ["expected evidence missing"],
            "candidate_recall": True,
        },
        {
            "status": "pass",
            "label": "PASS",
            "detail": "Expected document retained in final context",
        },
    )

    assert normalized["passed"] is False
    assert normalized["retention_passed"] is True
    assert normalized["evidence_passed"] is False
    assert normalized["evidence_failure_category"] == "ranking_or_context_loss"
    assert normalized["failure_category"] == "ranking_or_context_loss"


def test_matrix_retrieval_evaluation_blocks_answers_when_context_missing():
    normalized = ui_server._matrix_retrieval_evaluation(
        {"passed": True, "candidate_recall": True},
        {
            "status": "fail",
            "label": "FAIL",
            "detail": "Expected document missing from final context",
        },
    )

    assert normalized["passed"] is False
    assert normalized["retention_passed"] is False
    assert normalized["failure_category"] == "retrieval_context_missing"
    assert normalized["failure_reasons"] == ["Expected document missing from final context"]


def test_question_matrix_does_not_fail_stages_when_samples_were_not_recorded():
    cells = ui_server._build_row_cells(
        {
            "case": {
                "source_document_id": "doc-expected",
                "source_chunk_id": "chunk-expected",
            },
            "query_debug_result": {
                "completed_steps": [
                    "classify_query",
                    "build_filters",
                    "run_dense_search",
                    "run_sparse_search",
                    "fuse_results",
                    "rerank_results",
                    "assemble_context",
                ],
            },
            "evaluation": {
                "passed": True,
                "metadata_document_selection": {"attempted": False},
            },
        }
    )

    assert cells["dense"]["status"] == "blank"
    assert cells["assemble"]["status"] == "blank"
    assert cells["retrieval"]["status"] == "pass"


def test_question_type_identifies_multi_step_and_multi_document_cases():
    multi_step = ui_server._question_type(
        {
            "retrieval_task": "multi_step_retrieval",
            "source_document_id": "doc-1",
            "expected_evidence": [
                {"chunk_id": "error", "expected_terms": ["error"]},
                {"chunk_id": "action", "expected_terms": ["action"]},
            ],
        }
    )
    multi_doc = ui_server._question_type(
        {
            "retrieval_task": "multi_step_retrieval",
            "generation_method": "cross_document_same_field_evidence",
            "source_document_id": "doc-1",
            "expected_evidence": [
                {"chunk_id": "left", "source_document_id": "doc-1", "expected_terms": ["24"]},
                {"chunk_id": "right", "source_document_id": "doc-2", "expected_terms": ["24"]},
            ],
        }
    )

    assert multi_step["label"] == "Multi-step"
    assert multi_step["multi_step"] is True
    assert multi_step["multi_document"] is False
    assert multi_step["expected_evidence_count"] == 2
    assert multi_doc["label"] == "Multi-doc"
    assert multi_doc["multi_document"] is True
    assert multi_doc["expected_document_count"] == 2


def test_query_debug_stream_stops_after_failed_retrieval(monkeypatch, tmp_path):
    case = RetrievalEvalCase(
        case_id="case-1",
        query="What voltage does MODEL-1 use?",
        source_document_id="doc-1",
        document_version_id="ver-1",
        source_chunk_id="chunk-1",
        source_title="Manual",
        source_filename="manual.pdf",
        chunk_type="spec_record",
        section_path="Specifications",
        page_from=1,
        page_to=1,
        expected_terms=["24", "vdc"],
        expected_snippet="Power supply voltage: 24 VDC",
        generation_method="unit_test",
        source_metadata={"product_model": "MODEL-1"},
    )
    events = [
        {"event": "step_started", "step": "classify_query"},
        {"event": "step_completed", "step": "classify_query", "completed_steps": ["classify_query"], "step_timings_ms": {"classify_query": 1}, "payload": {}},
        {
            "event": "step_completed",
            "step": "assemble_context",
            "completed_steps": ["classify_query", "assemble_context"],
            "step_timings_ms": {"classify_query": 1, "assemble_context": 2},
            "payload": {
                "samples": [
                    {
                        "chunk_id": "wrong-chunk",
                        "source_document_id": "wrong-doc",
                        "content": "Power supply voltage: 12 VDC",
                    }
                ]
            },
        },
        {"event": "step_started", "step": "generate_answer"},
    ]

    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, traceback):
            return False

        def __iter__(self):
            for event in events:
                yield (ui_server.json.dumps(event) + "\n").encode("utf-8")

    monkeypatch.setattr(ui_server, "urlopen", lambda request, timeout: FakeResponse())
    reports = tmp_path / "test_reports"
    reports.mkdir()
    monkeypatch.setattr(ui_server, "TEST_REPORTS_DIR", reports)
    ui_server.MATRIX_JOBS.clear()
    ui_server.MATRIX_JOBS["matrix-early"] = {"id": "matrix-early", "status": "running", "live_cells": {}}

    debug_result, evaluation = ui_server._run_query_debug_stream(
        "matrix-early",
        "case-1",
        1,
        case.query,
        eval_case=case,
    )

    assert evaluation["passed"] is False
    assert debug_result["early_stopped"] is True
    assert debug_result["answer"] == {}
    assert "generate_answer" not in debug_result["completed_steps"]
    assert ui_server.MATRIX_JOBS["matrix-early"]["live_cells"]["case-1"]["assemble"]["status"] == "fail"
    assert ui_server.MATRIX_JOBS["matrix-early"]["live_cells"]["case-1"]["assemble"]["label"] == "NO"
    assert ui_server.MATRIX_JOBS["matrix-early"]["live_cells"]["case-1"]["retrieval"]["status"] == "fail"
    assert ui_server.MATRIX_JOBS["matrix-early"]["events"][-1]["event"] == "retrieval_scored"
    ui_server.MATRIX_JOBS.clear()


def test_query_debug_stream_preserves_accumulated_stage_samples(monkeypatch, tmp_path):
    case = RetrievalEvalCase(
        case_id="case-1",
        query="What voltage does MODEL-1 use?",
        source_document_id="doc-1",
        document_version_id="ver-1",
        source_chunk_id="chunk-1",
        source_title="Manual",
        source_filename="manual.pdf",
        chunk_type="spec_record",
        section_path="Specifications",
        page_from=1,
        page_to=1,
        expected_terms=["24", "vdc"],
        expected_snippet="Power supply voltage: 24 VDC",
        generation_method="unit_test",
        source_metadata={"product_model": "MODEL-1"},
    )
    events = [
        {
            "event": "step_completed",
            "step": "assemble_context",
            "completed_steps": ["assemble_context"],
            "step_timings_ms": {"assemble_context": 2},
            "payload": {
                "samples": [
                    {
                        "chunk_id": "chunk-1",
                        "source_document_id": "doc-1",
                        "content": "Power supply voltage: 24 VDC",
                    }
                ]
            },
        },
        {
            "event": "run_completed",
            "result": {
                "answer": {"text": "24 VDC"},
                "completed_steps": ["generate_answer"],
                "stages": [{"name": "generate_answer", "samples": []}],
            },
        },
    ]

    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, traceback):
            return False

        def __iter__(self):
            for event in events:
                yield (ui_server.json.dumps(event) + "\n").encode("utf-8")

    monkeypatch.setattr(ui_server, "urlopen", lambda request, timeout: FakeResponse())
    reports = tmp_path / "test_reports"
    reports.mkdir()
    monkeypatch.setattr(ui_server, "TEST_REPORTS_DIR", reports)
    ui_server.MATRIX_JOBS.clear()
    ui_server.MATRIX_JOBS["matrix-stream"] = {"id": "matrix-stream", "status": "running", "live_cells": {}}

    debug_result, evaluation = ui_server._run_query_debug_stream(
        "matrix-stream",
        "case-1",
        1,
        case.query,
        eval_case=case,
    )

    assert evaluation is None
    assert debug_result["completed_steps"] == ["assemble_context"]
    assert debug_result["step_timings_ms"] == {"assemble_context": 2}
    assert debug_result["matrix_retrieval_evaluation"]["passed"] is True
    assert debug_result["stages"][0]["name"] == "assemble_context"
    assert len(debug_result["stages"]) == 1
    assert debug_result["stages"][0]["samples"][0]["source_document_id"] == "doc-1"
    assert ui_server.MATRIX_JOBS["matrix-stream"]["live_cells"]["case-1"]["retrieval"]["status"] == "pass"
    assert any(event["event"] == "retrieval_scored" for event in ui_server.MATRIX_JOBS["matrix-stream"]["events"])
    assert any(event["event"] == "query_stream_completed" for event in ui_server.MATRIX_JOBS["matrix-stream"]["events"])
    ui_server.MATRIX_JOBS.clear()


def test_api_proxy_keeps_manuals_rag_same_origin(monkeypatch):
    upstream = _serve(UpstreamHandler)
    monkeypatch.setattr(ui_server, "API_BASE", f"http://127.0.0.1:{upstream.server_port}")
    httpd = _serve(UiHandler)
    try:
        with urlopen(f"http://127.0.0.1:{httpd.server_port}/api/debug/documents?limit=1", timeout=5) as response:
            assert response.status == 200
            assert response.headers["Cache-Control"] == "no-store, no-cache, must-revalidate, max-age=0"
            assert response.read() == b'{"ok":true}'
    finally:
        httpd.shutdown()
        upstream.shutdown()


def test_api_proxy_supports_head_requests(monkeypatch):
    upstream = _serve(UpstreamHandler)
    monkeypatch.setattr(ui_server, "API_BASE", f"http://127.0.0.1:{upstream.server_port}")
    httpd = _serve(UiHandler)
    try:
        request = Request(f"http://127.0.0.1:{httpd.server_port}/api/health", method="HEAD")
        with urlopen(request, timeout=5) as response:
            assert response.status == 204
            assert response.headers["X-Upstream"] == "head-ok"
            assert response.read() == b""
    finally:
        httpd.shutdown()
        upstream.shutdown()


def test_api_proxy_reports_upstream_failures_as_json_502(monkeypatch):
    monkeypatch.setattr(ui_server, "API_BASE", "http://127.0.0.1:9")
    httpd = _serve(UiHandler)
    try:
        try:
            urlopen(f"http://127.0.0.1:{httpd.server_port}/api/debug/documents", timeout=5)
        except HTTPError as error:
            assert error.code == 502
            assert error.headers["Content-Type"] == "application/json"
            payload = loads(error.read())
            assert payload["detail"] == "The upstream API is unavailable."
        else:
            raise AssertionError("Expected proxy failure")
    finally:
        httpd.shutdown()


def test_api_proxy_checks_ingestion_pause_before_reading_upload_body(monkeypatch):
    class PausedResponse:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def read(self, _size=-1):
            return b'{"schema":"manuals_rag_ingestion_admission_v1","paused":true}'

    class ForbiddenBody:
        def read(self, _size=-1):
            pytest.fail("paused UI proxy must not consume multipart bytes")

    monkeypatch.setattr(ui_server, "urlopen", lambda request, timeout: PausedResponse())
    handler = object.__new__(ui_server.ManualsRagUiHandler)
    handler.path = "/api/documents/upload"
    handler.command = "POST"
    handler.headers = {"Content-Length": "1048576", "Content-Type": "multipart/form-data"}
    handler.rfile = ForbiddenBody()
    rejected = []
    handler._send_json_error = lambda status, detail, **_kwargs: rejected.append((status, detail))

    handler._proxy()

    assert rejected == [(503, "Ingestion admission is paused or unavailable.")]


def test_ui_ingestion_preflight_fails_closed_on_unavailable_or_malformed_state(monkeypatch):
    monkeypatch.setattr(
        ui_server,
        "urlopen",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(ui_server.URLError("unavailable")),
    )
    assert ui_server._upstream_ingestion_admission_is_open("Bearer test") is False


def test_api_proxy_retries_safe_requests_after_upstream_disconnect(monkeypatch):
    attempts = []

    class FakeResponse:
        status = 200
        headers = {"Content-Type": "application/json"}

        def __init__(self):
            self._read = False

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, traceback):
            return False

        def read(self, size=-1):
            if self._read:
                return b""
            self._read = True
            return b'{"ok":true}'

    def flaky_urlopen(request, timeout):
        attempts.append(request.full_url)
        if len(attempts) == 1:
            raise RemoteDisconnected("Remote end closed connection without response")
        return FakeResponse()

    monkeypatch.setattr(ui_server, "urlopen", flaky_urlopen)
    monkeypatch.setattr(ui_server.time, "sleep", lambda _: None)
    httpd = _serve(UiHandler)
    try:
        with urlopen(f"http://127.0.0.1:{httpd.server_port}/api/debug/ingestion-status?limit=80", timeout=5) as response:
            assert response.status == 200
            assert response.read() == b'{"ok":true}'
        assert len(attempts) == 2
    finally:
        httpd.shutdown()


def test_api_proxy_flushes_ndjson_stream_lines(monkeypatch):
    upstream = _serve(StreamingUpstreamHandler)
    monkeypatch.setattr(ui_server, "API_BASE", f"http://127.0.0.1:{upstream.server_port}")
    httpd = _serve(UiHandler)
    try:
        request = Request(
            f"http://127.0.0.1:{httpd.server_port}/api/eval/end-to-end-stream?sample_limit=5",
            data=b'{"corpus_ids":["corpus"]}',
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        started = monotonic()
        with urlopen(request, timeout=5) as response:
            assert response.status == 200
            assert response.headers["Content-Type"] == "application/x-ndjson"
            first_line = response.readline()
            elapsed = monotonic() - started
            second_line = response.readline()

        assert elapsed < 0.3
        assert loads(first_line)["event"] == "eval_queued"
        assert loads(second_line)["event"] == "eval_started"
    finally:
        httpd.shutdown()
        upstream.shutdown()
def test_agent_live_event_retains_latest_typed_context_checkpoint():
    run = {"events": []}
    checkpoint = {
        "schema": "manuals-rag-agent-context-v1",
        "status": "tool_completed",
        "step": 1,
        "request": "What should I check?",
    }

    ui_server._append_agent_live_event(
        run,
        {"event": "tool_call_completed", "context_snapshot": checkpoint},
    )

    assert run["last_event"] == "tool_call_completed"
    assert run["checkpoint"] == checkpoint
    assert run["events"][0]["context_snapshot"]["schema"] == "manuals-rag-agent-context-v1"
