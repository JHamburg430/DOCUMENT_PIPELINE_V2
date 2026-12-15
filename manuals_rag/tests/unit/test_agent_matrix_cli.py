import importlib.util
import json
import threading
import time
from pathlib import Path
from types import SimpleNamespace
import pytest


def _runner():
    path = Path(__file__).resolve().parents[2] / 'scripts/benchmark/compare_agentic_retrieval.py'
    spec = importlib.util.spec_from_file_location('matrix_cli_under_test', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize('failure,expected', [(None, 0), (RuntimeError('failed'), 1), (SystemExit(143), 143)])
def test_matrix_cli_records_success_failure_and_termination(tmp_path, monkeypatch, failure, expected):
    module = _runner()
    dataset = tmp_path / 'input'
    dataset.write_text('{"case_id":"smoke"}\n')
    output = tmp_path / 'report.json'
    exit_file = tmp_path / 'matrix.exit'
    monkeypatch.setattr('sys.argv', ['matrix', '--dataset', str(dataset), '--corpus-id', 'test',
                                    '--output', str(output), '--exit-file', str(exit_file), '--quiet'])
    def run(args):
        if failure is not None:
            raise failure
        return {'case_count': 1, 'items': [{'langgraph': {}, 'llamaindex': {}}]}
    monkeypatch.setattr(module, 'run', run)
    if failure is not None:
        with pytest.raises(type(failure)):
            module.main()
    else:
        module.main()
    assert exit_file.read_text().strip() == str(expected)
    assert output.exists() is (expected == 0)
    launch = output.with_suffix('.launch.json')
    assert launch.exists()
    assert launch.read_text().count('"run_id"') == 1


def test_matrix_cli_persists_detailed_preflight_block_before_exit(tmp_path, monkeypatch):
    module = _runner()
    dataset = tmp_path / "input.jsonl"
    dataset.write_text('{"case_id":"case-1"}\n')
    output = tmp_path / "report.json"
    exit_file = tmp_path / "matrix.exit"
    monkeypatch.setattr(
        "sys.argv",
        [
            "matrix",
            "--dataset",
            str(dataset),
            "--corpus-id",
            "manuals_vendor_keyence",
            "--output",
            str(output),
            "--exit-file",
            str(exit_file),
            "--quiet",
        ],
    )
    preflight = {
        "version": "corpus-preflight-v1",
        "passed": False,
        "status": "blocked",
        "case_count": 1,
        "ready_cases": 0,
        "invalid_fixture_cases": 0,
        "corpus_mismatch_cases": 1,
        "cases": [
            {
                "case_id": "case-1",
                "status": "corpus_mismatch",
                "missing_chunks": ["chunk-1"],
                "missing_pages": [12],
                "missing_terms": ["64 kHz"],
                "chunk_contract_failures": [],
            }
        ],
    }
    monkeypatch.setattr(
        module,
        "run",
        lambda _args: (_ for _ in ()).throw(module.CorpusPreflightBlocked(preflight)),
    )

    with pytest.raises(module.CorpusPreflightBlocked):
        module.main()

    report = json.loads(output.read_text())
    assert report["complete"] is False
    assert report["status"] == "blocked"
    assert report["failure"]["kind"] == "corpus_preflight_blocked"
    assert report["corpus_preflight"]["cases"][0]["missing_chunks"] == ["chunk-1"]
    assert report["corpus_preflight"]["cases"][0]["missing_pages"] == [12]
    assert exit_file.read_text().strip() == "1"


@pytest.mark.parametrize(
    "passed,status,exit_status",
    [(True, "ready", 0), (False, "blocked", 1)],
)
def test_preflight_export_report_preserves_ready_and_blocked_states(
    tmp_path, passed, status, exit_status
):
    module = _runner()
    args = SimpleNamespace(
        run_id="preflight-report-test",
        provenance={"source": {"revision": "offline-test"}},
        dataset=tmp_path / "input.jsonl",
        corpus_id=["manuals_vendor_keyence"],
        offset=0,
        limit=48,
        max_hops=6,
        started_at="2026-10-22T00:00:00+00:00",
    )
    args.dataset.write_text('{"case_id":"case-1"}\n')
    preflight = {
        "version": "corpus-preflight-v1",
        "passed": passed,
        "status": status,
        "case_count": 1,
        "ready_cases": 1 if passed else 0,
        "invalid_fixture_cases": 0,
        "corpus_mismatch_cases": 0 if passed else 1,
        "cases": [{"case_id": "case-1", "status": status}],
    }

    report = module._preflight_export_report(args, preflight)

    assert report["complete"] is passed
    assert report["status"] == status
    assert report["process_exit_status"] == exit_status
    assert report["corpus_preflight"] == preflight
    assert report["items"] == []
    assert "answer" not in report and "prompt" not in report
    if passed:
        assert "failure" not in report
    else:
        assert report["failure"]["kind"] == "corpus_preflight_blocked"


@pytest.mark.parametrize(
    "preflight",
    [
        {"passed": True, "status": "ready", "case_count": 1, "ready_cases": 1,
         "corpus_mismatch_cases": 0, "invalid_fixture_cases": 0, "cases": []},
        {"passed": False, "status": "blocked", "case_count": 1, "ready_cases": 0,
         "corpus_mismatch_cases": 1, "invalid_fixture_cases": 0, "cases": []},
    ],
)
def test_preflight_only_returns_before_case_evaluation(tmp_path, monkeypatch, preflight):
    module = _runner()
    dataset = tmp_path / "input.jsonl"
    dataset.write_text('{"case_id":"case-1","query":"q"}\n')
    args = SimpleNamespace(
        dataset=dataset,
        limit=1,
        offset=0,
        run_id="preflight-control-flow-test",
        started_at="2026-10-22T00:00:00+00:00",
        provenance={"source": {"revision": "offline-test"}},
        corpus_id=["manuals_vendor_keyence"],
        max_hops=6,
        preflight_only=True,
        progress_jsonl=False,
        case_concurrency=1,
        backend_concurrency=1,
        no_llm=False,
    )
    monkeypatch.setattr(module, "_run_corpus_preflight", lambda _cases, _ids: preflight)
    monkeypatch.setattr(
        module,
        "_evaluate_case",
        lambda *_args: (_ for _ in ()).throw(AssertionError("case evaluation was entered")),
    )

    report = module.run(args)

    assert report["status"] == preflight["status"]
    assert report["complete"] is preflight["passed"]
    assert report["items"] == []


def test_matrix_output_lock_rejects_a_second_writer(tmp_path):
    module = _runner()
    lock_path = tmp_path / 'matrix.lock'
    with module._exclusive_output_lock(lock_path, 'first'):
        with pytest.raises(RuntimeError, match='already owned'):
            with module._exclusive_output_lock(lock_path, 'second'):
                pass


def test_preflight_samples_document_identity_alongside_chunk_retrieval(monkeypatch):
    module = _runner()

    class Point:
        def __init__(self, point_id, payload):
            self.id = point_id
            self.payload = payload

    class Client:
        def __init__(self):
            self.scroll_calls = []

        def collection_exists(self, _collection):
            return True

        def retrieve(self, **_kwargs):
            return [
                Point(
                    "chunk-1",
                    {
                        "chunk_id": "chunk-1",
                        "source_document_id": "doc-1",
                        "is_active": True,
                    },
                )
            ]

        def scroll(self, **kwargs):
            self.scroll_calls.append(kwargs)
            return (
                [
                    Point(
                        "sample-1",
                        {
                            "chunk_id": "sample-1",
                            "source_document_id": "doc-1",
                            "ingest_run_id": "ingest-1",
                            "is_active": True,
                        },
                    )
                ],
                None,
            )

    client = Client()

    class Store:
        def __init__(self):
            self.client = client

        @staticmethod
        def _build_filter(filters):
            return filters

    monkeypatch.setattr(module, "QdrantStore", Store)
    monkeypatch.setattr(module, "collection_name", lambda corpus_id: f"chunks-{corpus_id}")

    records = module._active_corpus_records(
        [
            {
                "source_document_id": "doc-1",
                "source_chunk_id": "chunk-1",
            }
        ],
        ["manuals"],
    )

    assert {record["chunk_id"] for record in records} == {"chunk-1", "sample-1"}
    assert len(client.scroll_calls) == 1
    assert client.scroll_calls[0]["limit"] == 1


def test_matrix_provenance_preserves_ui_source_tree_hash(tmp_path, monkeypatch):
    module = _runner()
    dataset = tmp_path / "input.jsonl"
    dataset.write_text('{"case_id":"case-1"}\n')
    monkeypatch.setattr(module, "_git_output", lambda *_args: "")
    args = SimpleNamespace(
        dataset=dataset,
        offset=0,
        limit=1,
        run_id="ui-job-1",
        started_at="2026-10-21T12:00:00+00:00",
        source_revision="tree-sha256:" + "a" * 64,
        source_branch="workspace-tree",
        source_dirty=True,
        source_dirty_diff_sha256=None,
        source_tree_sha256="a" * 64,
        corpus_id=["manuals_prod_smoke"],
        max_hops=4,
        no_llm=True,
        case_concurrency=1,
        backend_concurrency=1,
    )

    provenance = module._build_provenance(args, [{"case_id": "case-1"}])

    assert provenance["run_id"] == "ui-job-1"
    assert provenance["source"]["tree_sha256"] == "a" * 64
    assert provenance["source"]["revision"] == "tree-sha256:" + "a" * 64


def test_matrix_cli_refuses_to_overwrite_an_existing_artifact_set(tmp_path, monkeypatch):
    module = _runner()
    dataset = tmp_path / 'input'
    dataset.write_text('{"case_id":"smoke"}\n')
    output = tmp_path / 'report.json'
    output.write_text('{"immutable":true}\n')
    exit_file = tmp_path / 'matrix.exit'
    exit_file.write_text('0\n')
    monkeypatch.setattr('sys.argv', ['matrix', '--dataset', str(dataset), '--corpus-id', 'test',
                                    '--output', str(output), '--exit-file', str(exit_file), '--quiet'])

    with pytest.raises(FileExistsError, match='refusing to overwrite'):
        module.main()

    assert output.read_text() == '{"immutable":true}\n'
    assert exit_file.read_text() == '0\n'


def test_matrix_cli_rejects_stacked_case_and_backend_concurrency(tmp_path, monkeypatch):
    module = _runner()
    dataset = tmp_path / "input"
    dataset.write_text('{"case_id":"smoke"}\n')
    monkeypatch.setattr(
        "sys.argv",
        [
            "matrix",
            "--dataset",
            str(dataset),
            "--corpus-id",
            "test",
            "--case-concurrency",
            "2",
            "--backend-concurrency",
            "2",
        ],
    )

    with pytest.raises(SystemExit, match="2"):
        module.main()


def test_matrix_case_concurrency_keeps_single_writer_and_dataset_order(tmp_path, monkeypatch):
    module = _runner()
    dataset = tmp_path / "input.jsonl"
    dataset.write_text("".join(json.dumps({"case_id": case_id}) + "\n" for case_id in ("a", "b", "c")))
    output = tmp_path / "report.json"
    lock = threading.Lock()
    active = 0
    maximum_active = 0
    writer_threads: list[int] = []
    real_atomic_write = module._atomic_write_json

    def fake_evaluate(_args, raw_case, _question_number):
        nonlocal active, maximum_active
        with lock:
            active += 1
            maximum_active = max(maximum_active, active)
        time.sleep(0.03 if raw_case["case_id"] == "a" else 0.01)
        with lock:
            active -= 1
        return {
            "case_id": raw_case["case_id"],
            "agent_case_category": "single_hop",
            "baseline": {},
            "langgraph": {"agent_evaluation": {}},
            "llamaindex": {"agent_evaluation": {}},
        }

    def recording_write(path, payload):
        writer_threads.append(threading.get_ident())
        real_atomic_write(path, payload)

    monkeypatch.setattr(module, "_evaluate_case", fake_evaluate)
    monkeypatch.setattr(module, "_atomic_write_json", recording_write)
    monkeypatch.setattr(module, "_summary", lambda *_args: {})
    monkeypatch.setattr(module, "_category_summary", lambda *_args: {})
    monkeypatch.setattr(
        module,
        "_run_corpus_preflight",
        lambda *_args: {
            "passed": True,
            "status": "ready",
            "case_count": 3,
            "ready_cases": 3,
            "corpus_mismatch_cases": 0,
            "invalid_fixture_cases": 0,
        },
    )
    provenance = {
        "run_id": "concurrency-test",
        "dataset": {"ordered_case_keys": ["a", "b", "c"]},
    }
    args = SimpleNamespace(
        dataset=dataset,
        limit=3,
        offset=0,
        provenance=provenance,
        case_concurrency=2,
        output=output,
        progress_jsonl=False,
        max_hops=4,
        no_llm=True,
        corpus_id=["test"],
    )

    report = module.run(args)
    partial = json.loads(output.with_suffix(".partial.json").read_text())

    assert maximum_active == 2
    assert [item["case_id"] for item in report["items"]] == ["a", "b", "c"]
    assert [item["case_id"] for item in partial["items"]] == ["a", "b", "c"]
    assert partial["completed_case_keys"] == ["a", "b", "c"]
    assert set(writer_threads) == {threading.get_ident()}


def test_case_answers_run_concurrently_and_merge_in_backend_order(monkeypatch):
    module = _runner()
    fixture = Path(__file__).resolve().parents[1] / "fixtures/heldout_retrieval_eval_production_v117.jsonl"
    raw_case = json.loads(fixture.read_text().splitlines()[0])
    baseline = module.SearchResult(
        chunk_id="baseline",
        score=1.0,
        title="Manual",
        document_version_id="version",
        source_document_id=raw_case["source_document_id"],
        pages=[1],
        section_path=["Section"],
        content="baseline evidence",
        metadata={},
    )

    def backend_output(name):
        result = baseline.model_copy(update={"chunk_id": name, "content": f"{name} evidence"})
        return {
            "elapsed_ms": 1.0,
            "sufficient": True,
            "stop_reason": "sufficient",
            "result_chunk_ids": [name],
            "result_document_ids": [raw_case["source_document_id"]],
            "results": [result.model_dump()],
            "stage_snapshots": [],
            "trace": {"cost": {}},
        }

    monkeypatch.setattr(module, "retrieve", lambda *_args, **_kwargs: [baseline])
    monkeypatch.setattr(module, "build_filters", lambda *_args, **_kwargs: {})
    monkeypatch.setattr(module, "score_search_results", lambda *_args, **_kwargs: {})
    monkeypatch.setattr(module, "score_agent_run", lambda *_args, **_kwargs: {})
    monkeypatch.setattr(module, "assess_evidence_sufficiency", lambda *_args: SimpleNamespace(sufficient=True))
    monkeypatch.setattr(
        module,
        "compare_agentic_backends",
        lambda *_args, **_kwargs: {
            "langgraph": backend_output("langgraph"),
            "llamaindex": backend_output("llamaindex"),
            "equivalent_result_chunks": False,
        },
    )

    rendezvous = threading.Barrier(2)
    lock = threading.Lock()
    active = 0
    maximum_active = 0

    def generate_answer(_query, results):
        nonlocal active, maximum_active
        with lock:
            active += 1
            maximum_active = max(maximum_active, active)
        rendezvous.wait(timeout=2)
        with lock:
            active -= 1
        return SimpleNamespace(model_dump=lambda: {"answer": results[0].chunk_id, "citations": []})

    monkeypatch.setattr(module, "generate_answer", generate_answer)
    args = SimpleNamespace(
        corpus_id=["manuals_vendor_keyence"],
        max_hops=4,
        no_llm=True,
        backend_concurrency=1,
        progress_jsonl=False,
    )

    item = module._evaluate_case(args, raw_case, 1)

    assert maximum_active == 2
    assert list(item)[-2:] == ["langgraph", "llamaindex"]
    assert item["langgraph"]["answer"]["answer"] == "langgraph"
    assert item["llamaindex"]["answer"]["answer"] == "llamaindex"


def test_controller_progress_preserves_wrapper_event_and_inner_stage(monkeypatch):
    module = _runner()
    fixture = Path(__file__).resolve().parents[1] / "fixtures/heldout_retrieval_eval_production_v117.jsonl"
    raw_case = json.loads(fixture.read_text().splitlines()[0])
    baseline = module.SearchResult(
        chunk_id="baseline",
        score=1.0,
        title="Manual",
        document_version_id="version",
        source_document_id=raw_case["source_document_id"],
        pages=[1],
        section_path=["Section"],
        content="baseline evidence",
        metadata={},
    )
    output = {
        "elapsed_ms": 1.0,
        "sufficient": False,
        "stop_reason": "insufficient",
        "result_chunk_ids": [],
        "result_document_ids": [],
        "results": [],
        "stage_snapshots": [],
        "trace": {"cost": {}},
    }
    emitted = []
    monkeypatch.setattr(module, "_emit_progress", lambda _enabled, payload: emitted.append(payload))
    monkeypatch.setattr(module, "retrieve", lambda *_args, **_kwargs: [baseline])
    monkeypatch.setattr(module, "build_filters", lambda *_args, **_kwargs: {})
    monkeypatch.setattr(module, "score_search_results", lambda *_args, **_kwargs: {})
    monkeypatch.setattr(module, "score_agent_run", lambda *_args, **_kwargs: {})
    monkeypatch.setattr(module, "assess_evidence_sufficiency", lambda *_args: SimpleNamespace(sufficient=False))
    monkeypatch.setattr(
        module,
        "insufficient_agent_answer",
        lambda *_args, **_kwargs: SimpleNamespace(
            model_dump=lambda: {"answer": "Insufficient evidence.", "citations": [], "insufficient_evidence": True}
        ),
    )

    def compare(*_args, **kwargs):
        kwargs["event_callback"](
            {
                "backend": "langgraph",
                "event": "claim_verified",
                "hop_id": "claim-1",
                "methods": ["dense", "sparse", "structural"],
                "query_profile": {"sparse_query": "LJ-S8000"},
            }
        )
        return {"langgraph": dict(output), "llamaindex": dict(output), "equivalent_result_chunks": False}

    monkeypatch.setattr(module, "compare_agentic_backends", compare)
    args = SimpleNamespace(
        corpus_id=["manuals_prod_smoke"],
        max_hops=4,
        no_llm=True,
        backend_concurrency=1,
        progress_jsonl=True,
    )

    module._evaluate_case(args, raw_case, 1)

    controller = next(payload for payload in emitted if payload.get("event") == "controller_stage")
    assert controller["stage"] == "claim_verified"
    assert controller["backend"] == "langgraph"
    assert controller["hop_id"] == "claim-1"
    assert controller["methods"] == ["dense", "sparse", "structural"]
    assert controller["query_profile"] == {"sparse_query": "LJ-S8000"}


def test_corpus_preflight_uses_active_qdrant_ingestion_identity(monkeypatch):
    module = _runner()
    cases = [
        {
            "case_id": "canary",
            "query": "What is the value?",
            "source_document_id": "doc-1",
            "source_chunk_id": "chunk-1",
            "document_version_id": "version-1",
            "page_from": 1,
            "page_to": 1,
            "expected_terms": ["value"],
            "source_metadata": {"ingest_run_id": "ingest-current"},
        }
    ]
    records = [
        {
            "chunk_id": "chunk-1",
            "source_document_id": "doc-1",
            "document_version_id": "version-1",
            "page_from": 1,
            "page_to": 1,
            "content": "value",
            "metadata": {"ingest_run_id": "ingest-current"},
        }
    ]
    monkeypatch.setattr(module, "_active_corpus_records", lambda *_args: records)

    report = module._run_corpus_preflight(cases, ["manuals_prod_smoke"])

    assert report["passed"] is True
    assert report["cases"][0]["active_ingestion_identity"] == ["ingest-current"]


def test_corpus_preflight_rejects_stale_ingestion_identity_even_in_same_corpus(monkeypatch):
    module = _runner()
    cases = [
        {
            "case_id": "stale-canary",
            "query": "What is the value?",
            "source_document_id": "doc-1",
            "source_chunk_id": "chunk-1",
            "document_version_id": "version-1",
            "page_from": 1,
            "page_to": 1,
            "expected_terms": ["value"],
            "source_metadata": {"ingest_run_id": "ingest-stale"},
        }
    ]
    records = [
        {
            "chunk_id": "chunk-1",
            "source_document_id": "doc-1",
            "document_version_id": "version-1",
            "page_from": 1,
            "page_to": 1,
            "content": "value",
            "ingestion_run_id": "ingest-current",
        }
    ]
    monkeypatch.setattr(module, "_active_corpus_records", lambda *_args: records)

    report = module._run_corpus_preflight(cases, ["manuals_prod_smoke"])

    assert report["passed"] is False
    assert report["cases"][0]["warnings"] == ["ingestion_identity_mismatch"]
