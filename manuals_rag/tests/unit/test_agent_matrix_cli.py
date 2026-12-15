import importlib.util
from argparse import Namespace
from pathlib import Path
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
    output = tmp_path / 'report.json'
    exit_file = tmp_path / 'matrix.exit'
    monkeypatch.setattr('sys.argv', ['matrix', '--dataset', str(tmp_path / 'input'), '--corpus-id', 'test',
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


def test_launch_record_captures_reproducible_provenance(tmp_path, monkeypatch):
    module = _runner()
    dataset = tmp_path / 'bank.jsonl'
    output = tmp_path / 'immutable-run.json'
    args = Namespace(
        dataset=dataset,
        output=output,
        run_id='immutable-run',
        source_revision=None,
        offset=3,
        limit=7,
        corpus_id=['manuals-a', 'manuals-b'],
        no_llm=False,
        max_hops=5,
    )
    monkeypatch.setattr(module, '_source_revision', lambda: 'abc123')

    record = module._launch_record(args, dataset_sha256='sha256', started_at_utc='2026-09-19T20:00:00+00:00')

    assert record['contract_version'] == 2
    assert record['run_id'] == 'immutable-run'
    assert record['source_revision'] == 'abc123'
    assert record['dataset_sha256'] == 'sha256'
    assert record['offset'] == 3
    assert record['limit'] == 7
    assert record['corpus_ids'] == ['manuals-a', 'manuals-b']
    assert record['backends'] == ['baseline', 'langgraph', 'llamaindex']
    assert record['inference']['ollama_url']
    assert record['inference']['answer_model']
