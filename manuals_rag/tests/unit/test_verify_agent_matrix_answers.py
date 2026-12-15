import importlib.util
from pathlib import Path

import pytest


SCRIPT = Path(__file__).resolve().parents[2] / "scripts/benchmark/verify_agent_matrix_answers.py"
SPEC = importlib.util.spec_from_file_location("verify_agent_matrix_answers", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC and SPEC.loader
SPEC.loader.exec_module(MODULE)


CASES = [{"case_id": "case-1"}, {"case_id": "case-2"}, {"case_id": "case-3"}]


def test_matrix_slice_uses_persisted_offset_and_limit():
    matrix = {"dataset_sha256": "sha", "offset": 1, "limit": 1}

    offset, limit, selected = MODULE._matrix_slice(matrix, CASES)

    assert (offset, limit) == (1, 1)
    assert selected == [{"case_id": "case-2"}]


def test_matrix_slice_accepts_matching_provenance_order():
    matrix = {
        "dataset_sha256": "sha",
        "provenance": {
            "dataset": {
                "offset": 1,
                "limit": 2,
                "ordered_case_keys": ["sha:case-2", "sha:case-3"],
            }
        },
    }

    assert MODULE._matrix_slice(matrix, CASES)[2] == CASES[1:]


def test_matrix_slice_rejects_mismatched_provenance_order():
    matrix = {
        "dataset_sha256": "sha",
        "offset": 1,
        "limit": 1,
        "provenance": {"dataset": {"ordered_case_keys": ["sha:case-1"]}},
    }

    with pytest.raises(ValueError, match="ordered case keys"):
        MODULE._matrix_slice(matrix, CASES)


@pytest.mark.parametrize(
    ("offset", "limit"),
    [(-1, 1), (0, 0), (2, 2)],
)
def test_matrix_slice_rejects_invalid_bounds(offset, limit):
    with pytest.raises(ValueError, match="invalid matrix dataset slice"):
        MODULE._matrix_slice({"offset": offset, "limit": limit}, CASES)
