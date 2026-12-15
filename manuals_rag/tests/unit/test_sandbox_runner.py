import json

import pytest

from manuals_rag_parsers.sandbox_runner import _write_envelope


def test_write_envelope_is_json_and_exclusive(tmp_path):
    output = tmp_path / "result.json"

    _write_envelope(output, {"ok": True, "result": {"pages": 2}})

    assert json.loads(output.read_text()) == {"ok": True, "result": {"pages": 2}}
    with pytest.raises(FileExistsError):
        _write_envelope(output, {"ok": False})


def test_write_envelope_uses_private_file_mode(tmp_path):
    output = tmp_path / "private.json"

    _write_envelope(output, {"ok": False, "code": "PARSER_FAILED"})

    assert output.stat().st_mode & 0o777 == 0o600
