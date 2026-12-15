from manuals_rag_common.config import Settings, _as_bool


def test_agentic_retrieval_is_disabled_by_default() -> None:
    field = Settings.__dataclass_fields__["agentic_retrieval_enabled"]

    assert field.default is False


def test_agentic_retrieval_can_be_explicitly_enabled() -> None:
    assert _as_bool("true", False) is True


def test_answer_evaluator_is_separate_and_full_context_by_default() -> None:
    assert Settings.__dataclass_fields__["ollama_eval_model"].default == "qwen3.5:27b"
    assert Settings.__dataclass_fields__["ollama_eval_num_ctx"].default == 32768
