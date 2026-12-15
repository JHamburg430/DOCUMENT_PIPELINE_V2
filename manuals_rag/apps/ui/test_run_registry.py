from apps.ui.run_registry import RunRegistry


def test_unknown_observation_does_not_erase_known_status():
    registry = RunRegistry()
    registry.observe("run-1", workflow="agent_matrix", status="running")
    snapshot = registry.observe("run-1", workflow="unknown", status="unknown")

    assert snapshot.workflow == "agent_matrix"
    assert snapshot.status == "running"
