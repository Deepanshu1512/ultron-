import pytest
from core.execution_engine import ExecutionEngine
from core.permissions import Action, PermissionEngine

@pytest.fixture
def engine():
    return ExecutionEngine()

def test_privileged_allowed_and_denied(engine):
    # Privileged action denied by default
    result_denied = engine.run(Action.EXECUTE_TASK)
    assert result_denied["status"] == "denied"

    # Granting an unregistered action fails closed (never simulates success)
    engine.permission_engine.grant(Action.EXECUTE_TASK)
    result_unregistered = engine.run(Action.EXECUTE_TASK)
    assert result_unregistered["status"] == "not_implemented"
    assert result_unregistered["verified"] is False
    assert "output" not in result_unregistered

    # With a registered handler, execution succeeds cleanly
    engine.register_handler(Action.EXECUTE_TASK, lambda target=None, **_: {"done": True, "target": target, "verified": True})
    result_success = engine.run(Action.EXECUTE_TASK, target="demo")
    assert result_success["status"] == "success"
    assert result_success["verified"] is True
    assert result_success["result"] == {"done": True, "target": "demo", "verified": True}

    # Revoke and ensure denied again
    engine.permission_engine.revoke(Action.EXECUTE_TASK)
    result_again = engine.run(Action.EXECUTE_TASK)
    assert result_again["status"] == "denied"

def test_internal_actions_rejected(engine):
    internal_actions = [
        Action.PROCESS_INPUT,
        Action.READ_MEMORY,
        Action.WRITE_MEMORY,
        Action.GENERATE_RESPONSE,
    ]
    for act in internal_actions:
        res = engine.run(act)
        assert res["status"] == "rejected"
        assert res["action"] == act.name

def test_unknown_or_unsupported_action(engine):
    # Pass a plain string (not an Action enum)
    result = engine.run("UNKNOWN_ACTION")
    assert result["status"] == "unsupported"
    # Pass an object that is not an Action
    class Dummy: pass
    result2 = engine.run(Dummy())
    assert result2["status"] == "unsupported"
