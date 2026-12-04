import pytest
from core.context_manager import ContextManager

@pytest.fixture
def ctx_manager():
    return ContextManager(message_limit=3)

def test_initial_state(ctx_manager):
    ctx = ctx_manager.get_context()
    assert ctx["user_input"] is None
    assert ctx["task_id"] is None
    assert ctx["messages"] == []
    assert ctx["metadata"] == {}

def test_set_and_get_context(ctx_manager):
    ctx_manager.set_context(user_input="Hello", task_id="task-123")
    ctx = ctx_manager.get_context()
    assert ctx["user_input"] == "Hello"
    assert ctx["task_id"] == "task-123"

def test_add_and_limit_messages(ctx_manager):
    # Add four messages, limit is 3, so first should be dropped
    ctx_manager.add_message("msg1")
    ctx_manager.add_message("msg2")
    ctx_manager.add_message("msg3")
    ctx_manager.add_message("msg4")
    recent = ctx_manager.get_recent_messages()
    assert recent == ["msg2", "msg3", "msg4"]

def test_invalid_message_addition(ctx_manager):
    with pytest.raises(ValueError):
        ctx_manager.add_message(None)

def test_metadata_updates_and_protection(ctx_manager):
    ctx_manager.update_metadata(step="parse", retries=2)
    meta = ctx_manager.get_context()["metadata"]
    assert meta == {"step": "parse", "retries": 2}
    # Ensure external mutation does not affect internal state
    meta["new_key"] = "value"
    # Retrieve again – should not contain "new_key"
    assert "new_key" not in ctx_manager.get_context()["metadata"]

def test_clear_context(ctx_manager):
    ctx_manager.set_context(user_input="test", task_id="id")
    ctx_manager.add_message("msg")
    ctx_manager.update_metadata(flag=True)
    ctx_manager.clear_context()
    ctx = ctx_manager.get_context()
    assert ctx["user_input"] is None
    assert ctx["task_id"] is None
    assert ctx["messages"] == []
    assert ctx["metadata"] == {}

def test_invalid_set_context_inputs(ctx_manager):
    with pytest.raises(TypeError):
        ctx_manager.set_context(user_input=123)  # not a string
    with pytest.raises(TypeError):
        ctx_manager.set_context(task_id=456)   # not a string

def test_invalid_message_limit():
    with pytest.raises(ValueError):
        ContextManager(message_limit=-1)
