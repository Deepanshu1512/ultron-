import pytest
from core.task_manager import TaskManager, TaskStatus

@pytest.fixture
def manager():
    return TaskManager()

def test_task_creation_and_unique_ids(manager):
    t1 = manager.create_task(input_data="first")
    t2 = manager.create_task(input_data="second")
    assert t1.id != t2.id
    assert t1.input == "first"
    assert t1.status == TaskStatus.PENDING
    assert t2.input == "second"
    assert t2.status == TaskStatus.PENDING

def test_get_and_list_tasks(manager):
    t = manager.create_task(input_data=123)
    fetched = manager.get_task(t.id)
    assert fetched == t
    all_tasks = manager.list_tasks()
    assert len(all_tasks) == 1
    assert all_tasks[0] == t

def test_status_updates_valid_transitions(manager):
    t = manager.create_task(input_data=None)
    # PENDING -> RUNNING
    t_running = manager.update_status(t.id, TaskStatus.RUNNING)
    assert t_running.status == TaskStatus.RUNNING
    # RUNNING -> COMPLETED
    t_done = manager.update_status(t.id, TaskStatus.COMPLETED)
    assert t_done.status == TaskStatus.COMPLETED

def test_invalid_task_id(manager):
    with pytest.raises(KeyError):
        manager.get_task("non-existent-id")
    with pytest.raises(KeyError):
        manager.update_status("non-existent-id", TaskStatus.RUNNING)

def test_invalid_status_transitions(manager):
    t = manager.create_task(input_data=None)
    # Directly PENDING -> COMPLETED is allowed (per allowed_transitions), test a forbidden one
    # PENDING -> COMPLETED is allowed, so test PENDING -> COMPLETED then COMPLETED -> RUNNING (illegal)
    manager.update_status(t.id, TaskStatus.COMPLETED)
    with pytest.raises(ValueError):
        manager.update_status(t.id, TaskStatus.RUNNING)
    # Test illegal transition from PENDING -> COMPLETED is allowed, but from COMPLETED -> FAILED is illegal
    t2 = manager.create_task(input_data=None)
    manager.update_status(t2.id, TaskStatus.COMPLETED)
    with pytest.raises(ValueError):
        manager.update_status(t2.id, TaskStatus.FAILED)

def test_reject_invalid_transition_from_running_to_pending(manager):
    t = manager.create_task(input_data=None)
    manager.update_status(t.id, TaskStatus.RUNNING)
    with pytest.raises(ValueError):
        manager.update_status(t.id, TaskStatus.PENDING)
