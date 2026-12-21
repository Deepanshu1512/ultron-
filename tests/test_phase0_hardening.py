"""Verification tests for Phase 0 — Core Hardening & Security Fixes."""

from __future__ import annotations

import concurrent.futures
import sqlite3
import threading
import time
from datetime import timezone

import pytest

from automation.computer import ComputerAutomation
from core.context_manager import ContextManager
from core.events import EventKind, RuntimeEventBus, RuntimePhase
from core.execution_engine import ExecutionEngine
from core.logger import _redact_record
from core.orchestrator import Orchestrator
from core.permission_store import PermissionStore
from core.permissions import Action, GrantType, PermissionEngine
from core.redaction import contains_sensitive_data, redact_text, redact_value
from core.task_manager import TaskManager, TaskStatus
from memory.database import MemoryDatabase
from memory.long_term import MemoryCategory
from memory.memory_manager import MemoryManager
from system.screen_observer import ScreenObserver, ScreenshotData
from system.screenshot_cache import ScreenshotCache


class _FakeLLM:
    def generate(self, prompt: str):
        return type("Resp", (), {"response": "ok"})()


class _FakeCaptureBackend:
    def __init__(self, payload: bytes) -> None:
        self._payload = payload

    def capture_region(self, region=None, *, resolution=None):
        return (640, 360, self._payload)


# ---------------------------------------------------------------------------
# Redaction & Logger scrubbing
# ---------------------------------------------------------------------------
def test_redaction_scrubs_secrets_otps_ssns_and_luhn_cards():
    sample = (
        "key=sk-or-v1-1234567890abcdef1234567890 "
        "gem=AIzaSyA1234567890123456789012 "
        "nv=nvapi-1234567890abcdefghijklmnop "
        "Authorization: Bearer abcdefghijklmnopqrstuvwx "
        "otp: 482910 "
        "ssn 123-45-6789 "
        "card 4532-0151-1283-0366"
    )
    assert contains_sensitive_data(sample) is True
    scrubbed = redact_text(sample)
    for leak in (
        "sk-or-v1-1234567890abcdef1234567890",
        "AIzaSyA1234567890123456789012",
        "nvapi-1234567890abcdefghijklmnop",
        "abcdefghijklmnopqrstuvwx",
        "482910",
        "123-45-6789",
        "4532-0151-1283-0366",
    ):
        assert leak not in scrubbed

    # Non-Luhn 16-digit identifier should not be redacted as a card number.
    non_card = "build id 1234567812345678 ready"
    assert contains_sensitive_data(non_card) is False
    assert redact_text(non_card) == non_card

    nested = {"api": "sk-1234567890abcdef1234", "items": ["ok", "password=hunter2"]}
    cleaned = redact_value(nested)
    assert "sk-1234567890abcdef1234" not in cleaned["api"]
    assert "hunter2" not in cleaned["items"][1]

    rec = {"message": "Failed with key AIzaSyA1234567890123456789012"}
    _redact_record(rec)
    assert "AIzaSyA1234567890123456789012" not in rec["message"]


# ---------------------------------------------------------------------------
# PermissionStore composite PK & legacy migration
# ---------------------------------------------------------------------------
def test_permission_store_migrates_legacy_schema_and_keeps_multiple_targets(tmp_path):
    db_path = tmp_path / "legacy_perm.db"
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        """
        CREATE TABLE permissions (
            action TEXT PRIMARY KEY,
            tier TEXT NOT NULL,
            grant_type TEXT NOT NULL,
            granted_at TEXT NOT NULL,
            expires_at TEXT,
            target TEXT
        )
        """
    )
    conn.execute(
        """
        INSERT INTO permissions (action, tier, grant_type, granted_at, expires_at, target)
        VALUES ('LAUNCH_APPLICATION', 'CONTROLLED', 'permanent', '2026-12-01T00:00:00+00:00', NULL, 'notepad')
        """
    )
    conn.commit()
    conn.close()

    perm = PermissionEngine(store=PermissionStore(db_path=db_path))
    try:
        assert perm.is_allowed(Action.LAUNCH_APPLICATION, target="notepad") is True
        perm.grant(Action.LAUNCH_APPLICATION, grant_type=GrantType.PERMANENT, target="vscode", confirmed=True)
        assert perm.is_allowed(Action.LAUNCH_APPLICATION, target="notepad") is True
        assert perm.is_allowed(Action.LAUNCH_APPLICATION, target="vscode") is True
    finally:
        perm.close()

    # Restart: both target-scoped permanent grants must persist.
    perm2 = PermissionEngine(store=PermissionStore(db_path=db_path))
    try:
        assert perm2.is_allowed(Action.LAUNCH_APPLICATION, target="notepad") is True
        assert perm2.is_allowed(Action.LAUNCH_APPLICATION, target="vscode") is True
        assert perm2.is_allowed(Action.LAUNCH_APPLICATION, target="calc") is False

        # Revoking only notepad leaves vscode persisted.
        assert perm2.revoke(Action.LAUNCH_APPLICATION, target="notepad") is True
        assert perm2.is_allowed(Action.LAUNCH_APPLICATION, target="notepad") is False
        assert perm2.is_allowed(Action.LAUNCH_APPLICATION, target="vscode") is True
    finally:
        perm2.close()

    perm3 = PermissionEngine(store=PermissionStore(db_path=db_path))
    try:
        assert perm3.is_allowed(Action.LAUNCH_APPLICATION, target="notepad") is False
        assert perm3.is_allowed(Action.LAUNCH_APPLICATION, target="vscode") is True
    finally:
        perm3.close()


def test_permission_audit_redacts_secrets_in_target_and_reason(tmp_path):
    store = PermissionStore(db_path=tmp_path / "audit_redact.db")
    try:
        store.record_audit(
            event_type="TEST",
            action="KEYBOARD_CONTROL",
            tier="CONTROLLED",
            outcome="denied",
            target="token=sk-1234567890abcdef1234",
            reason="password=supersecretvalue",
        )
        events = store.list_audit_events(limit=5)
        assert len(events) == 1
        assert "sk-1234567890abcdef1234" not in (events[0]["target"] or "")
        assert "supersecretvalue" not in (events[0]["reason"] or "")
    finally:
        store.close()


# ---------------------------------------------------------------------------
# RuntimeEventBus & ExecutionEngine events / fail-closed
# ---------------------------------------------------------------------------
def test_event_bus_tracks_phase_filters_and_isolates_subscriber_errors():
    bus = RuntimeEventBus(max_history=3)
    seen = []

    def bad_sub(_event):
        raise RuntimeError("listener bug")

    def good_sub(event):
        seen.append((event.kind, event.payload))

    sub_bad = bus.subscribe(bad_sub)
    sub_good = bus.subscribe(good_sub, kinds={EventKind.STATE_CHANGE})

    bus.set_phase(RuntimePhase.THINKING_HARD, source="test")
    bus.emit(EventKind.MEMORY_EVENT, source="test", op="add")
    bus.set_phase(RuntimePhase.IDLE, source="test")
    assert bus.current_phase == RuntimePhase.IDLE
    assert len(seen) == 2
    assert seen[0][1]["phase"] == RuntimePhase.THINKING_HARD.value

    assert bus.unsubscribe(sub_bad) is True
    assert bus.unsubscribe(sub_good) is True
    bus.set_phase(RuntimePhase.LISTENING, source="test")
    assert len(seen) == 2
    assert len(bus.recent_events(limit=10)) == 3


def test_execution_engine_emits_events_and_fails_closed_when_unregistered(tmp_path):
    bus = RuntimeEventBus()
    events = []
    bus.subscribe(lambda ev: events.append(ev))

    perm = PermissionEngine(store=PermissionStore(db_path=tmp_path / "exec_ev.db"))
    engine = ExecutionEngine(permission_engine=perm, event_bus=bus)
    try:
        perm.grant(Action.SEND_EMAIL, grant_type=GrantType.TEMPORARY, duration_seconds=60)
        tok = perm.create_confirmation(Action.SEND_EMAIL, target="a@example.com", request_id="req1")
        outcome = engine.execute(
            Action.SEND_EMAIL,
            target="a@example.com",
            confirmation_token=tok,
            request_id="req1",
        )
        assert outcome["status"] == "not_implemented"
        assert outcome["verified"] is False
        assert any(ev.kind == EventKind.TOOL_EVENT and ev.payload["status"] == "not_implemented" for ev in events)
    finally:
        perm.close()


# ---------------------------------------------------------------------------
# Thread safety & UTC timestamps
# ---------------------------------------------------------------------------
def test_task_manager_utc_and_concurrent_safety():
    tm = TaskManager()
    sample = tm.create_task("hello")
    assert sample.timestamp.tzinfo is not None
    assert sample.timestamp.utcoffset() == timezone.utc.utcoffset(sample.timestamp)

    def worker(i: int):
        t = tm.create_task(f"job-{i}")
        tm.update_status(t.id, TaskStatus.RUNNING)
        tm.update_status(t.id, TaskStatus.COMPLETED)
        return tm.get_task(t.id).status

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(worker, range(40)))
    assert all(st == TaskStatus.COMPLETED for st in results)
    assert len(tm.list_tasks()) == 41


def test_context_manager_concurrent_safety():
    cm = ContextManager(message_limit=20)
    errors = []

    def writer(idx: int):
        try:
            for j in range(25):
                cm.add_message({"role": "user", "content": f"{idx}-{j}"})
                cm.update_metadata(**{f"k{idx}": j})
                _ = cm.get_context()
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=writer, args=(i,)) for i in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5.0)
    assert errors == []
    assert len(cm.get_recent_messages()) <= 20


def test_memory_database_wal_and_concurrent_transactions(tmp_path):
    db_path = tmp_path / "mem_conc.db"
    db = MemoryDatabase(db_path=db_path)
    mm = MemoryManager(database=db)
    try:
        mode = db.fetchone("PRAGMA journal_mode")[0]
        assert str(mode).lower() == "wal"

        def add_one(idx: int):
            return mm.add_memory(f"Project milestone note {idx}", category=MemoryCategory.FACT).id

        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
            ids = list(pool.map(add_one, range(30)))

        assert len(set(ids)) == 30
        assert len(mm.list_memories(limit=100)) == 30
    finally:
        db.close()


# ---------------------------------------------------------------------------
# Bounded ScreenshotCache & no raw image_bytes stored in Orchestrator/Context
# ---------------------------------------------------------------------------
def test_screenshot_cache_lru_and_ttl():
    cache = ScreenshotCache(max_items=2, ttl_seconds=0.15)
    shot = ScreenshotData(
        width=10,
        height=10,
        format="PNG",
        image_bytes=b"pngdata",
        captured_at="2026-12-21T00:00:00+00:00",
        scope="primary_display",
    )
    id1 = cache.put(shot)
    id2 = cache.put(shot)
    assert cache.get(id1) is not None  # refresh id1
    id3 = cache.put(shot)
    assert cache.get(id2) is None  # evicted LRU
    assert cache.get(id1) is not None
    assert cache.get(id3) is not None
    time.sleep(0.2)
    assert len(cache) == 0


def test_capture_screen_does_not_leak_raw_bytes_into_orchestrator_or_context(tmp_path):
    fake_png = b"\x89PNG\r\n\x1a\n" + (b"x" * 2048)
    observer = ScreenObserver(capture_backend=_FakeCaptureBackend(fake_png))
    perm = PermissionEngine(store=PermissionStore(db_path=tmp_path / "shot_orch.db"))
    engine = ExecutionEngine(permission_engine=perm)
    computer = ComputerAutomation(execution_engine=engine, screen_observer=observer)
    mem = MemoryManager(db_path=tmp_path / "shot_orch.db")
    orch = Orchestrator(
        execution_engine=engine,
        llm_manager=_FakeLLM(),
        memory_manager=mem,
        computer=computer,
    )
    try:
        outcome = orch.process_input("take a screenshot")
        assert outcome["status"] == "COMPLETED"
        action_res = outcome["result"]["action_result"]["result"]
        assert "image_bytes" not in action_res
        assert action_res["byte_length"] == len(fake_png)
        artifact_id = action_res["artifact_id"]
        assert artifact_id.startswith("shot_")
        cached = computer.screenshot_cache.get(artifact_id)
        assert cached is not None
        assert cached.image_bytes == fake_png

        # Context metadata must not carry raw PNG bytes either.
        stored_meta = orch.context_manager.get_context()["metadata"]["results"][outcome["task_id"]]
        assert "image_bytes" not in stored_meta["action_result"]["result"]
    finally:
        mem.close()
        perm.close()
