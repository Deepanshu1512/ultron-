import concurrent.futures
import threading
import time

import pytest

from core.execution_engine import ExecutionEngine
from core.permission_store import PermissionStore
from core.permissions import (
    Action,
    GrantType,
    PermissionEngine,
    PermissionManagementError,
    PermissionTier,
    PermissionValidationError,
)


def test_one_time_grant_consumption_and_target_isolation(tmp_path):
    store = PermissionStore(db_path=tmp_path / "perm_once.db")
    perm = PermissionEngine(store=store)
    engine = ExecutionEngine(permission_engine=perm)
    calls = []
    engine.register_handler(Action.LAUNCH_APPLICATION, lambda target=None, **_: calls.append(target) or {"verified": True})

    try:
        perm.grant(Action.LAUNCH_APPLICATION, grant_type=GrantType.ONE_TIME, target="notepad")

        # Wrong target and missing target must be denied without consuming the grant.
        wrong = engine.execute(Action.LAUNCH_APPLICATION, target="calc")
        assert wrong["status"] == "denied"
        no_target = engine.execute(Action.LAUNCH_APPLICATION, target=None)
        assert no_target["status"] == "denied"
        assert calls == []

        # Exact target succeeds once.
        first = engine.execute(Action.LAUNCH_APPLICATION, target="notepad")
        assert first["status"] == "success"
        assert first["grant_type"] == GrantType.ONE_TIME.value
        assert calls == ["notepad"]

        # Second attempt is immediately denied.
        second = engine.execute(Action.LAUNCH_APPLICATION, target="notepad")
        assert second["status"] == "denied"
        assert calls == ["notepad"]
    finally:
        perm.close()


def test_one_time_grant_concurrency_safety(tmp_path):
    store = PermissionStore(db_path=tmp_path / "perm_conc.db")
    perm = PermissionEngine(store=store)
    engine = ExecutionEngine(permission_engine=perm)
    barrier = threading.Barrier(8)
    executed = 0
    counter_lock = threading.Lock()

    def handler(**_kwargs):
        nonlocal executed
        with counter_lock:
            executed += 1
        return {"verified": True}

    engine.register_handler(Action.LAUNCH_APPLICATION, handler)
    try:
        perm.grant(Action.LAUNCH_APPLICATION, grant_type=GrantType.ONE_TIME, target="notepad")

        def worker():
            barrier.wait(timeout=5.0)
            return engine.execute(Action.LAUNCH_APPLICATION, target="notepad")["status"]

        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            statuses = list(pool.map(lambda _: worker(), range(8)))

        assert statuses.count("success") == 1
        assert statuses.count("denied") == 7
        assert executed == 1
    finally:
        perm.close()


def test_one_time_grant_not_restored_after_failure_or_timeout(tmp_path):
    store = PermissionStore(db_path=tmp_path / "perm_fail.db")
    perm = PermissionEngine(store=store)
    engine = ExecutionEngine(permission_engine=perm, default_timeout=0.05)

    def failing_handler(**_kwargs):
        raise RuntimeError("boom")

    def slow_handler(**_kwargs):
        time.sleep(0.2)
        return {"verified": True}

    try:
        engine.register_handler(Action.LAUNCH_APPLICATION, failing_handler)
        perm.grant(Action.LAUNCH_APPLICATION, grant_type=GrantType.ONE_TIME, target="notepad")
        res1 = engine.execute(Action.LAUNCH_APPLICATION, target="notepad")
        assert res1["status"] == "failed"
        res2 = engine.execute(Action.LAUNCH_APPLICATION, target="notepad")
        assert res2["status"] == "denied"

        engine.register_handler(Action.KEYBOARD_CONTROL, slow_handler)
        perm.grant(Action.KEYBOARD_CONTROL, grant_type=GrantType.ONE_TIME, target="active")
        t1 = engine.execute(Action.KEYBOARD_CONTROL, target="active")
        assert t1["status"] == "timeout"
        t2 = engine.execute(Action.KEYBOARD_CONTROL, target="active")
        assert t2["status"] == "denied"
    finally:
        perm.close()


def test_temporary_grant_expiration_and_audit(tmp_path):
    store = PermissionStore(db_path=tmp_path / "perm_temp.db")
    perm = PermissionEngine(store=store)
    engine = ExecutionEngine(permission_engine=perm)
    engine.register_handler(Action.LAUNCH_APPLICATION, lambda **_: {"verified": True})

    try:
        perm.grant(Action.LAUNCH_APPLICATION, grant_type=GrantType.TEMPORARY, duration_seconds=0.05)
        assert engine.execute(Action.LAUNCH_APPLICATION, target="notepad")["status"] == "success"
        time.sleep(0.08)
        expired_res = engine.execute(Action.LAUNCH_APPLICATION, target="notepad")
        assert expired_res["status"] == "denied"

        events = perm.get_audit_log(limit=20)
        assert any(ev["event_type"] == "EXPIRED" and ev["action"] == "LAUNCH_APPLICATION" for ev in events)
    finally:
        perm.close()


def test_permanent_grant_persists_across_restarts_and_rejects_sensitive_or_unconfirmed(tmp_path):
    db_path = tmp_path / "perm_persist.db"
    perm1 = PermissionEngine(store=PermissionStore(db_path=db_path))
    try:
        # Unconfirmed permanent grant must be rejected.
        with pytest.raises(PermissionManagementError):
            perm1.grant(Action.LAUNCH_APPLICATION, grant_type=GrantType.PERMANENT, confirmed=False)

        # SENSITIVE actions cannot receive permanent grants even with confirmed=True.
        with pytest.raises(PermissionManagementError):
            perm1.grant(Action.CLOSE_APPLICATION, grant_type=GrantType.PERMANENT, confirmed=True)
        with pytest.raises(PermissionManagementError):
            perm1.grant(Action.OVERWRITE_FILE, grant_type=GrantType.PERMANENT, confirmed=True)

        # Wildcard targets must be rejected.
        with pytest.raises(PermissionValidationError):
            perm1.grant(Action.LAUNCH_APPLICATION, grant_type=GrantType.PERMANENT, target="*", confirmed=True)

        perm1.grant(Action.LAUNCH_APPLICATION, grant_type=GrantType.PERMANENT, confirmed=True)
    finally:
        perm1.close()

    # Restart simulation with fresh PermissionEngine reading the same SQLite DB.
    perm2 = PermissionEngine(store=PermissionStore(db_path=db_path))
    try:
        assert perm2.is_allowed(Action.LAUNCH_APPLICATION, target="vscode") is True
        details = perm2.list_permission_details()
        launch_entries = [d for d in details if d.action == Action.LAUNCH_APPLICATION]
        assert len(launch_entries) == 1
        assert launch_entries[0].grant_type == GrantType.PERMANENT
        assert launch_entries[0].is_default is False
        assert launch_entries[0].tier == PermissionTier.CONTROLLED
    finally:
        perm2.close()


def test_revocation_and_revoke_all_preserve_default_safe(tmp_path):
    db_path = tmp_path / "perm_revoke.db"
    perm = PermissionEngine(store=PermissionStore(db_path=db_path))
    try:
        perm.grant(Action.LAUNCH_APPLICATION, grant_type=GrantType.PERMANENT, confirmed=True)
        perm.grant(Action.MOUSE_CONTROL, grant_type=GrantType.TEMPORARY, duration_seconds=60)
        perm.grant(Action.KEYBOARD_CONTROL, grant_type=GrantType.ONE_TIME, target="editor")

        assert perm.revoke_temporary() == 2
        assert perm.is_allowed(Action.MOUSE_CONTROL) is False
        assert perm.is_allowed(Action.KEYBOARD_CONTROL, target="editor") is False
        assert perm.is_allowed(Action.LAUNCH_APPLICATION) is True

        # Revoke individual permanent grant and verify persistence removal.
        assert perm.revoke(Action.LAUNCH_APPLICATION) is True
        assert perm.is_allowed(Action.LAUNCH_APPLICATION) is False

        # Re-grant permanent + temporary, revoke one SAFE action, then revoke-all.
        perm.grant(Action.LAUNCH_APPLICATION, grant_type=GrantType.PERMANENT, confirmed=True)
        perm.grant(Action.MOUSE_CONTROL, grant_type=GrantType.TEMPORARY, duration_seconds=60)
        perm.revoke(Action.CAPTURE_SCREEN)
        assert perm.is_allowed(Action.CAPTURE_SCREEN) is False

        perm.revoke_all_user_grants()
        assert perm.is_allowed(Action.LAUNCH_APPLICATION) is False
        assert perm.is_allowed(Action.MOUSE_CONTROL) is False
        # Default SAFE permissions remain preserved.
        assert perm.is_allowed(Action.CAPTURE_SCREEN) is True
        assert perm.is_allowed(Action.READ_ACTIVE_WINDOW) is True
        assert perm.is_allowed(Action.READ_SYSTEM_INFO) is True
        assert perm.is_allowed(Action.READ_WORKSPACE_FILES) is True
    finally:
        perm.close()

    # Confirm persisted permanent grant was actually deleted from SQLite.
    perm_restarted = PermissionEngine(store=PermissionStore(db_path=db_path))
    try:
        assert perm_restarted.is_allowed(Action.LAUNCH_APPLICATION) is False
    finally:
        perm_restarted.close()


def test_sensitive_confirmation_binding_and_replay_prevention(tmp_path):
    store = PermissionStore(db_path=tmp_path / "perm_confirm.db")
    perm = PermissionEngine(store=store)
    engine = ExecutionEngine(permission_engine=perm)
    closed_apps = []
    engine.register_handler(
        Action.CLOSE_APPLICATION,
        lambda target=None, confirmed=False, **_: closed_apps.append((target, confirmed)) or {"verified": True},
    )

    try:
        perm.grant(Action.CLOSE_APPLICATION, grant_type=GrantType.TEMPORARY, duration_seconds=300)

        # Bare confirmed=True boolean must NOT bypass confirmation.
        bare = engine.execute(Action.CLOSE_APPLICATION, target="notepad.exe", confirmed=True)
        assert bare["status"] == "confirmation_required"
        assert closed_apps == []

        # Token bound to wrong target fails AND is consumed to prevent probing.
        wrong_target_tok = perm.create_confirmation(Action.CLOSE_APPLICATION, target="calc.exe", request_id="r1")
        mismatch = engine.execute(
            Action.CLOSE_APPLICATION,
            target="notepad.exe",
            confirmation_token=wrong_target_tok,
            request_id="r1",
        )
        assert mismatch["status"] == "confirmation_required"

        # Token bound to wrong request_id fails.
        wrong_req_tok = perm.create_confirmation(Action.CLOSE_APPLICATION, target="notepad.exe", request_id="r2")
        req_mismatch = engine.execute(
            Action.CLOSE_APPLICATION,
            target="notepad.exe",
            confirmation_token=wrong_req_tok,
            request_id="r3",
        )
        assert req_mismatch["status"] == "confirmation_required"

        # Valid bound token succeeds once.
        valid_tok = perm.create_confirmation(Action.CLOSE_APPLICATION, target="notepad.exe", request_id="r4")
        ok = engine.execute(
            Action.CLOSE_APPLICATION,
            target="notepad.exe",
            confirmation_token=valid_tok,
            request_id="r4",
        )
        assert ok["status"] == "success"
        assert closed_apps == [("notepad.exe", True)]

        # Replaying the exact same token on another request fails.
        replay = engine.execute(
            Action.CLOSE_APPLICATION,
            target="notepad.exe",
            confirmation_token=valid_tok,
            request_id="r4",
        )
        assert replay["status"] == "confirmation_required"
        assert len(closed_apps) == 1
    finally:
        perm.close()


def test_audit_log_records_events_without_secrets(tmp_path):
    store = PermissionStore(db_path=tmp_path / "perm_audit.db")
    perm = PermissionEngine(store=store)
    engine = ExecutionEngine(permission_engine=perm)
    engine.register_handler(Action.KEYBOARD_CONTROL, lambda text="", **_: {"verified": True, "len": len(text)})

    try:
        perm.grant(Action.KEYBOARD_CONTROL, grant_type=GrantType.ONE_TIME, target="active")
        engine.execute(Action.KEYBOARD_CONTROL, target="active", text="SUPER_SECRET_PASSWORD_123")
        engine.execute(Action.LAUNCH_APPLICATION, target="notepad")  # denied

        events = perm.get_audit_log(limit=20)
        event_types = [ev["event_type"] for ev in events]
        assert "GRANT" in event_types
        assert "EXECUTION_AUTHORIZED" in event_types
        assert "EXECUTION_RESULT" in event_types
        assert "EXECUTION_DENIED" in event_types

        serialized = str(events)
        assert "SUPER_SECRET_PASSWORD_123" not in serialized
    finally:
        perm.close()


def test_one_time_launch_requires_target_and_rejects_empty_or_wildcard(tmp_path):
    store = PermissionStore(db_path=tmp_path / "perm_launch_req.db")
    perm = PermissionEngine(store=store)
    try:
        for bad_action in (Action.LAUNCH_APPLICATION, Action.CLOSE_APPLICATION, Action.WRITE_WORKSPACE_FILES):
            with pytest.raises(PermissionValidationError):
                perm.grant(bad_action, grant_type=GrantType.ONE_TIME)
            with pytest.raises(PermissionValidationError):
                perm.grant(bad_action, grant_type=GrantType.ONE_TIME, target="")
            with pytest.raises(PermissionValidationError):
                perm.grant(bad_action, grant_type=GrantType.ONE_TIME, target="   ")

        for wildcard in ("*", "all", "ALL", "  All  "):
            with pytest.raises(PermissionValidationError):
                perm.grant(Action.LAUNCH_APPLICATION, grant_type=GrantType.ONE_TIME, target=wildcard)

        user_grants = [d for d in perm.list_permission_details() if not d.is_default]
        assert user_grants == []
    finally:
        perm.close()


def test_launch_application_target_normalization_and_exact_identity(tmp_path):
    store = PermissionStore(db_path=tmp_path / "perm_launch_norm.db")
    perm = PermissionEngine(store=store)
    engine = ExecutionEngine(permission_engine=perm)
    launched = []
    engine.register_handler(
        Action.LAUNCH_APPLICATION,
        lambda target=None, **_: launched.append(target) or {"verified": True},
    )

    try:
        grant = perm.grant(Action.LAUNCH_APPLICATION, grant_type=GrantType.ONE_TIME, target="  Notepad  ")
        assert grant.target == "notepad"
        assert perm.is_allowed(Action.LAUNCH_APPLICATION, target="Notepad") is True
        assert perm.is_allowed(Action.LAUNCH_APPLICATION, target="  notepad  ") is True

        # Different application targets (and partial/filename variants) must not match or consume the grant.
        assert engine.execute(Action.LAUNCH_APPLICATION, target="calc")["status"] == "denied"
        assert engine.execute(Action.LAUNCH_APPLICATION, target="notepad.exe")["status"] == "denied"
        assert engine.execute(Action.LAUNCH_APPLICATION, target="note")["status"] == "denied"
        assert launched == []

        # Case-insensitive + whitespace-normalized match consumes the grant exactly once.
        ok = engine.execute(Action.LAUNCH_APPLICATION, target="Notepad")
        assert ok["status"] == "success"
        assert ok["grant_type"] == GrantType.ONE_TIME.value
        assert launched == ["Notepad"]

        # Second attempt is immediately denied.
        again = engine.execute(Action.LAUNCH_APPLICATION, target="notepad")
        assert again["status"] == "denied"
        assert launched == ["Notepad"]
    finally:
        perm.close()


def test_other_actions_keep_case_sensitivity_and_targetless_actions_still_work(tmp_path):
    store = PermissionStore(db_path=tmp_path / "perm_other.db")
    perm = PermissionEngine(store=store)
    engine = ExecutionEngine(permission_engine=perm)
    exec_calls = []
    mouse_calls = []
    engine.register_handler(Action.EXECUTE_TASK, lambda target=None, **_: exec_calls.append(target) or {"verified": True})
    engine.register_handler(Action.MOUSE_CONTROL, lambda target=None, **_: mouse_calls.append(target) or {"verified": True})

    try:
        # Other actions remain case-sensitive.
        perm.grant(Action.KEYBOARD_CONTROL, grant_type=GrantType.ONE_TIME, target="Editor")
        assert perm.is_allowed(Action.KEYBOARD_CONTROL, target="editor") is False
        assert perm.is_allowed(Action.KEYBOARD_CONTROL, target="Editor") is True

        # Legitimate targetless actions can still receive ONE_TIME grants without a target.
        perm.grant(Action.EXECUTE_TASK, grant_type=GrantType.ONE_TIME)
        assert engine.execute(Action.EXECUTE_TASK, target=None)["status"] == "success"
        assert engine.execute(Action.EXECUTE_TASK, target=None)["status"] == "denied"
        assert exec_calls == [None]

        perm.grant(Action.MOUSE_CONTROL, grant_type=GrantType.ONE_TIME)
        assert engine.execute(Action.MOUSE_CONTROL, target=None)["status"] == "success"
        assert engine.execute(Action.MOUSE_CONTROL, target=None)["status"] == "denied"
        assert mouse_calls == [None]
    finally:
        perm.close()


def test_malformed_targetless_one_time_launch_grant_stays_unusable_until_revoked(tmp_path):
    from core.permissions import _StoredGrant
    from datetime import datetime, timezone

    store = PermissionStore(db_path=tmp_path / "perm_malformed.db")
    perm = PermissionEngine(store=store)
    engine = ExecutionEngine(permission_engine=perm)
    try:
        # Simulate a legacy/malformed targetless ONE_TIME grant already present in memory.
        perm._user_grants[Action.LAUNCH_APPLICATION] = [
            _StoredGrant(
                grant_id="legacy01",
                action=Action.LAUNCH_APPLICATION,
                tier=PermissionTier.CONTROLLED,
                grant_type=GrantType.ONE_TIME,
                granted_at=datetime.now(timezone.utc),
                expires_at=None,
                target=None,
            )
        ]

        # Remains unusable for both named targets and target=None, without silently authorizing.
        assert perm.is_allowed(Action.LAUNCH_APPLICATION, target="Notepad") is False
        assert perm.is_allowed(Action.LAUNCH_APPLICATION, target=None) is False
        assert engine.execute(Action.LAUNCH_APPLICATION, target="Notepad")["status"] == "denied"
        assert engine.execute(Action.LAUNCH_APPLICATION, target=None)["status"] == "denied"

        # Remains present until explicitly revoked.
        assert any(
            d.action == Action.LAUNCH_APPLICATION and d.grant_type == GrantType.ONE_TIME and d.target is None
            for d in perm.list_permission_details()
        )
        assert perm.revoke(Action.LAUNCH_APPLICATION) is True
        assert not any(d.action == Action.LAUNCH_APPLICATION for d in perm.list_permission_details())
    finally:
        perm.close()
