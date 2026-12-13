"""SQLite persistence for permanent permissions and security audit logs."""

from __future__ import annotations

import sqlite3
import threading
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Union

from config.settings import Settings
from core.logger import logger


class PermissionStoreError(RuntimeError):
    """Raised when persistent permission or audit storage fails."""


_SCHEMA_STATEMENTS = (
    """
    CREATE TABLE IF NOT EXISTS permissions (
        action TEXT PRIMARY KEY,
        tier TEXT NOT NULL,
        grant_type TEXT NOT NULL,
        granted_at TEXT NOT NULL,
        expires_at TEXT,
        target TEXT
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS permission_audit_log (
        id TEXT PRIMARY KEY,
        timestamp TEXT NOT NULL,
        event_type TEXT NOT NULL,
        action TEXT NOT NULL,
        tier TEXT NOT NULL,
        grant_type TEXT,
        target TEXT,
        outcome TEXT NOT NULL,
        reason TEXT NOT NULL DEFAULT ''
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_permission_audit_timestamp
        ON permission_audit_log (timestamp DESC)
    """,
)


class PermissionStore:
    """Thread-safe local SQLite storage for permanent permissions and audit events."""

    def __init__(self, db_path: Optional[Union[str, Path]] = None) -> None:
        resolved = db_path if db_path is not None else Settings().db_path
        path_str = str(resolved).strip()
        if not path_str:
            raise PermissionStoreError("Permission database path must be non-empty.")
        self._db_path = path_str
        self._lock = threading.RLock()
        self._conn: Optional[sqlite3.Connection] = None
        self._ensure_parent_dir()
        self.initialize()

    @property
    def db_path(self) -> str:
        return self._db_path

    def _ensure_parent_dir(self) -> None:
        if self._db_path == ":memory:" or self._db_path.startswith("file:"):
            return
        parent = Path(self._db_path).parent
        if str(parent) not in ("", "."):
            try:
                parent.mkdir(parents=True, exist_ok=True)
            except OSError as exc:
                logger.error("Failed creating permission DB directory: {}", exc)
                raise PermissionStoreError("Unable to initialize permission storage.") from exc

    def _get_connection(self) -> sqlite3.Connection:
        if self._conn is None:
            try:
                conn = sqlite3.connect(
                    self._db_path,
                    timeout=5.0,
                    isolation_level=None,
                    check_same_thread=False,
                )
                conn.row_factory = sqlite3.Row
                self._conn = conn
            except sqlite3.Error as exc:
                logger.error("Permission SQLite connection error: {}", exc)
                raise PermissionStoreError("Unable to connect to permission storage.") from exc
        return self._conn

    @contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            conn = self._get_connection()
            try:
                conn.execute("BEGIN")
                yield conn
                conn.execute("COMMIT")
            except sqlite3.Error as exc:
                try:
                    if conn.in_transaction:
                        conn.execute("ROLLBACK")
                except sqlite3.Error:
                    pass
                logger.error("Permission SQLite transaction error: {}", exc)
                raise PermissionStoreError("Unable to update permission storage.") from exc
            except Exception:
                try:
                    if conn.in_transaction:
                        conn.execute("ROLLBACK")
                except sqlite3.Error:
                    pass
                raise

    def initialize(self) -> None:
        """Create permission and audit tables if absent."""
        with self._transaction() as conn:
            for stmt in _SCHEMA_STATEMENTS:
                conn.execute(stmt)

    def save_permanent_grant(
        self,
        *,
        action: str,
        tier: str,
        grant_type: str,
        granted_at: str,
        target: Optional[str] = None,
    ) -> None:
        """Persist a confirmed permanent permission grant."""
        with self._transaction() as conn:
            conn.execute(
                """
                INSERT INTO permissions (action, tier, grant_type, granted_at, expires_at, target)
                VALUES (?, ?, ?, ?, NULL, ?)
                ON CONFLICT(action) DO UPDATE SET
                    tier = excluded.tier,
                    grant_type = excluded.grant_type,
                    granted_at = excluded.granted_at,
                    expires_at = NULL,
                    target = excluded.target
                """,
                (action, tier, grant_type, granted_at, self._sanitize_short(target, max_len=200)),
            )

    def delete_grant(self, action: str) -> int:
        """Delete a persisted permission grant by action name."""
        with self._transaction() as conn:
            cursor = conn.execute("DELETE FROM permissions WHERE action = ?", (action,))
            return int(cursor.rowcount)

    def clear_all_grants(self) -> int:
        """Remove all persisted user permission grants."""
        with self._transaction() as conn:
            cursor = conn.execute("DELETE FROM permissions")
            return int(cursor.rowcount)

    def load_permanent_grants(self) -> List[Dict[str, Any]]:
        """Load all persisted permanent grants safely."""
        with self._lock:
            conn = self._get_connection()
            try:
                rows = conn.execute(
                    """
                    SELECT action, tier, grant_type, granted_at, expires_at, target
                    FROM permissions
                    ORDER BY granted_at ASC
                    """
                ).fetchall()
            except sqlite3.Error as exc:
                logger.error("Failed loading persisted permissions: {}", exc)
                raise PermissionStoreError("Unable to read permission storage.") from exc

        results: List[Dict[str, Any]] = []
        for row in rows:
            results.append(
                {
                    "action": row["action"],
                    "tier": row["tier"],
                    "grant_type": row["grant_type"],
                    "granted_at": row["granted_at"],
                    "expires_at": row["expires_at"],
                    "target": row["target"],
                }
            )
        return results

    def record_audit(
        self,
        *,
        event_type: str,
        action: str,
        tier: str,
        outcome: str,
        grant_type: Optional[str] = None,
        target: Optional[str] = None,
        reason: str = "",
    ) -> None:
        """Append a sanitized permission/execution audit log entry."""
        event_id = uuid.uuid4().hex[:16]
        timestamp = datetime.now(timezone.utc).isoformat()
        safe_target = self._sanitize_short(target, max_len=160)
        safe_reason = self._sanitize_short(reason, max_len=240) or ""
        with self._transaction() as conn:
            conn.execute(
                """
                INSERT INTO permission_audit_log (
                    id, timestamp, event_type, action, tier, grant_type, target, outcome, reason
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event_id,
                    timestamp,
                    event_type,
                    action,
                    tier,
                    grant_type,
                    safe_target,
                    outcome,
                    safe_reason,
                ),
            )

    def list_audit_events(self, *, limit: int = 50) -> List[Dict[str, Any]]:
        """Return most recent audit log events."""
        if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
            raise ValueError("limit must be a positive integer.")
        with self._lock:
            conn = self._get_connection()
            try:
                rows = conn.execute(
                    """
                    SELECT id, timestamp, event_type, action, tier, grant_type, target, outcome, reason
                    FROM permission_audit_log
                    ORDER BY timestamp DESC, rowid DESC
                    LIMIT ?
                    """,
                    (limit,),
                ).fetchall()
            except sqlite3.Error as exc:
                logger.error("Failed reading permission audit log: {}", exc)
                raise PermissionStoreError("Unable to read permission audit log.") from exc

        return [
            {
                "id": row["id"],
                "timestamp": row["timestamp"],
                "event_type": row["event_type"],
                "action": row["action"],
                "tier": row["tier"],
                "grant_type": row["grant_type"],
                "target": row["target"],
                "outcome": row["outcome"],
                "reason": row["reason"],
            }
            for row in rows
        ]

    @staticmethod
    def _sanitize_short(value: Optional[str], *, max_len: int) -> Optional[str]:
        if value is None:
            return None
        cleaned = " ".join(str(value).split())
        return cleaned[:max_len]

    def close(self) -> None:
        with self._lock:
            if self._conn is not None:
                try:
                    self._conn.close()
                except sqlite3.Error:
                    pass
                finally:
                    self._conn = None
