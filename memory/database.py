"""SQLite persistence layer for ULTRON's memory subsystem."""

from __future__ import annotations

import sqlite3
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, List, Optional, Sequence, Union

from config.settings import Settings
from core.logger import logger


class MemoryStoreError(RuntimeError):
    """Unified exception for memory storage, validation, and privacy errors."""


class MemoryValidationError(MemoryStoreError):
    """Raised when a memory operation receives invalid or disallowed input."""


_SCHEMA_VERSION = 2

_SCHEMA_STATEMENTS = (
    """
    CREATE TABLE IF NOT EXISTS schema_version (
        version INTEGER PRIMARY KEY,
        applied_at TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS memories (
        id TEXT PRIMARY KEY,
        content TEXT NOT NULL,
        category TEXT NOT NULL,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL,
        tags TEXT NOT NULL DEFAULT '[]',
        importance REAL NOT NULL DEFAULT 0.5,
        source TEXT NOT NULL DEFAULT 'user',
        status TEXT NOT NULL DEFAULT 'active',
        layer TEXT NOT NULL DEFAULT 'long_term',
        project_id TEXT,
        content_hash TEXT,
        access_count INTEGER NOT NULL DEFAULT 0,
        last_accessed_at TEXT,
        expires_at TEXT
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_memories_status_category
        ON memories (status, category)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_memories_status_updated
        ON memories (status, updated_at DESC)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_memories_status_importance
        ON memories (status, importance DESC)
    """,
    """
    CREATE TABLE IF NOT EXISTS preferences (
        key TEXT PRIMARY KEY,
        value TEXT NOT NULL,
        category TEXT NOT NULL DEFAULT 'general',
        updated_at TEXT NOT NULL,
        source TEXT NOT NULL DEFAULT 'user_approved'
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS projects (
        id TEXT PRIMARY KEY,
        name TEXT NOT NULL UNIQUE,
        description TEXT NOT NULL DEFAULT '',
        status TEXT NOT NULL DEFAULT 'active',
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS tasks_history (
        id TEXT PRIMARY KEY,
        project_id TEXT,
        goal TEXT NOT NULL,
        status TEXT NOT NULL,
        summary TEXT NOT NULL DEFAULT '',
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS episodes (
        id TEXT PRIMARY KEY,
        summary TEXT NOT NULL,
        project_id TEXT,
        tags TEXT NOT NULL DEFAULT '[]',
        importance REAL NOT NULL DEFAULT 0.6,
        source TEXT NOT NULL DEFAULT 'user_approved',
        created_at TEXT NOT NULL,
        content_hash TEXT
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS memory_embeddings (
        memory_id TEXT PRIMARY KEY,
        model TEXT NOT NULL,
        vector BLOB NOT NULL,
        updated_at TEXT NOT NULL,
        FOREIGN KEY (memory_id) REFERENCES memories(id) ON DELETE CASCADE
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS memory_rejections (
        content_hash TEXT PRIMARY KEY,
        rejected_at TEXT NOT NULL,
        reason TEXT NOT NULL DEFAULT 'user_denied'
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS memory_audit_log (
        id TEXT PRIMARY KEY,
        timestamp TEXT NOT NULL,
        event_type TEXT NOT NULL,
        memory_id TEXT,
        layer TEXT,
        outcome TEXT NOT NULL,
        detail TEXT NOT NULL DEFAULT ''
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_memory_audit_timestamp
        ON memory_audit_log (timestamp DESC)
    """,
)

_OPTIONAL_MEMORY_COLUMNS = (
    ("layer", "TEXT NOT NULL DEFAULT 'long_term'"),
    ("project_id", "TEXT"),
    ("content_hash", "TEXT"),
    ("access_count", "INTEGER NOT NULL DEFAULT 0"),
    ("last_accessed_at", "TEXT"),
    ("expires_at", "TEXT"),
)

_FTS5_STATEMENTS = (
    """
    CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(
        content,
        tags,
        category,
        layer,
        content='memories',
        content_rowid='rowid'
    )
    """,
    """
    CREATE TRIGGER IF NOT EXISTS memories_ai AFTER INSERT ON memories BEGIN
        INSERT INTO memories_fts(rowid, content, tags, category, layer)
        VALUES (new.rowid, new.content, new.tags, new.category, new.layer);
    END
    """,
    """
    CREATE TRIGGER IF NOT EXISTS memories_ad AFTER DELETE ON memories BEGIN
        INSERT INTO memories_fts(memories_fts, rowid, content, tags, category, layer)
        VALUES ('delete', old.rowid, old.content, old.tags, old.category, old.layer);
    END
    """,
    """
    CREATE TRIGGER IF NOT EXISTS memories_au AFTER UPDATE ON memories BEGIN
        INSERT INTO memories_fts(memories_fts, rowid, content, tags, category, layer)
        VALUES ('delete', old.rowid, old.content, old.tags, old.category, old.layer);
        INSERT INTO memories_fts(rowid, content, tags, category, layer)
        VALUES (new.rowid, new.content, new.tags, new.category, new.layer);
    END
    """,
)


class MemoryDatabase:
    """Thread-safe local SQLite storage and transactions for persistent memories."""

    def __init__(self, db_path: Optional[Union[str, Path]] = None) -> None:
        resolved = db_path if db_path is not None else Settings().db_path
        path_str = str(resolved).strip()
        if not path_str:
            raise MemoryValidationError("Database path must be a non-empty string.")
        self._db_path = path_str
        self._lock = threading.RLock()
        self._tx_local = threading.local()
        self._conn: Optional[sqlite3.Connection] = None
        self._fts5_enabled = False
        self._ensure_parent_dir()
        self.initialize()

    @property
    def db_path(self) -> str:
        return self._db_path

    @property
    def fts5_enabled(self) -> bool:
        return self._fts5_enabled

    def _tx_depth(self) -> int:
        return int(getattr(self._tx_local, "depth", 0))

    def _set_tx_depth(self, value: int) -> None:
        self._tx_local.depth = value

    def _ensure_parent_dir(self) -> None:
        if self._db_path == ":memory:" or self._db_path.startswith("file:"):
            return
        parent = Path(self._db_path).parent
        if str(parent) not in ("", "."):
            try:
                parent.mkdir(parents=True, exist_ok=True)
            except OSError as exc:
                logger.error("Failed to create memory database directory: {}", exc)
                raise MemoryStoreError("Unable to initialize persistent memory storage.") from exc

    def _get_connection(self) -> sqlite3.Connection:
        with self._lock:
            if self._conn is None:
                try:
                    conn = sqlite3.connect(
                        self._db_path,
                        timeout=5.0,
                        isolation_level=None,
                        check_same_thread=False,
                    )
                    conn.row_factory = sqlite3.Row
                    conn.execute("PRAGMA foreign_keys = ON")
                    conn.execute("PRAGMA busy_timeout = 5000")
                    if self._db_path != ":memory:" and not self._db_path.startswith("file:"):
                        conn.execute("PRAGMA journal_mode = WAL")
                    self._conn = conn
                except sqlite3.Error as exc:
                    logger.error("SQLite connection failure: {}", exc)
                    raise MemoryStoreError("Unable to connect to persistent memory storage.") from exc
            return self._conn

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        """Execute database statements atomically inside a thread-safe transaction."""
        with self._lock:
            conn = self._get_connection()
            depth = self._tx_depth()
            if depth > 0:
                self._set_tx_depth(depth + 1)
                try:
                    yield conn
                finally:
                    self._set_tx_depth(depth)
                return
            self._set_tx_depth(1)
            try:
                conn.execute("BEGIN")
                yield conn
                conn.execute("COMMIT")
            except MemoryStoreError:
                self._safe_rollback(conn)
                raise
            except sqlite3.Error as exc:
                self._safe_rollback(conn)
                logger.error("SQLite transaction failed: {}", exc)
                raise MemoryStoreError("Unable to complete memory database operation.") from exc
            except Exception:
                self._safe_rollback(conn)
                raise
            finally:
                self._set_tx_depth(0)

    @staticmethod
    def _safe_rollback(conn: sqlite3.Connection) -> None:
        try:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
        except sqlite3.Error:
            pass

    def initialize(self) -> None:
        """Create required tables, run idempotent v2 migrations, and enable FTS5."""
        from datetime import datetime, timezone

        try:
            with self.transaction() as conn:
                for statement in _SCHEMA_STATEMENTS:
                    conn.execute(statement)
                self._ensure_memory_columns(conn)
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_memories_content_hash ON memories (content_hash)"
                )
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_memories_status_layer ON memories (status, layer)"
                )
                fts_existed = (
                    conn.execute(
                        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='memories_fts'"
                    ).fetchone()
                    is not None
                )
                try:
                    for stmt in _FTS5_STATEMENTS:
                        conn.execute(stmt)
                    if not fts_existed:
                        conn.execute("INSERT INTO memories_fts(memories_fts) VALUES('rebuild')")
                    self._fts5_enabled = True
                except sqlite3.OperationalError as exc:
                    logger.warning("SQLite FTS5 unavailable; falling back to LIKE search: {}", exc)
                    self._fts5_enabled = False
                conn.execute(
                    "INSERT OR IGNORE INTO schema_version (version, applied_at) VALUES (?, ?)",
                    (_SCHEMA_VERSION, datetime.now(timezone.utc).isoformat()),
                )
        except MemoryStoreError:
            raise
        except sqlite3.Error as exc:
            logger.error("SQLite schema initialization failed: {}", exc)
            raise MemoryStoreError("Unable to initialize persistent memory schema.") from exc

    @staticmethod
    def _ensure_memory_columns(conn: sqlite3.Connection) -> None:
        existing = {row["name"] for row in conn.execute("PRAGMA table_info(memories)").fetchall()}
        for col_name, col_def in _OPTIONAL_MEMORY_COLUMNS:
            if col_name not in existing:
                conn.execute(f"ALTER TABLE memories ADD COLUMN {col_name} {col_def}")

    def execute(self, sql: str, params: Sequence[Any] = ()) -> int:
        """Execute a parameterized write statement and return affected row count."""
        try:
            with self.transaction() as conn:
                cursor = conn.execute(sql, tuple(params))
                return cursor.rowcount
        except MemoryStoreError:
            raise
        except sqlite3.Error as exc:
            logger.error("SQLite write error: {}", exc)
            raise MemoryStoreError("Unable to update persistent memory storage.") from exc

    def fetchone(self, sql: str, params: Sequence[Any] = ()) -> Optional[sqlite3.Row]:
        """Execute a parameterized query and return one row or ``None``."""
        with self._lock:
            try:
                conn = self._get_connection()
                cursor = conn.execute(sql, tuple(params))
                return cursor.fetchone()
            except sqlite3.Error as exc:
                logger.error("SQLite read error: {}", exc)
                raise MemoryStoreError("Unable to read persistent memory storage.") from exc

    def fetchall(self, sql: str, params: Sequence[Any] = ()) -> List[sqlite3.Row]:
        """Execute a parameterized query and return all matching rows."""
        with self._lock:
            try:
                conn = self._get_connection()
                cursor = conn.execute(sql, tuple(params))
                return cursor.fetchall()
            except sqlite3.Error as exc:
                logger.error("SQLite read error: {}", exc)
                raise MemoryStoreError("Unable to read persistent memory storage.") from exc

    def close(self) -> None:
        """Close the underlying SQLite connection safely."""
        with self._lock:
            if self._conn is not None:
                try:
                    self._conn.close()
                except sqlite3.Error:
                    pass
                finally:
                    self._conn = None
                    self._set_tx_depth(0)

    def __enter__(self) -> MemoryDatabase:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()
