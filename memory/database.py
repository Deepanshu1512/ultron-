"""SQLite persistence layer for ULTRON's memory subsystem."""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, List, Optional, Sequence, Union

from config.settings import Settings
from core.logger import logger


class MemoryStoreError(RuntimeError):
    """Unified exception for memory storage, validation, and privacy errors."""


class MemoryValidationError(MemoryStoreError):
    """Raised when a memory operation receives invalid or disallowed input."""


_SCHEMA_STATEMENTS = (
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
        status TEXT NOT NULL DEFAULT 'active'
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
)


class MemoryDatabase:
    """Manage local SQLite storage and transactions for persistent memories."""

    def __init__(self, db_path: Optional[Union[str, Path]] = None) -> None:
        resolved = db_path if db_path is not None else Settings().db_path
        path_str = str(resolved).strip()
        if not path_str:
            raise MemoryValidationError("Database path must be a non-empty string.")
        self._db_path = path_str
        self._conn: Optional[sqlite3.Connection] = None
        self._in_transaction = False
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
                logger.error("Failed to create memory database directory: {}", exc)
                raise MemoryStoreError("Unable to initialize persistent memory storage.") from exc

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
                conn.execute("PRAGMA foreign_keys = ON")
                self._conn = conn
            except sqlite3.Error as exc:
                logger.error("SQLite connection failure: {}", exc)
                raise MemoryStoreError("Unable to connect to persistent memory storage.") from exc
        return self._conn

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        """Execute database statements atomically inside a transaction."""
        conn = self._get_connection()
        if self._in_transaction:
            yield conn
            return
        self._in_transaction = True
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
            self._in_transaction = False

    @staticmethod
    def _safe_rollback(conn: sqlite3.Connection) -> None:
        try:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
        except sqlite3.Error:
            pass

    def initialize(self) -> None:
        """Create required tables and indexes if they do not exist."""
        try:
            with self.transaction() as conn:
                for statement in _SCHEMA_STATEMENTS:
                    conn.execute(statement)
        except MemoryStoreError:
            raise
        except sqlite3.Error as exc:
            logger.error("SQLite schema initialization failed: {}", exc)
            raise MemoryStoreError("Unable to initialize persistent memory schema.") from exc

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
        try:
            conn = self._get_connection()
            cursor = conn.execute(sql, tuple(params))
            return cursor.fetchone()
        except sqlite3.Error as exc:
            logger.error("SQLite read error: {}", exc)
            raise MemoryStoreError("Unable to read persistent memory storage.") from exc

    def fetchall(self, sql: str, params: Sequence[Any] = ()) -> List[sqlite3.Row]:
        """Execute a parameterized query and return all matching rows."""
        try:
            conn = self._get_connection()
            cursor = conn.execute(sql, tuple(params))
            return cursor.fetchall()
        except sqlite3.Error as exc:
            logger.error("SQLite read error: {}", exc)
            raise MemoryStoreError("Unable to read persistent memory storage.") from exc

    def close(self) -> None:
        """Close the underlying SQLite connection safely."""
        if self._conn is not None:
            try:
                self._conn.close()
            except sqlite3.Error:
                pass
            finally:
                self._conn = None
                self._in_transaction = False

    def __enter__(self) -> MemoryDatabase:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()
