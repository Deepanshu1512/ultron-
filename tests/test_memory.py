import sqlite3

import pytest

from core.context_manager import ContextManager
from memory.database import MemoryDatabase, MemoryStoreError, MemoryValidationError
from memory.long_term import MemoryCategory, MemoryRecord, MemoryStatus
from memory.memory_manager import MemoryManager
from memory.short_term import ShortTermMemory


def test_database_initializes_tables_and_indexes(tmp_path):
    db_file = tmp_path / "nested" / "ultron_test.db"
    db = MemoryDatabase(db_path=db_file)
    try:
        assert db_file.exists()
        tables = {
            row["name"]
            for row in db.fetchall("SELECT name FROM sqlite_master WHERE type = 'table'")
        }
        indexes = {
            row["name"]
            for row in db.fetchall("SELECT name FROM sqlite_master WHERE type = 'index'")
        }
        assert "memories" in tables
        assert "idx_memories_status_category" in indexes
        assert "idx_memories_status_updated" in indexes
        assert "idx_memories_status_importance" in indexes
    finally:
        db.close()


def test_database_transaction_rolls_back_on_error(tmp_path):
    db = MemoryDatabase(db_path=tmp_path / "tx.db")
    try:
        with pytest.raises(RuntimeError):
            with db.transaction() as conn:
                conn.execute(
                    """
                    INSERT INTO memories (id, content, category, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    ("tx1", "Should roll back", "general", "2026-01-01", "2026-01-01"),
                )
                raise RuntimeError("abort")
        assert db.fetchone("SELECT id FROM memories WHERE id = ?", ("tx1",)) is None
    finally:
        db.close()


def test_memory_crud_and_actual_deletion(tmp_path):
    db_path = tmp_path / "crud.db"
    mgr = MemoryManager(db_path=db_path)
    try:
        created = mgr.add_memory(
            "User prefers dark mode in terminal",
            category=MemoryCategory.PREFERENCE,
            tags=["UI", "Terminal", "ui"],
            importance=0.9,
            source="explicit",
        )
        other = mgr.add_memory(
            "Primary language is Python",
            category=MemoryCategory.FACT,
            importance=0.7,
        )
        assert isinstance(created, MemoryRecord)
        assert created.id
        assert created.category == "preference"
        assert created.tags == ["ui", "terminal"]
        assert created.importance == 0.9
        assert created.source == "explicit"
        assert created.status == MemoryStatus.ACTIVE.value

        fetched = mgr.retrieve_memory(created.id)
        assert fetched == created
        assert mgr.retrieve_memory("does-not-exist") is None

        updated = mgr.update_memory(
            created.id,
            content="User prefers high-contrast dark mode",
            importance=0.95,
            tags=["ui", "accessibility"],
        )
        assert updated.content == "User prefers high-contrast dark mode"
        assert updated.importance == 0.95
        assert updated.tags == ["ui", "accessibility"]
        assert updated.updated_at >= created.updated_at
        # Unrelated record remains untouched.
        assert mgr.retrieve_memory(other.id) == other

        assert mgr.delete_memory(created.id) is True
        assert mgr.delete_memory(created.id) is False
        assert mgr.retrieve_memory(created.id) is None

        # Verify deletion physically removed the SQLite row.
        raw_row = mgr.database.fetchone("SELECT * FROM memories WHERE id = ?", (created.id,))
        assert raw_row is None
        assert mgr.retrieve_memory(other.id) == other
    finally:
        mgr.close()


def test_category_filtering_and_episodic_memory(tmp_path):
    mgr = MemoryManager(db_path=tmp_path / "categories.db")
    try:
        pref = mgr.add_memory("Uses Neovim", category=MemoryCategory.PREFERENCE)
        proj = mgr.add_memory("Building ULTRON assistant", category=MemoryCategory.PROJECT)
        fact = mgr.add_memory("Lives in UTC+5:30", category=MemoryCategory.FACT)
        freq = mgr.add_memory("Runs pytest with -p no:cacheprovider", category=MemoryCategory.FREQUENT)
        ep = mgr.add_episodic_memory("Completed Milestone 3 terminal interface", tags=["milestone"])

        assert [r.id for r in mgr.list_memories(category="preference")] == [pref.id]
        assert [r.id for r in mgr.list_memories(category="project")] == [proj.id]
        assert [r.id for r in mgr.list_memories(category="fact")] == [fact.id]
        assert [r.id for r in mgr.list_memories(category="frequent")] == [freq.id]
        assert [r.id for r in mgr.list_memories(category="episodic")] == [ep.id]
        assert len(mgr.list_memories()) == 5
    finally:
        mgr.close()


def test_search_relevance_and_like_wildcard_safety(tmp_path):
    mgr = MemoryManager(db_path=tmp_path / "search.db")
    try:
        low = mgr.add_memory("Likes tea", category="preference", importance=0.2)
        high = mgr.add_memory(
            "User prefers Python and pytest for backend work",
            category="preference",
            tags=["python", "testing"],
            importance=0.9,
        )
        pct = mgr.add_memory("100% local SQLite storage", category="fact", importance=0.6)

        results = mgr.search_memories("What python testing tools do I prefer?", limit=2)
        assert results
        assert results[0].id == high.id
        assert low.id not in [r.id for r in results]

        # SQLite wildcard characters must be treated literally.
        pct_results = mgr.search_memories("100%", limit=5)
        assert [r.id for r in pct_results] == [pct.id]
        assert mgr.search_memories("   ") == []
    finally:
        mgr.close()


def test_persistence_across_manager_restarts(tmp_path):
    db_path = tmp_path / "restart.db"

    first_mgr = MemoryManager(db_path=db_path)
    saved = first_mgr.add_memory(
        "Project codename is Helios",
        category=MemoryCategory.PROJECT,
        tags=["helios"],
        importance=0.85,
    )
    first_mgr.close()

    restarted_mgr = MemoryManager(db_path=db_path)
    try:
        loaded = restarted_mgr.retrieve_memory(saved.id)
        assert loaded == saved
        searched = restarted_mgr.search_memories("Helios")
        assert [r.id for r in searched] == [saved.id]
    finally:
        restarted_mgr.close()


def test_clear_memory_by_category_and_all(tmp_path):
    mgr = MemoryManager(db_path=tmp_path / "clear.db")
    try:
        mgr.add_memory("Pref A", category="preference")
        mgr.add_memory("Fact B", category="fact")
        assert mgr.clear_memory(category="preference") == 1
        remaining = mgr.list_memories()
        assert len(remaining) == 1
        assert remaining[0].content == "Fact B"
        assert mgr.clear_memory() == 1
        assert mgr.list_memories() == []
    finally:
        mgr.close()


def test_privacy_and_input_validation(tmp_path):
    mgr = MemoryManager(db_path=tmp_path / "privacy.db")
    try:
        for secret in (
            "password=mysecretpass",
            "api_key: supersecret123",
            "sk-1234567890abcdefghijklmnop",
            "-----BEGIN RSA PRIVATE KEY-----",
            "My password is hunter2",
        ):
            with pytest.raises(MemoryValidationError):
                mgr.add_memory(secret)

        with pytest.raises(MemoryValidationError):
            mgr.add_memory("   ")
        with pytest.raises(MemoryValidationError):
            mgr.add_memory("Valid text", category="invalid-cat")
        with pytest.raises(MemoryValidationError):
            mgr.add_memory("Valid text", importance=1.5)
        with pytest.raises(MemoryValidationError):
            mgr.add_memory("Valid text", tags="not-a-list")  # type: ignore[arg-type]
        with pytest.raises(MemoryStoreError):
            mgr.update_memory("missing-id", content="Updated")
        assert mgr.list_memories() == []
    finally:
        mgr.close()


def test_malformed_database_records_handled_safely(tmp_path):
    db_path = tmp_path / "malformed.db"
    mgr = MemoryManager(db_path=db_path)
    try:
        valid = mgr.add_memory("Healthy memory")
        with mgr.database.transaction() as conn:
            conn.execute(
                """
                INSERT INTO memories (id, content, category, created_at, updated_at, tags, importance, source, status)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                ("bad_tags", "Corrupted tags memory", "weird", "t1", "t2", "{not-json", 99.0, "", "active"),
            )
            conn.execute(
                """
                INSERT INTO memories (id, content, category, created_at, updated_at, tags, importance, source, status)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                ("empty_content", "   ", "general", "t1", "t2", "[]", 0.5, "user", "active"),
            )

        listed = mgr.list_memories()
        ids = {item.id for item in listed}
        assert valid.id in ids
        assert "bad_tags" in ids
        assert "empty_content" not in ids

        bad = mgr.retrieve_memory("bad_tags")
        assert bad is not None
        assert bad.tags == []
        assert bad.category == "general"
        assert bad.importance == 1.0
        assert bad.source == "unknown"
    finally:
        mgr.close()


def test_sql_errors_wrapped_without_exposing_sql_details(tmp_path):
    db_path = tmp_path / "broken.db"
    mgr = MemoryManager(db_path=db_path)
    try:
        mgr.database.execute("DROP TABLE memories")
        with pytest.raises(MemoryStoreError) as exc_info:
            mgr.list_memories()
        msg = str(exc_info.value).lower()
        assert "sqlite" not in msg
        assert "select" not in msg
    finally:
        mgr.close()


def test_short_term_memory_uses_context_manager():
    ctx = ContextManager(message_limit=2)
    stm = ShortTermMemory(context_manager=ctx)
    stm.add_message({"role": "user", "content": "hi"})
    assert stm.get_recent_messages() == [{"role": "user", "content": "hi"}]
    stm.clear()
    assert ctx.get_recent_messages() == []
