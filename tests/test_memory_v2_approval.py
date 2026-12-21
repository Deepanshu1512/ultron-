"""Tests for Phase 2 — Permission-First Multi-Layer Memory v2 & SQLite FTS5."""

from __future__ import annotations

import sqlite3

from core.events import EventKind, RuntimeEventBus
from core.execution_engine import ExecutionEngine
from core.orchestrator import Orchestrator
from core.permission_store import PermissionStore
from core.permissions import PermissionEngine
from interface.terminal import TerminalSession
from memory.database import MemoryDatabase
from memory.long_term import MemoryCategory, MemoryLayer
from memory.memory_manager import MemoryManager


class _FakeLLM:
    def __init__(self, reply: str = "Got it.") -> None:
        self._reply = reply
        self.config = type("Cfg", (), {"model": "fake", "base_url": "http://localhost:11434"})()

    def generate(self, prompt: str):
        return type("Resp", (), {"response": self._reply})()

    def check_connection(self):
        return True

    def model_exists(self, _name: str):
        return True


def test_legacy_v1_database_migrates_to_v2_with_fts5_rebuild(tmp_path):
    db_path = tmp_path / "legacy_mem.db"
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        """
        CREATE TABLE memories (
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
        """
    )
    conn.execute(
        """
        INSERT INTO memories (id, content, category, created_at, updated_at, tags, importance, source, status)
        VALUES ('old1', 'User builds autonomous robotics drones', 'project',
                '2026-11-01T00:00:00+00:00', '2026-11-01T00:00:00+00:00', '["robotics"]', 0.8, 'user', 'active')
        """
    )
    conn.commit()
    conn.close()

    db = MemoryDatabase(db_path=db_path)
    mm = MemoryManager(database=db)
    try:
        assert db.fts5_enabled is True
        hits = mm.search_memories("robotics drones")
        assert [h.id for h in hits] == ["old1"]
        assert hits[0].layer == MemoryLayer.LONG_TERM.value
    finally:
        mm.close()
        db.close()


def test_orchestrator_never_auto_saves_memory_and_requires_explicit_approval(tmp_path):
    db_path = tmp_path / "perm_first.db"
    bus = RuntimeEventBus()
    events = []
    bus.subscribe(lambda ev: events.append(ev), kinds={EventKind.MEMORY_EVENT})

    perm = PermissionEngine(store=PermissionStore(db_path=db_path))
    mem = MemoryManager(db_path=db_path, event_bus=bus)
    orch = Orchestrator(
        execution_engine=ExecutionEngine(permission_engine=perm),
        llm_manager=_FakeLLM("Python is great!"),
        memory_manager=mem,
        event_bus=bus,
    )
    try:
        # Turn 1 contains a clear preference — MUST NOT auto-save to SQLite!
        res = orch.process_input("I prefer dark mode themes and concise Python answers.")
        assert res["status"] == "COMPLETED"
        assert mem.list_memories() == []
        proposal = res["result"].get("memory_proposal")
        assert proposal is not None
        assert proposal["category"] == MemoryCategory.PREFERENCE.value
        assert proposal["layer"] == MemoryLayer.PREFERENCE.value
        assert any(ev.payload.get("op") == "proposal_created" for ev in events)

        # User explicitly approves with an edit.
        saved = mem.approval_manager.approve(
            proposal["proposal_id"],
            edited_content="Prefers dark mode themes and concise Python answers.",
        )
        assert saved.source == "user_approved"
        assert len(mem.list_memories()) == 1

        audit = mem.get_audit_log(limit=10)
        event_types = {ev["event_type"] for ev in audit}
        assert "PROPOSAL_CREATED" in event_types
        assert "APPROVED_SAVE" in event_types
    finally:
        mem.close()
        perm.close()


def test_denied_memory_is_discarded_and_never_reproposed(tmp_path):
    db_path = tmp_path / "deny_mem.db"
    mem = MemoryManager(db_path=db_path)
    try:
        unique_fact = "My favorite snack is spicy mango pickle chips."
        prop = mem.approval_manager.propose_from_turn(unique_fact)
        assert prop is not None
        assert mem.approval_manager.deny(prop.proposal_id) is True

        # Must NOT be saved in memories, nor raw text kept in rejections/audit tables.
        assert mem.list_memories() == []
        rej_rows = mem.database.fetchall("SELECT * FROM memory_rejections")
        assert len(rej_rows) == 1
        assert "spicy mango pickle" not in str(dict(rej_rows[0])).lower()
        assert "spicy mango pickle" not in str(mem.get_audit_log(limit=20)).lower()

        # Re-mentioning with different casing/whitespace/punctuation MUST NOT re-ask.
        assert mem.approval_manager.propose_from_turn("  my favorite snack is spicy mango pickle chips!  ") is None
        assert mem.approval_manager.list_pending() == []
    finally:
        mem.close()


def test_evaluator_ignores_casual_questions_commands_secrets_and_duplicates(tmp_path):
    mem = MemoryManager(db_path=tmp_path / "eval_mem.db")
    try:
        mgr = mem.approval_manager
        for skip in (
            "hi",
            "thanks",
            "What is my favorite color?",
            "/memory list",
            "My password is SuperSecretValue123",
            "Remember api_key=sk-or-v1-1234567890abcdef1234567890",
            "Remember otp: 482910",
        ):
            assert mgr.propose_from_turn(skip) is None

        # Existing saved memory suppresses exact and near-duplicate proposals.
        mem.add_memory("I work on ULTRON personal AI assistant", category=MemoryCategory.PROJECT)
        assert mgr.propose_from_turn("I work on ULTRON personal AI assistant.") is None
        assert mgr.propose_from_turn("I work on the ULTRON personal AI assistant") is None
    finally:
        mem.close()


def test_fts5_hybrid_retrieval_triggers_escaping_vectors_and_budget(tmp_path):
    mem = MemoryManager(db_path=tmp_path / "fts_mem.db")
    try:
        r1 = mem.add_memory(
            "Developing PySide6 desktop HUD with Steel Cyan orb",
            category=MemoryCategory.PROJECT,
            project_id="ultron",
            tags=["ui", "pyside6"],
            importance=0.9,
        )
        r2 = mem.add_memory(
            "Weekly grocery reminder for oats and coffee beans",
            category=MemoryCategory.GENERAL,
            importance=0.3,
        )
        r3 = mem.add_episodic_memory(
            "Completed Phase 1 hybrid AI router verification",
            project_id="ultron",
            tags=["milestone", "router"],
            importance=0.85,
        )
        assert mem.database.fts5_enabled is True

        # Trigger sync on update & delete.
        mem.update_memory(r1.id, content="Developing PySide6 HUD with Crimson Core orb")
        assert mem.search_memories("Crimson Core")[0].id == r1.id
        assert not any(hit.id == r1.id for hit in mem.search_memories("Steel Cyan"))

        # Special FTS5 operator characters must never crash search.
        _ = mem.search_memories('Crimson AND ("Core"* OR NOT :broken)')

        # Access count increments on retrieval hit.
        refreshed = mem.retrieve_memory(r1.id)
        assert refreshed is not None and refreshed.access_count >= 1

        # Optional vector similarity boost finds semantic neighbor.
        mem.store_embedding(r2.id, "tiny-test-embed", (0.9, 0.1, 0.0))
        vec_hits = mem.search_memories("breakfast", query_embedding=(0.95, 0.05, 0.0))
        assert any(hit.id == r2.id for hit in vec_hits)

        # Preferences + budgeted context bundle + provenance IDs.
        mem.set_preference("theme", "Steel Cyan")
        assert mem.get_preference("theme") == "Steel Cyan"
        bundle = mem.retrieve_context_bundle("Crimson Phase 1", max_chars=220, project_id="ultron")
        assert bundle.total_chars <= 220
        assert len(bundle.provenance_ids) >= 1
        prompt_block = bundle.format_for_prompt()
        assert "theme: Steel Cyan" in prompt_block

        # Delete removes from FTS5 and episodes table.
        assert mem.delete_memory(r3.id) is True
        assert not any(hit.id == r3.id for hit in mem.search_memories("hybrid AI router"))
        assert mem.database.fetchone("SELECT 1 FROM episodes WHERE id = ?", (r3.id,)) is None
    finally:
        mem.close()


def test_terminal_permission_first_memory_workflow(tmp_path):
    db_path = tmp_path / "term_mem_v2.db"
    perm = PermissionEngine(store=PermissionStore(db_path=db_path))
    mem = MemoryManager(db_path=db_path)
    orch = Orchestrator(
        execution_engine=ExecutionEngine(permission_engine=perm),
        llm_manager=_FakeLLM("Noted."),
        memory_manager=mem,
    )
    outputs = []
    session = TerminalSession(orch, reader=lambda _p: "yes", writer=outputs.append)
    try:
        session.handle_message("I prefer using local Ollama whenever offline.")
        assert any("Memory suggestion" in line for line in outputs)
        assert mem.list_memories() == []

        pending = mem.approval_manager.list_pending()
        assert len(pending) == 1
        pid = pending[0].proposal_id

        session.handle_command("/memory pending")
        assert any(pid in line for line in outputs)

        session.handle_command(f"/memory approve {pid}")
        saved = mem.list_memories()
        assert len(saved) == 1
        mid = saved[0].id

        session.handle_command(f"/memory edit {mid} Prefers local Ollama when offline.")
        assert mem.retrieve_memory(mid).content == "Prefers local Ollama when offline."

        session.handle_command("/memory audit 5")
        assert any("APPROVED_SAVE" in line for line in outputs)

        # Second proposal denied via CLI.
        session.handle_message("Remember I live in Bengaluru.")
        pid2 = mem.approval_manager.list_pending()[0].proposal_id
        session.handle_command(f"/memory deny {pid2}")
        assert any("will not ask about it again" in line for line in outputs)
        assert mem.approval_manager.propose_from_turn("Remember I live in Bengaluru!") is None
    finally:
        session.close()
