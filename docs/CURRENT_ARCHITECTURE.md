# ULTRON — Current Architecture

**Audit Date:** 2026-12-21  
**Repository:** `c:\Users\ravin\OneDrive\Desktop\ULTRON\ULTRON`  
**Platform Baseline:** Windows 11 · Python 3.12 · 16 GB RAM · Local Ollama (`qwen2.5-coder:3b`)  
**Verified Test Baseline:** `138 passed, 0 failed` (`84` deprecation warnings from `datetime.utcnow()` in `core/task_manager.py:62`), run under `QT_QPA_PLATFORM=offscreen`.  
**Database Baseline (`ultron.db`):** 3 tables — `memories` (0 rows), `permissions` (0 rows), `permission_audit_log` (6 rows).

> Note on Git inspection: `.git` contains `main` and `develop` branch refs, matching `docs/ULTRON_DEVELOPMENT_STATE.md`. Running `git status` / `git log` in the current shell session returned `Access is denied`, so uncommitted changes were not inspected via git CLI. No existing source files, tests, or databases were modified during this audit.

---

## 1. High-Level Layer Architecture

ULTRON is organized as a modular, local-first layered Python application with a strong default-deny permission core separating user interfaces and LLM outputs from OS execution.

```mermaid
flowchart TD
    subgraph UI["Interface Layer"]
        CLI["interface/terminal.py<br/>(TerminalSession)"]
        GUI["interface/desktop.py<br/>+ interface/desktop_ui/*<br/>(UltronMainWindow / PySide6)"]
        Backend["interface/desktop_ui/backend.py<br/>(DesktopBackendService + RLock)"]
        Workers["interface/desktop_ui/workers.py<br/>(QThreadPool / WorkerCoordinator)"]
        GUI --> Workers --> Backend
    end

    subgraph Voice["Voice Layer (Explicit-Only)"]
        VCM["voice/conversation.py<br/>(VoiceConversationManager)"]
        STT["voice/speech_recognition.py<br/>(FasterWhisperBackend + sounddevice)"]
        TTS["voice/speech_generation.py<br/>(WindowsSapiTTSEngine / PowerShell)"]
        VCM --> STT
        VCM --> TTS
    end

    subgraph Core["Core Orchestration & Security"]
        Orch["core/orchestrator.py<br/>(Orchestrator)"]
        TaskMgr["core/task_manager.py<br/>(TaskManager)"]
        CtxMgr["core/context_manager.py<br/>(ContextManager)"]
        ExecEng["core/execution_engine.py<br/>(ExecutionEngine)"]
        PermEng["core/permissions.py<br/>(PermissionEngine)"]
        PermStore["core/permission_store.py<br/>(PermissionStore -> SQLite)"]
        Logger["core/logger.py<br/>(Loguru file sink)"]
        Orch --> TaskMgr
        Orch --> CtxMgr
        Orch --> ExecEng
        ExecEng --> PermEng
        PermEng --> PermStore
    end

    subgraph Brain["Intelligence Layer"]
        LLM["brain/llm_manager.py<br/>(LLMManager -> Ollama /api/generate)"]
    end

    subgraph Memory["Memory Layer"]
        MemMgr["memory/memory_manager.py<br/>(MemoryManager)"]
        ShortMem["memory/short_term.py<br/>(ShortTermMemory)"]
        LongMem["memory/long_term.py<br/>(MemoryRecord, validators, secret guard)"]
        MemDB["memory/database.py<br/>(MemoryDatabase -> SQLite)"]
        MemMgr --> ShortMem --> CtxMgr
        MemMgr --> LongMem
        MemMgr --> MemDB
    end

    subgraph Automation["Computer Automation & System Layer"]
        Comp["automation/computer.py<br/>(ComputerAutomation)"]
        Apps["system/application_manager.py"]
        Files["system/file_manager.py"]
        Screen["system/screen_observer.py"]
        Mouse["system/mouse_controller.py"]
        Kbd["system/keyboard_controller.py"]
        Mon["system/monitoring.py"]
        Comp --> Apps
        Comp --> Files
        Comp --> Screen
        Comp --> Mouse
        Comp --> Kbd
        Comp --> Mon
    end

    CLI --> Orch
    CLI --> VCM
    Backend --> Orch
    VCM --> Orch
    Orch --> LLM
    Orch --> MemMgr
    Orch --> Comp
    Comp --> ExecEng
```

---

## 2. Implemented Capabilities by Module

### 2.1 Configuration & Entry Points
- **`main.py`** (17 lines): Launches CLI via `interface.terminal.build_application()`, runs interactive loop, and closes owned resources in `finally`.
- **`interface/desktop.py`** (131 lines): Launches PySide6 Desktop Command Center via `build_desktop_application()` and `DesktopSession`. Manages clean teardown of workers, voice, HTTP clients, memory DB, and permission store. Note: `voice_manager` defaults to `None` when launched standalone.
- **`config/settings.py`** (33 lines): `pydantic-settings` `BaseSettings` with `ULTRON_` env prefix. Fields: `app_name`, `log_file`, `db_path`, `ollama_base_url`, `ollama_model`, `ollama_timeout`, `ollama_temperature`, `ollama_max_tokens`, `ollama_system_prompt`.
- **`.env.example`**: Safe template matching `Settings` fields with no secrets.
- **`core/logger.py`** (26 lines): Single-init Loguru file logger (`10 MB` rotation, `DEBUG` level, `enqueue=True`). Writes only to `Settings.log_file` so CLI owns stdout.

### 2.2 Brain / LLM Integration (`brain/llm_manager.py`, 404 lines)
- Local Ollama REST client using `httpx.Client` (sync) and `httpx.AsyncClient.stream()` (async NDJSON streaming).
- Methods: `check_connection()`, `list_models()`, `model_exists()`, `set_model()`, `generate()`, `generate_stream()`, `close()`, `aclose()`.
- Sanitizes `base_url` in error messages (`_safe_base_url()` strips embedded credentials/query strings).
- Maps transport/HTTP/JSON/model errors into unified `LLMError`.
- Calls `/api/generate` (prompt string + optional `system` + `options`), **not** `/api/chat`.
- Supports only Ollama; no multi-provider abstraction, cloud failover, or health monitoring.

### 2.3 Memory System (`memory/*`, ~810 lines total)
- **`memory/database.py`** (189 lines): SQLite persistence layer creating table `memories` with indexes on `(status, category)`, `(status, updated_at DESC)`, and `(status, importance DESC)`. Uses `check_same_thread=False`, `isolation_level=None`, explicit `BEGIN`/`COMMIT`/`ROLLBACK`.
- **`memory/long_term.py`** (221 lines): `MemoryCategory` enum (`general`, `preference`, `fact`, `project`, `frequent`, `episodic`), `MemoryStatus` (`active`, `deleted`), `MemoryRecord` frozen dataclass with safe `from_row()`, strict field validation, and `_SENSITIVE_PATTERNS` regex guard rejecting private keys, API tokens, passwords, and SSNs.
- **`memory/short_term.py`** (30 lines): Thin adapter delegating transient working memory to `core.context_manager.ContextManager`.
- **`memory/memory_manager.py`** (402 lines): Full CRUD (`add_memory`, `add_episodic_memory`, `retrieve_memory`, `list_memories`, `update_memory`, `delete_memory`, `clear_memory`) plus `search_memories` / `retrieve_relevant_memories` using stop-word filtering, escaped SQL `LIKE`, and heuristic scoring (exact phrase `+3.0`, keyword ratio `+2.0`, tag match `+0.5`, importance `+0.5`).

### 2.4 Core Orchestration (`core/orchestrator.py`, `task_manager.py`, `context_manager.py`)
- **`core/orchestrator.py`** (417 lines):
  - `process_input(user_input)`: creates `Task` (`PENDING` → `RUNNING`), stores turn in `ContextManager`, checks `PROCESS_INPUT` and `GENERATE_RESPONSE` permissions, runs deterministic `ComputerAutomation.parse_action_request(user_input)`. If no computer intent matches, retrieves up to 5 relevant memories (`READ_MEMORY`-gated), concatenates memories + conversation transcript into one plain-text prompt, calls synchronous `LLMManager.generate()`, records assistant reply, transitions task to `COMPLETED`/`FAILED`, returns safe error text on failure.
  - `execute_action(action, ...)`: creates a `Task`, dispatches through `ComputerAutomation.run_action()` → `ExecutionEngine.execute()` → `PermissionEngine.authorize_execution()`.
  - `reset_context()`: clears `ContextManager` while preserving `_task_results` in memory.
- **`core/task_manager.py`** (156 lines): In-memory `Task` registry with strict state transitions (`PENDING` → `RUNNING`/`COMPLETED`/`FAILED`; `RUNNING` → `COMPLETED`/`FAILED`). Not persisted to SQLite; not thread-safe.
- **`core/context_manager.py`** (133 lines): In-memory bounded sliding window (`message_limit=10` by default) storing `user_input`, `task_id`, `messages`, and `metadata`. Not thread-safe.

### 2.5 Security & Permission Architecture (`core/permissions.py`, `permission_store.py`, `execution_engine.py`)
- **`PermissionTier`**: `INTERNAL`, `SAFE`, `CONTROLLED`, `SENSITIVE`.
- **`GrantType`**: `DEFAULT_SAFE`, `ONE_TIME`, `TEMPORARY` (default 3600s, max 86400s), `PERMANENT`.
- **Policy Enforcement** (`core/permissions.py`, 806 lines, protected by `threading.RLock()`):
  - `INTERNAL` actions (`PROCESS_INPUT`, `READ_MEMORY`, `WRITE_MEMORY`, `GENERATE_RESPONSE`) are always allowed internally and rejected by `ExecutionEngine` for direct execution.
  - `SAFE` actions (`READ_ACTIVE_WINDOW`, `CAPTURE_SCREEN`, `READ_WORKSPACE_FILES`, `READ_SYSTEM_INFO`) default to allowed unless revoked.
  - `CONTROLLED` actions (`EXECUTE_TASK`, `LAUNCH_APPLICATION`, `MOUSE_CONTROL`, `KEYBOARD_CONTROL`, `WRITE_WORKSPACE_FILES`, `COPY_MOVE_FILES`) require an explicit grant.
  - `SENSITIVE` actions (`OVERWRITE_FILE`, `CLOSE_APPLICATION`, `INSTALL_SOFTWARE`, `MODIFY_SYSTEM_SETTINGS`, `FILE_MODIFY`, `SEND_EMAIL`, `MAKE_CALL`, `ACCOUNT_CREATE`, `EXTERNAL_AUTOMATION`) **reject permanent grants** and **always require a fresh, single-use, bound `confirmation_token`** matching `(action, target, request_id)`.
  - Wildcard targets (`"*"`, `"all"`) are rejected; `ONE_TIME` grants on target-scoped actions require an explicit target and are consumed atomically *before* execution.
  - `LAUNCH_APPLICATION` targets are case-normalized.
- **`PermissionStore`** (`core/permission_store.py`, 281 lines): Thread-safe (`RLock`) SQLite storage for `permissions` and `permission_audit_log` (indexed by `timestamp DESC`). Sanitizes lengths of stored targets/reasons.
- **`ExecutionEngine`** (`core/execution_engine.py`, 240 lines): Ignores bare `confirmed=True` booleans from callers; only forwards `confirmed=True` to handlers *after* `PermissionEngine` validates and consumes a bound token. Runs handlers inside a single-worker `ThreadPoolExecutor` with configurable timeout (`default_timeout=10.0`) and logs final outcomes to the audit log.

### 2.6 Computer Automation & System Layer (`automation/computer.py`, `system/*`)
- **`automation/computer.py`** (625 lines):
  - Registers 11 concrete handlers with `ExecutionEngine` (all `SAFE`, `CONTROLLED`, and file/app `SENSITIVE` actions present today).
  - Escalates overwrite operations on existing files to `Action.OVERWRITE_FILE` (`SENSITIVE`).
  - Deterministic intent parser (`parse_action_request`) with polite-prefix stripping and regex/phrase tables for: running/installed/all apps, active window, screenshot (primary/active), system status, computer status, open project folder, create workspace folder, type text, and open/launch known apps.
- **`system/application_manager.py`** (348 lines): Allowlist registry (`vscode`, `notepad`, `calculator`, `explorer`, `paint`, `terminal`) + existing `.exe`/PATH resolution, `shell=False` `subprocess.Popen`, `psutil` process listing (filtering critical Windows processes), and `WM_CLOSE` graceful shutdown requiring `confirmed=True`. Blocks shell metacharacters.
- **`system/file_manager.py`** (341 lines): Workspace-rooted path resolver blocking traversal and protected Windows directories (`C:\Windows`, `Program Files`, `ProgramData`). Blocks secret filenames (`.env`, `id_rsa`, `credentials.json`, `.pem`, `.key`, `.kdbx`, etc.) and secret-matching file contents. Supports list, bounded search (`max_depth<=6`), read (UTF-8, allowlisted extensions, `max_bytes=65536`), mkdir, create/copy/move/rename (no permanent delete; overwrite requires `confirmed=True`).
- **`system/screen_observer.py`** (251 lines): Win32 `user32` active window inspector + `mss`/`Pillow` screenshot capture (`primary_display` or `active_window`) returned as PNG bytes in `ScreenshotData`.
- **`system/mouse_controller.py`** (310 lines): Win32 `SetCursorPos`/`SendInput` with virtual-desktop bounds validation, timeouts, and cursor-position verification.
- **`system/keyboard_controller.py`** (294 lines): Win32 `SendInput` Unicode typing, key press, and up to 4-key hotkeys with validation and timeouts.
- **`system/monitoring.py`** (59 lines): `psutil` host metrics (OS, Python version, CPU %, RAM MB/%, disk GB, uptime).

### 2.7 Voice Layer (`voice/*`, ~860 lines total)
- **`voice/speech_recognition.py`** (342 lines): Protocol-abstracted (`MicrophoneSource`, `SpeechRecognizerBackend`) local STT using `sounddevice` (explicit blocking capture only) and `faster-whisper` (`tiny`/`cpu`/`int8`, VAD filter, English/Hindi/Hinglish capable), RMS silence gating, mute toggle.
- **`voice/speech_generation.py`** (308 lines): Protocol-abstracted (`TTSEngine`) local TTS via `WindowsSapiTTSEngine` launching a cancellable PowerShell `System.Speech` subprocess per call. Passes voice/culture via env vars, text via UTF-8 stdin (no command-line injection). Supports speed `[0.5, 2.0]`, volume `[0, 100]`, auto-detecting Devanagari vs English.
- **`voice/conversation.py`** (248 lines): `VoiceConversationManager` connecting STT → `Orchestrator.process_input()` → TTS. Strictly explicit/user-initiated; stops TTS before listening; exposes `process_audio_turn()` hook for future wake-word triggers.

### 2.8 Interfaces (`interface/*`)
- **`interface/terminal.py`** (882 lines): Complete interactive REPL with `/help`, `/memory`, `/voice`, `/screen`, `/apps`, `/system`, `/computer`, `/permissions` (including grant/revoke/audit workflows), `/reset`, `/status`, `/exit`.
- **`interface/desktop_ui/*`** (~1,900 lines across 7 files): PySide6-Essentials (`6.12.1`) dark charcoal/steel-cyan command center (`#090C10` / `#38BDF8`) with:
  - `DesktopBackendService`: thread-safe (`RLock`) facade isolating Qt from core singletons.
  - `WorkerCoordinator`: `QThreadPool`/`QRunnable` async bridge with cancellation flag & shutdown drain.
  - `UltronMainWindow`: 9 navigation sections (`Home`, `Chat`, `Voice Center [P3]`, `Visual Intelligence [P5]`, `Memory Center`, `Computer Control`, `Permissions`, `Mission Control [P7]`, `Settings`). Honest read-only views and explicit planned banners (no simulated data).

### 2.9 Empty Placeholder Files (0 bytes)
- `README.md`
- `automation/`: `applications.py`, `browser.py`, `keyboard.py`, `mouse.py`
- `brain/`: `context.py`, `decision_engine.py`, `llm.py`, `planner.py`, `reasoning.py`
- `config/`: `prompts.py`
- `perception/`: `environment.py`, `screen.py`, `vision.py`
- `system/`: `processes.py`, `settings.py`, `windows.py`
- `tools/`: `code_assistant.py`, `file_manager.py`, `utilities.py`, `web_search.py`

---

## 3. Existing Test Suite Coverage (138 Passing)

| Test File | Lines | Focus |
|---|---|---|
| `tests/test_terminal.py` | 875 | CLI commands, dispatch, memory/voice/screen/apps/permissions UX |
| `tests/test_llm_manager.py` | 726 | Ollama sync/stream, error handling, payload building, URL sanitization |
| `tests/test_computer_automation.py` | 644 | NL parser, apps, files, screen, mouse, keyboard, overwrite escalation |
| `tests/test_permissions.py` | 417 | Tiers, grants, expiry, target binding, confirmations, SQLite store, audit |
| `tests/test_orchestrator.py` | 359 | Turn lifecycle, memory injection, computer intent routing, safe errors |
| `tests/test_voice.py` | 311 | STT/TTS mocks, silence gate, mute, conversation manager |
| `tests/test_desktop_ui.py` | 272 | Headless PySide6 shell, backend snapshots, chat dispatch, isolation |
| `tests/test_memory.py` | 270 | SQLite CRUD, privacy guard, search scoring, episodic records |
| `tests/test_context_manager.py` | 62 | Sliding window, copy isolation, metadata |
| `tests/test_task_manager.py` | 57 | Lifecycle transitions |
| `tests/test_execution_engine.py` | 42 | Basic execution/denial checks |

---

## 4. Technical Risks & Concrete Defects Found in Existing Code

These are verified issues observed directly during source inspection:

1. **`PermissionStore` primary-key collision on target-scoped permanent grants** (`core/permission_store.py:24,131-147`): `permissions.action` is `PRIMARY KEY`. Persisting a permanent grant for `LAUNCH_APPLICATION` targeting `notepad` and then targeting `vscode` **overwrites** the first row in SQLite, even though `PermissionEngine._user_grants` holds a list per action in memory. Likewise, `delete_grant(action.name)` removes all persisted grants for that action even during a target-scoped `revoke()`.
2. **`MemoryDatabase` lacks thread locking** (`memory/database.py:59,83,95-118`): Uses `check_same_thread=False` with an unguarded `_in_transaction` boolean. Unlike `PermissionStore` (which uses `RLock`), concurrent threads using `MemoryManager` directly can interleave transactions. Currently masked in GUI only by `DesktopBackendService._op_lock`.
3. **Screenshot byte-bloat in RAM** (`automation/computer.py:429` + `core/orchestrator.py:280,291`): `_handle_capture_screen` embeds raw PNG `image_bytes` directly inside the result dict, which `Orchestrator._store_result()` saves permanently in both `self._task_results` and `ContextManager.metadata["results"]`. Repeated captures accumulate megabytes in memory and bloat context metadata.
4. **`ExecutionEngine` defaults to `"simulated"` success for unregistered actions** (`core/execution_engine.py:98-119`): Any `Action` enum member without a registered handler (e.g., `SEND_EMAIL`, `MAKE_CALL`, `EXECUTE_TASK`, `INSTALL_SOFTWARE`) returns `status="success", output="simulated", verified=True` once authorized. In production mode, missing handlers should fail closed (`unsupported` / `not_implemented`), keeping simulation opt-in for tests.
5. **Timed-out handler threads cannot be cancelled** (`core/execution_engine.py:224-233`): `executor.shutdown(wait=False, cancel_futures=True)` returns promptly on timeout, but a hung handler thread continues running in the background.
6. **Deprecated `datetime.utcnow()`** (`core/task_manager.py:62`): Triggers 84 pytest warnings and creates naive datetimes (unlike timezone-aware UTC timestamps used in `permissions.py` and `memory/long_term.py`).
7. **Unredacted logger** (`core/logger.py`): No automatic secret-scrubbing sink/filter, so future cloud API keys or tokens accidentally passed to `logger.*` could hit `ultron.log`.
8. **Single-model Ollama coupling**: `LLMManager` binds directly to `/api/generate` with string concatenation; `Orchestrator` calls synchronous `generate()` rather than `generate_stream()`.
9. **Empty `ultron.db` location portability**: Default `db_path = "ultron.db"` is relative to CWD rather than an explicit app-data or repo-anchored path.
