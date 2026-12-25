# ULTRON Development State

Last updated: 2026-12-24  
Active Phase: **Evolution Phase 7 — Advanced PC Automation v2 & Tool Registry (Completed, Pending Approval)**
Next Phase: **Evolution Phase 8 — Personality, Mini-HUD, Docs & Packaging**
Primary Platform: Windows 11 · Python 3.12 · 16 GB RAM · Local Ollama (`qwen2.5-coder:3b`)

---

## 1. Repository Audit Summary

### 1.1 Existing Modules & Entry Points

| Layer | File(s) | Current Role | Status |
|---|---|---|---|
| Entry Point (CLI) | `main.py` | Calls `interface.terminal.build_application()`, runs interactive loop, closes owned resources | Implemented |
| Interface (CLI) | `interface/terminal.py` | Text command parser (`/help`, `/memory`, `/voice`, `/screen`, `/apps`, `/system`, `/computer`, `/permissions`, `/reset`, `/status`, `/exit`) and chat dispatch | Implemented |
| Interface (Desktop) | `interface/desktop.py` | PySide6 desktop entry point (`build_desktop_application`, `main`) | **Phase 1 target** |
| Core Intelligence | `core/orchestrator.py` | Coordinates `TaskManager`, `ContextManager`, `MemoryManager`, `ComputerAutomation`, `ExecutionEngine`, `LLMManager` | Implemented |
| Core Support | `core/task_manager.py`, `core/context_manager.py`, `core/logger.py` | In-memory task lifecycle (`PENDING/RUNNING/COMPLETED/FAILED`), bounded turn window (`ContextManager`), Loguru file logger | Implemented |
| Security & Execution | `core/permissions.py`, `core/permission_store.py`, `core/execution_engine.py` | Tiered permissions (`INTERNAL`, `SAFE`, `CONTROLLED`, `SENSITIVE`), one-time/temporary/permanent grants, bound confirmation tokens, SQLite grant + audit persistence, timeout-guarded execution | Implemented |
| Brain / LLM | `brain/llm_manager.py` | Local Ollama REST wrapper (`httpx.Client` sync + `httpx.AsyncClient` streaming), `check_connection`, `model_exists`, `generate`, `generate_stream` | Implemented |
| Memory | `memory/database.py`, `memory/long_term.py`, `memory/short_term.py`, `memory/memory_manager.py` | Local SQLite DB (`Settings.db_path`), CRUD/search, category/status filtering, privacy filters | Implemented |
| Voice | `voice/speech_recognition.py`, `voice/speech_generation.py`, `voice/conversation.py` | Explicit user-triggered Faster-Whisper / sounddevice STT, Windows Speech API TTS, `VoiceConversationManager` | Implemented |
| System & Automation | `automation/computer.py`, `system/screen_observer.py`, `system/application_manager.py`, `system/file_manager.py`, `system/mouse_controller.py`, `system/keyboard_controller.py`, `system/monitoring.py` | Deterministic intent parser, action execution via `ExecutionEngine`, MSS screen capture, window inspector, allowlisted app launch/close, workspace-restricted file ops, `psutil` metrics | Implemented |
| Unimplemented Placeholders | `perception/*.py`, `brain/decision_engine.py`, `brain/planner.py`, `brain/reasoning.py`, `tools/*.py`, `automation/browser.py`, etc. | Empty (`0`-byte) placeholder modules reserved for future phases | Empty placeholders |

### 1.2 Backend Interfaces Inspected

- **`Orchestrator`** (`core/orchestrator.py`):
  - `process_input(user_input: str) -> Dict[str, Any]`: checks `PROCESS_INPUT` and `GENERATE_RESPONSE` internal permissions, runs `ComputerAutomation.parse_action_request(user_input)` for deterministic computer commands, otherwise retrieves bounded relevant memories and calls `LLMManager.generate(prompt)`.
  - `execute_action(action: Action, *, target=None, confirmation_token=None, request_id=None, confirmed=False, timeout=None, **params) -> Dict[str, Any]`: creates a `Task`, dispatches through `ComputerAutomation.run_action()` -> `ExecutionEngine.execute()` -> `PermissionEngine.authorize_execution()`.
  - `reset_context() -> None`, `get_task_status(task_id)`, `get_task_result(task_id)`.
  - Properties: `task_manager`, `context_manager`, `execution_engine`, `llm_manager`, `memory_manager`, `computer`.
- **`TerminalSession`** (`interface/terminal.py`):
  - Single-owner `build_application()` constructs `Settings`, `configure_logger`, `LLMManager`, `MemoryManager`, and `Orchestrator` without duplicating DB or HTTP clients.
  - Commands are intercepted before `process_input()`, while normal conversation goes to `orchestrator.process_input()`.

### 1.3 Safest Integration Boundary for Desktop UI

- Introduce a dedicated Application Layer service (`interface/desktop_ui/backend.py` -> `DesktopBackendService`) between Qt widgets and ULTRON's backend:
  - **No UI business logic**: Qt widgets only bind state, emit user intents, and render outputs.
  - **No direct OS execution from UI**: system telemetry (`READ_SYSTEM_INFO`), active window checks (`READ_ACTIVE_WINDOW`), and any controlled actions pass exclusively through `Orchestrator.execute_action` / `ExecutionEngine` / `PermissionEngine`.
  - **Off-UI-thread execution**: network/LLM checks (`check_connection`, `model_exists`), `Orchestrator.process_input`, and `psutil` / `Orchestrator.execute_action` calls run on `QThreadPool` workers with Qt signal delivery back to the main thread.
  - **Serialized backend lock**: `DesktopBackendService` guards concurrent backend operations with a `threading.RLock`.

### 1.4 Identified Integration Risks

1. **Thread safety of shared in-memory & SQLite singletons**:
   - `MemoryDatabase` (`memory/database.py`) uses `sqlite3.connect(..., check_same_thread=False)` with an unprotected `_in_transaction` flag and no `threading.Lock`.
   - `TaskManager` (`core/task_manager.py`) and `ContextManager` (`core/context_manager.py`) explicitly warn they are unguarded for concurrent mutation.
   - **Mitigation**: Serialize backend calls that read/write `Orchestrator`, `MemoryManager`, `TaskManager`, and `ContextManager` behind `DesktopBackendService._op_lock`, rather than modifying working backend modules prematurely.
2. **UI thread blocking during Ollama / Voice / Screen operations**:
   - Calling `LLMManager.check_connection()` or `Orchestrator.process_input()` on the Qt GUI thread can freeze the window for up to `ollama_timeout` (30s).
   - **Mitigation**: Execute all backend I/O and inference via `WorkerRunner` (`QThreadPool` + `QRunnable`) and track in-flight jobs for clean shutdown.
3. **Production DB isolation (`ultron.db`)**:
   - Default `Settings().db_path` points to `ultron.db` in the working directory.
   - **Mitigation**: Automated tests must inject isolated `tmp_path` settings/databases and verify `ultron.db` remains untouched.
4. **Synchronous vs Streaming LLM integration**:
   - `Orchestrator.process_input()` calls synchronous `LLMManager.generate()`. Full token-by-token streaming + cancellation belongs to Phase 2 after careful backend coordination so streaming does not bypass memory/context/computer-intent logic.
   - **Mitigation**: In Phase 1, connect real non-streaming `Orchestrator.process_input()` cleanly and mark streaming/stop-generation controls explicitly as planned for Phase 2.
5. **PySide6 distribution weight**:
   - Full `PySide6` pulls heavyweight unused modules (QtWebEngine, Qt3D, QtMultimedia).
   - **Mitigation**: Use `PySide6-Essentials==6.12.1` (QtCore, QtGui, QtWidgets) for lightweight Windows 11 native rendering.

---

## 2. Proposed Desktop UI Architecture (Phase 1 Foundation)

```
interface/desktop.py                  # Entry point & build_desktop_application()
interface/desktop_ui/
  ├── __init__.py
  ├── theme.py                        # Dark charcoal/black palette, typography, QSS theme
  ├── workers.py                      # Background QRunnable / QObject signal bridge
  ├── backend.py                      # DesktopBackendService (Application Layer facade)
  ├── widgets.py                      # Reusable cards, badges, nav buttons, planned-module view
  ├── views.py                        # Sections A-I (Home, Chat, Voice, Vision, Memory, Computer, Permissions, Mission, Settings)
  └── main_window.py                  # Command-center shell, sidebar navigation, stacked views, shutdown cleanup
```

---

## 3. Current Milestone Status (Phase 1 — Completed)

### 3.1 Completed Functionality
- Completed full repository audit and preserved all existing backend modules (`core/`, `brain/`, `memory/`, `voice/`, `system/`, `automation/`, `interface/terminal.py`, `main.py`) untouched.
- Installed lightweight Qt UI runtime `PySide6-Essentials==6.12.1` (`shiboken6==6.12.1`) and updated `requirements.txt`.
- Built dark command-center theme (`#090C10` charcoal/black surfaces, `#38BDF8` steel-cyan accents, subtle opacity transitions) in `interface/desktop_ui/theme.py`.
- Built background `QThreadPool` / `QRunnable` worker coordinator (`interface/desktop_ui/workers.py`) and thread-safe Application Layer facade (`interface/desktop_ui/backend.py` -> `DesktopBackendService`).
- Built `UltronMainWindow` (`interface/desktop_ui/main_window.py`) and `build_desktop_application()` / `main()` (`interface/desktop.py`) with 9 structured navigation sections:
  - **Home / Command Center**: live Ollama model/server status check, real `READ_SYSTEM_INFO` CPU/RAM/Disk metrics via `ExecutionEngine`, live `TaskManager` tasks, recent `PermissionStore` audit events, and quick controls.
  - **Chat Interface**: non-blocking conversational turns through `Orchestrator.process_input()`, HTML-safe message rendering, context reset, and clearly disabled Phase 2/3 streaming & voice controls.
  - **Voice Center**: read-only `VoiceConversationManager` state reflection with explicit-mic policy and disabled Phase 3 interactive controls.
  - **Visual Intelligence**: clearly marked `Phase 5 — Planned`, camera OFF by default.
  - **Memory Center**: live read-only inspection of `ContextManager` turn count and SQLite `MemoryManager` records (`READ_MEMORY`-checked), clearly marking add/search/delete UI as Phase 2.
  - **Computer Control**: displays approved workspace roots, registered handlers, and SAFE-tier inspections (`READ_ACTIVE_WINDOW`, `READ_SYSTEM_INFO` app listing) via `Orchestrator.execute_action`, marking controlled/sensitive UI controls as Phase 4.
  - **Permission Center**: live read-only view of Default `SAFE` grants, user grants, and SQLite audit events (`PermissionStore`), marking interactive grant/revoke UI as Phase 4.
  - **Mission Control**: clearly marked `Phase 7 — Planned (Unavailable)` with zero fake project/deadline data.
  - **Settings**: read-only sanitized `Settings` display and actual local `ultron.db` / `ultron.log` file sizes.

### 3.2 Files Created / Modified
- Created: `docs/ULTRON_DEVELOPMENT_STATE.md`
- Created: `interface/desktop_ui/__init__.py`
- Created: `interface/desktop_ui/theme.py`
- Created: `interface/desktop_ui/workers.py`
- Created: `interface/desktop_ui/widgets.py`
- Created: `interface/desktop_ui/backend.py`
- Created: `interface/desktop_ui/views.py`
- Created: `interface/desktop_ui/main_window.py`
- Created: `tests/test_desktop_ui.py`
- Modified: `interface/desktop.py` (implemented desktop entry point from 0-byte placeholder)
- Modified: `requirements.txt` (added `PySide6-Essentials==6.12.1`)

### 3.3 New Dependencies
- `PySide6-Essentials==6.12.1` (pulls `shiboken6==6.12.1`)

### 3.4 Tests Executed & Results
- Command: `$env:QT_QPA_PLATFORM="offscreen"; .\.venv\Scripts\python.exe -m pytest -p no:cacheprovider -q --tb=short`
- Result: **138 passed, 0 failed** (134 existing backend/CLI tests + 4 headless PySide6 desktop tests in `tests/test_desktop_ui.py`).
- Existing backend modules and production `ultron.db` were left untouched.

### 3.5 Remaining Limitations & Known Scope Boundaries
- Desktop UI currently launches via `python -m interface.desktop` (`main.py` remains CLI launcher to preserve existing terminal workflow).
- Chat streaming (`LLMManager.generate_stream()`), Stop-Generation cancellation, and Memory CRUD controls are deferred to **Phase 2**.
- Interactive Voice Center controls are deferred to **Phase 3**.
- Computer Control execution buttons & Permission grant/revoke dialogs are deferred to **Phase 4**.
- Camera/Vision is deferred to **Phase 5**; Mission Control to **Phase 7**.
- Desktop tests verified under Qt `offscreen` platform using injected mock `LLMManager`, `ActiveWindowInfo`, and process backends with isolated `tmp_path` SQLite DBs.

### 3.6 Next Recommended Milestone
- **Phase 2 — Core UI Integration**: Wire real streaming responses (`LLMManager.generate_stream()`) + cancellation into Chat Interface while preserving `Orchestrator` memory/context & computer-intent routing, and implement Memory Center search/add/delete (with confirmation) UI wired directly to `MemoryManager`.

---

## 4. Git Version Control State

- **Remote Origin**: `https://github.com/Deepanshu1512/ultron-.git`
- **Branch Strategy**: `main` (stable verified code), `develop` (ongoing development)
- **Current Branch**: `main` (`develop` created at parity for upcoming Phase 2 work)
- **Latest Feature Commit Hash**: `760c2f6` (`760c2f6b87aec02c90aa229513b2d9e1a1563b3a` — `feat(ui): build PySide6 desktop command center foundation`, followed by docs commit)
- **Recent Commits**:
  - `760c2f6` — `feat(ui): build PySide6 desktop command center foundation`
  - `7894a08` — `feat(core): complete CLI, persistent memory, voice, automation, and permissions`
  - `f14e1b8` — `chore: configure .gitignore, untrack generated artifacts, and add .env.example`
  - `03e7883` — `Add files via upload` (preserved upstream history)
- **Last Verified Test Results**: `196 passed, 0 failed` (`pytest -p no:cacheprovider -q --tb=short` with `QT_QPA_PLATFORM=offscreen`)
- **Implemented Milestones**:
  - Milestones 1–5: Core Orchestrator, LLM Manager (`httpx`), Interactive Terminal, Persistent SQLite Memory, Local-First Voice Intelligence
  - Milestones 6 / 6.1 / 6.2 + Hotfix: Screen/Mouse/Keyboard/App/File Automation, Natural-Language Routing, Persistent Permission Store, One-Time Target Validation & Normalization
  - Desktop UI Phase 1 — Foundation: Repository Audit, Architecture Docs, PySide6 Dark Theme, Worker Coordinator, `DesktopBackendService`, and 9 Navigation Views
  - **Architectural Investigation (2026-12-21)**: Produced `docs/CURRENT_ARCHITECTURE.md`, `docs/OPENULTRON_ANALYSIS.md`, `docs/GAP_ANALYSIS.md`, `docs/MASTER_ROADMAP.md`, and `docs/ARCHITECTURE_PROPOSAL.md` with approved decisions recorded
  - **Evolution Phase 0 — Core Hardening & Security Fixes (Completed, 2026-12-21)**: Redaction, `RuntimeEventBus`, composite `PermissionStore` PK migration + WAL, fail-closed `ExecutionEngine`, thread safety (`RLock`), UTC timestamps, `ScreenshotCache`
  - **Evolution Phase 1 — Hybrid AI Intelligence Engine (Completed, 2026-12-21)**: `OpenRouterProvider`, `GeminiProvider`, `OllamaProvider`, loopback `OmniRouteProvider`, unified `ProviderRouter` (policies, circuit breaker, cooldown, outbound redaction, pre-token streaming failover, provenance & telemetry), CLI/Desktop integration
  - **Evolution Phase 2 — Permission-First Multi-Layer Memory v2 (Completed, 2026-12-21)**:
    - Upgraded `memory/database.py` to idempotent SQLite schema v2: `schema_version`, enriched `memories` (`layer`, `project_id`, `content_hash`, `access_count`, `last_accessed_at`, `expires_at`), SQLite **FTS5** virtual table `memories_fts` with insert/update/delete sync triggers + automatic rebuild on migration, plus `preferences`, `projects`, `tasks_history`, `episodes`, `memory_embeddings`, `memory_rejections` (SHA-256 hash only!), and `memory_audit_log`
    - Extended `memory/long_term.py` with `MemoryLayer` enum (`long_term`, `episodic`, `semantic`, `preference`, `project`), `validate_layer()`, and backward-compatible `MemoryRecord` fields
    - Created `memory/approval.py`: conservative `MemoryCandidateEvaluator` (ignores casual chat, questions, slash commands, secrets), `MemoryApprovalManager` (transient RAM-only pending queue, duplicate check, rejection-hash check, explicit `approve()` / `deny()`, never persists raw denied text, emits `EventKind.MEMORY_EVENT`, writes redacted `memory_audit_log`)
    - Created `memory/retriever.py`: `HybridMemoryRetriever` with `{content tags}`-scoped FTS5 BM25 query (operator-injection safe), LIKE fallback, recency decay, importance, project boost, optional cosine vector similarity, `access_count` updates, and strictly budgeted `MemoryContextBundle` with provenance IDs
    - Updated `memory/memory_manager.py` with duplicate detection (exact SHA-256 + token Jaccard ≥ 0.85), rejection tracking, structured preferences, episodic sync, embedding storage, and redacted memory audit history
    - Wired permission-first proposal step into `core/orchestrator.py` (never auto-saves conversations to permanent memory; attaches `memory_proposal` payload for explicit approval)
    - Extended `interface/terminal.py` (`/memory pending|approve|deny|edit|audit` + subtle post-reply approval prompt) and `interface/desktop_ui/backend.py` (thread-safe approval/audit/search helpers)
    - Added `tests/test_memory_v2_approval.py` (6 comprehensive tests); fixed FTS5 category-column bleed discovered by `test_memory.py::test_search_relevance_and_like_wildcard_safety`
    - Verified CLI & Desktop smoke checks with isolated temp DB/log; production `ultron.db` untouched
  - **Evolution Phase 3 — Streaming Chat, Native Neural Orb, Dual Themes & Desktop UI v2 (Completed, 2026-12-21)**:
    - Upgraded `interface/desktop_ui/theme.py` with live-switchable **Steel Cyan** (default `#090C10`/`#38BDF8`) and **Crimson Core** (`#0A0607`/`#EF4444`) themes
    - Created `interface/desktop_ui/orb_widget.py` — native PySide6 `QPainter` procedural `NeuralOrbWidget` (lattice nodes, breathing core, counter-rotating tool/thinking rings, listening/speaking ripples, pauses automatically when hidden, zero `QtWebEngine`/Node/JS)
    - Extended `interface/desktop_ui/workers.py` with cooperatively cancellable `StreamWorker` + `WorkerCoordinator.submit_stream()`
    - Extended `interface/desktop_ui/backend.py` with `stream_chat_message()`, `get_provider_telemetry()`, `set_routing_policy()`, explicit `add_memory_explicit()` / `update_memory_explicit()` / `delete_memory_explicit()`, and `event_bus` property
    - Upgraded `interface/desktop_ui/views.py` (`HomePage` neural orb hero + provider circuit/telemetry card + theme toggle; `ChatPage` live streaming + Stop button + explicit provider/fallback/redacted badge + inline permission-first memory approval banner; `MemoryPage` FTS5 search + pending approval queue + add/edit/delete w/ confirmation + audit table; `SettingsPage` live theme switcher + routing policy selector, zero secrets shown)
    - Upgraded `interface/desktop_ui/main_window.py` to bridge `RuntimeEventBus` → `NeuralOrbWidget` safely onto the Qt main thread, support live `switch_theme()`/`toggle_theme()`, clean orb timer/sub teardown, and reconciled sidebar phase badges (`Mission Control P4`, `Voice Center P5`, `Visual Intelligence P6`)
    - Added `tests/test_desktop_ui_v2.py` (4 headless Qt tests covering dual themes, orb event sync & render, streaming fallback badge + inline memory approval, Stop cancellation, Memory Center CRUD/deny/FTS5 search, and live Settings policy switch)
    - Verified CLI & Desktop smoke checks against isolated temp DB/log; production `ultron.db` untouched
  - **Evolution Phase 4 — Autonomous Task Planning & Bounded Execution (Completed, 2026-12-24)**:
    - Implemented `brain/decision_engine.py` (`DecisionEngine`, `IntentKind`, `DecisionResult`) classifying casual chat, memory queries, single actions, multi-step goals, and ambiguous clarification requests with permission/confirmation gap detection
    - Implemented `brain/planner.py` (`TaskPlanner`, `ExecutionPlan`, `PlanStep`, `PlanStatus`, `StepStatus`, `StepPolicy`, `topological_order`) with deterministic offline decomposition, optional strict-JSON LLM drafting constrained to registered `Action`s, Kahn's DAG cycle detection, hard bounds (`max_steps=8`, `max_retries=2`, `max_wall_time=120s`, `depth=0` prohibiting recursion), and `PermissionEngine`-authoritative policy annotation
    - Implemented `core/plan_executor.py` (`PlanExecutor`) with SQLite persistence (`execution_plans` + `plan_steps` in `ultron.db`), unapproved-DRAFT blocking, topological execution, bound single-use `confirmation_token` pauses (`AWAITING_CONFIRMATION`) for `SENSITIVE` steps, post-action verification (`status=="success"` AND `verified is True`), bounded retries for recoverable failures only, pause/resume/reject/cancel controls, prompt-injection isolation, and `RuntimeEventBus` phase/task updates
    - Wired `decision_engine`, `planner`, and `plan_executor` into `core/orchestrator.py` and added thread-safe plan/confirmation helpers in `interface/desktop_ui/backend.py`
    - Replaced `MissionPage` placeholder in `interface/desktop_ui/views.py` with live interactive **Mission Control** (goal composer, plans list, progress bar, step details, Approve & Run w/ confirmation dialog, Pause, Cancel, Reject)
    - Added `/plan` CLI group (`create`, `list`, `show`, `run`/`approve`, `reject`, `pause`, `cancel`) with interactive confirmation in `interface/terminal.py`
    - Added `tests/test_phase4_planning.py` (8 comprehensive tests covering decision classification, DAG/security bounds, LLM JSON validation, dependency order, unapproved draft rejection, SQLite reload persistence, denial/dependent-skip, sensitive confirmation pause/resume, retry recovery, prompt-injection isolation, unverified failure, pause/reject/cancel, CLI `/plan`, and Mission Control UI)
    - Verified CLI & Desktop smoke checks against isolated temp DB/log; production `ultron.db` untouched
  - **Evolution Phase 5 — Voice Intelligence v2 (Completed, 2026-12-24)**:
    - Created `voice/tts_providers.py`: `KokoroTTSEngine` (preferred local neural), `PiperTTSEngine` (alternative local neural w/ explicit `.onnx` path), `Sapi5AdapterEngine` (built-in local Windows fallback), optional `EdgeTTSEngine` (disabled by default, requires `enabled=True` AND `cloud_consent=True`), `TTSProviderRouter` (graceful local fallback Kokoro → Piper → SAPI5, never falls back silently to cloud), and `format_text_for_speech()`
    - Created `voice/wake_and_id.py`: safe `list_audio_devices()` helper, opt-in `WakeWordController` + `OpenWakeWordDetector` (disabled by default, zero background audio retention), and privacy-first local `SpeakerVerifier` (explicit opt-in, stores normalized numeric embedding vector JSON only — never raw audio, fails closed on missing/mismatch/zero/uncertain confidence, delete/reset controls, never bypasses `PermissionEngine`)
    - Upgraded `voice/conversation.py`: `VoiceMode` (`off`/`push_to_talk`/`wake_word`/`continuous`), extended backward-compatible `VoiceStatus`, `interrupt()` / `check_barge_in()`, explicit opt-in wake word & continuous mode, Voice ID fail-closed gate on `process_audio_turn()`, audio buffer disposal in `finally`, `test_speaker()` / `test_microphone()`, `RuntimeEventBus` voice/phase events, and `build_voice_manager()` factory (mic OFF by default)
    - Extended `config/settings.py` and `.env.example` with voice provider & opt-in defaults
    - Wired `build_voice_manager()` into `interface/desktop.py`, added voice control/health methods in `interface/desktop_ui/backend.py`, replaced `VoicePage` placeholder with interactive **Voice Center** (preserving Steel Cyan & Crimson Core themes), added STT/TTS rows in `SettingsPage`, and extended CLI `/voice` with `interrupt`, `providers`, `devices`, and `tts <provider>` (fixing backward compatibility with legacy `VoiceStatus` stubs)
    - Added `tests/test_phase5_voice.py` (6 comprehensive test functions covering TTS fallback/consent, spoken formatting, barge-in & mic denial, wake word/continuous opt-in, Voice ID privacy/fail-closed/delete/no-permission-bypass/no-auto-memory, and Voice Center UI + dual themes)
    - Note on optional dependencies in current `.venv`: `onnxruntime`, `sounddevice`, `faster-whisper`, and `numpy` are installed; `kokoro`, `piper`, `edge-tts`, and `openwakeword` are NOT installed (zero auto-downloads performed; Windows SAPI5 acts as active local fallback)
    - Verified CLI & Desktop smoke checks, log check (no secrets/audio), and production `ultron.db` intact
  - **Evolution Phase 6 — Vision & Environmental Awareness (Completed, 2026-12-24)**:
    - Added `Action.CAPTURE_CAMERA` (`CONTROLLED`, default-deny) and `Action.ANALYZE_IMAGE_CLOUD` (`SENSITIVE`, requires grant + fresh bound confirmation token) in `core/permissions.py`
    - Implemented `perception/camera.py` (`CameraController`, `OpenCVCameraBackend` lazy-imported, `CameraState`, `list_camera_devices`) — OFF by default, explicit `CAPTURE_CAMERA` check, immediate handle release on stop/disable/close, zero continuous frame storage, no raw bytes emitted on `RuntimeEventBus`
    - Implemented `perception/screen.py` (`ScreenPerceptionService` reusing `ExecutionEngine` + `ScreenshotCache`) and `perception/ocr.py` (`OCRService` + lazy `TesseractOCRBackend` marking extracted text strictly as untrusted data)
    - Implemented `perception/vision.py` (`OllamaVisionProvider` local `/api/chat` w/ no auto-download, `GeminiCloudVisionProvider` disabled by default w/ header key & no secret in `repr()`, and `VisionAnalyzer` enforcing explicit cloud consent + bound confirmation, NO silent cloud fallback, `<UNTRUSTED_OCR_DATA>` prompt-injection framing, secret redaction, and explicit frame disposal)
    - Implemented `perception/environment.py` (`EnvironmentObserver` read-only snapshot via `ExecutionEngine`)
    - Wired camera, screen, vision, and environment into `core/orchestrator.py`, `interface/desktop.py` (clean teardown), `interface/desktop_ui/backend.py`, replaced `VisionPage` placeholder in `interface/desktop_ui/views.py` with interactive **Vision Center** (preserving Steel Cyan & Crimson Core themes), added `/vision` CLI commands (`status`, `providers`, `screen`, `clear`), and extended `config/settings.py` + `.env.example`
    - Added `tests/test_phase6_vision.py` (6 comprehensive tests covering camera permission denial & cleanup, Ollama VLM health/chat, cloud consent & NO silent fallback, OCR redaction & prompt-injection isolation, frame disposal, `EnvironmentObserver` permissions, and Vision Center UI + dual themes)
    - Note on optional dependencies in current `.venv`: `PIL` and `mss` are installed; `cv2` (`opencv-python`) and `pytesseract` are NOT installed (zero auto-downloads/installs performed; honestly reported as unavailable)
    - Verified CLI & Desktop smoke checks, log check (no image data/secrets), and production `ultron.db` intact
  - **Evolution Phase 7 — Advanced PC Automation v2 & Tool Registry (Completed, 2026-12-24)**:
    - Created `tools/registry.py` (`ToolRegistry`, `ToolDefinition`, `ToolInputSchema`, `ToolParameterSpec`, `ToolResult`, `ToolHealth`, `ToolExecutionRecord`, `ToolAuthorityError`, `ToolRegistrationError`, `ToolValidationError`): enforces unique tool IDs, typed schema validation, normalized & secret-redacted output, health checks, duplicate concurrent execution prevention (`idempotency_key`), cooperative cancellation, timeout via `ExecutionEngine`, third-party plugins disabled & unapproved by default, and strict LLM authority rejection (`caller="llm"` prohibited)
    - Created `tools/builtin.py` (`register_builtin_tools`) & `tools/__init__.py`: registers 18 permission-controlled desktop tools (`system.status`, `app.list`, `app.launch`, `app.close`, `window.list`, `window.manage`, `keyboard.act`, `mouse.act`, `clipboard.read`, `clipboard.write`, `file.inspect`, `file.write`, `file.overwrite`, `file.transfer`, `screen.observe`, `screen.ui_elements`, `browser.open_url`, `browser.fetch_text`)
    - Added controlled subsystems: `system/window_manager.py` (Win32 `user32` enumeration + non-critical window management), `system/clipboard.py` (Win32 `CF_UNICODETEXT` read/write with secret detection/redaction & untrusted tag), `perception/ui_inspector.py` (`EnumChildWindows` UI element extraction + optional OCR marked `untrusted_data=True`), and `automation/browser.py` (`ControlledBrowser` blocking `file://`/`javascript:`/`data:` schemes, URL credentials, loopback/private SSRF & SSRF redirects, with `<UNTRUSTED_WEB_DATA>` prompt-injection framing)
    - Extended `core/permissions.py` with `WINDOW_CONTROL`, `CLIPBOARD_WRITE`, `BROWSER_AUTOMATION` (`CONTROLLED`) and `CLIPBOARD_READ` (`SENSITIVE`), and added `handler_override` post-authorization support in `core/execution_engine.py`
    - Integrated `ToolRegistry` across `brain/decision_engine.py` (`recommended_tools`), `brain/planner.py` (schema + `tool_id` action validation), `core/plan_executor.py` (`tool_id` SQLite migration + routing), `core/orchestrator.py` (`execute_tool`, subsystem lifecycle), `interface/desktop_ui/backend.py`, `interface/desktop_ui/views.py` & `theme.py` (Mission Control → **Tool Registry** tab with enable/disable, plugin approval dialog, sensitive confirmation dialog, health check, and execution history supporting both **Steel Cyan** and **Crimson Core**), `interface/desktop_ui/main_window.py`, `interface/desktop.py`, and `interface/terminal.py` (`/tools list|health|enable|disable|approve|run|history`)
    - Created developer extension guide `docs/TOOL_EXTENSION_GUIDE.md`
    - Hardened `system/application_manager.py` (Phase 7 audit finding H4): removed `"terminal"` (`wt.exe`/`cmd.exe`) and `.cmd` shims (`code.CMD`) from `DEFAULT_APP_REGISTRY`, eliminated arbitrary `.exe`/`PATH` fallback resolution, enforced `ALLOWED_EXECUTABLE_NAMES` + `BLOCKED_EXECUTABLES` + `.exe`-only + trusted-directory checks after `resolve(strict=True)`, enforced strict per-executable argument policies (`validate_args`, rejecting flags, UNC, URIs, scripts/executables, and unapproved extensions), and stripped execution-hijack env vars (`ELECTRON_RUN_AS_NODE`, `NODE_OPTIONS`, `PYTHONSTARTUP`, `PYTHONPATH`, etc.) with `shell=False`
    - Added `tests/test_phase7_tools.py` (7 comprehensive test functions covering registry lifecycle, duplicates, LLM isolation, disabled-by-default plugins, schema validation, permission enforcement, single-use target-bound tokens, timeout/cancellation/dedupe, SSRF/redirect/scheme browser security, prompt-injection isolation, workspace path bounds, workflows, CLI, and Mission Control UI across both themes) + audit & H4 regression tests
- **Approved Roadmap Decisions (2026-12-21)**:
  - **AI Providers (Phase 1)**: OpenRouter (primary cloud), Gemini API (additional cloud), Ollama (local & fallback), optional OmniRoute loopback (`127.0.0.1:20128`)
  - **UI Themes & Orb (Phase 3)**: Steel Cyan (default) + Crimson Core theme toggle; native PySide6 `QPainter` animated neural orb
  - **Voice TTS (Phase 5)**: Local offline neural TTS (Kokoro or Piper), Windows SAPI5 fallback, optional Edge Neural TTS
  - **Vision (Phase 6)**: Lightweight local VLM + optional consent-gated cloud VLM fallback; camera/screen strictly permission-controlled
- **Pending Work**:
  - Evolution Phase 8 — Personality, Mini-HUD, Docs & Packaging (awaiting user approval)


