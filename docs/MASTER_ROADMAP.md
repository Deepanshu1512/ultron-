# ULTRON — Master Evolution Roadmap

**Date:** 2026-12-21  
**Status:** **Approved by User** — Active Phase: **Phase 0 (Core Hardening & Security Fixes)**  
**Approved Stack Decisions:** OpenRouter (primary cloud) · Gemini API (secondary cloud) · Ollama (local/fallback) · optional OmniRoute loopback · Steel Cyan (default) + Crimson Core theme toggle · native PySide6 neural orb · Kokoro/Piper local neural TTS + SAPI5 fallback + optional Edge Neural TTS · lightweight local VLM + consent-gated cloud VLM fallback.  
**Strategy:** Incremental, verified vertical slices built directly on top of the existing ULTRON foundation (`138/138` passing tests). Zero big-bang rewrites; application stays runnable after every phase.  
**Hardware Target:** Windows 11 · Python 3.12 · 16 GB RAM · Local-first with optional cloud free/paid providers.

---

## Phase Dependency Graph

```mermaid
flowchart LR
    P0["Phase 0<br/>Hardening & Fixes"] --> P1["Phase 1<br/>Hybrid AI Engine<br/>& Redaction"]
    P0 --> P2["Phase 2<br/>Memory v2<br/>(FTS5 + Layers)"]
    P1 --> P3["Phase 3<br/>Streaming, Events<br/>& Desktop UI v2"]
    P2 --> P3
    P1 --> P4["Phase 4<br/>Bounded Planner<br/>& Workflows"]
    P2 --> P4
    P3 --> P4
    P3 --> P5["Phase 5<br/>Voice Intelligence<br/>v2"]
    P1 --> P6["Phase 6<br/>Vision & Screen<br/>Understanding"]
    P3 --> P6
    P4 --> P7["Phase 7<br/>PC Automation v2<br/>& Ecosystem Tools"]
    P6 --> P7
    P5 --> P8["Phase 8<br/>Personality, Polish<br/>& Packaging"]
    P7 --> P8
```

---

## Phase 0 — Core Hardening & Security Fixes
- **Complexity:** Low (`S`, ~2–3 focused sessions)
- **Dependencies:** None (must run first)
- **Objectives:**
  - Fix `PermissionStore` schema to support multiple target-scoped permanent grants (`(action, normalized_target)` uniqueness with safe idempotent migration from current `ultron.db`).
  - Fail closed in `ExecutionEngine` when a handler is missing (`allow_simulation=False` by default; update only tests that explicitly need simulation).
  - Introduce `core/redaction.py` (centralized secret/OTP/API-key/card scrubber) and attach it to `core/logger.py` and `PermissionStore` audit fields.
  - Add `threading.RLock` to `MemoryDatabase`, `TaskManager`, and `ContextManager`.
  - Replace `datetime.utcnow()` with `datetime.now(timezone.utc)` in `core/task_manager.py`.
  - Stop storing raw `image_bytes` inside `Orchestrator._task_results` and `ContextManager.metadata["results"]`; store metadata + ephemeral artifact ID in a bounded `ScreenshotCache`.
  - Enable SQLite WAL mode + `busy_timeout` on `ultron.db` connections.
  - Add core `core/events.py` (`RuntimeEventBus`) emitting typed state transitions (`idle`, `listen`, `think`, `tool`, `speak`, `error`, `task_update`, `permission_event`, `memory_event`, `provider_health`).
- **Testing Requirements:**
  - Multi-target permanent grant persistence & targeted revoke tests.
  - Fail-closed unregistered action test.
  - Concurrency stress tests on `MemoryDatabase`, `TaskManager`, `ContextManager`.
  - Secret redaction unit tests (keys, bearer tokens, OTPs, card numbers).
  - Screenshot memory-leak regression test.
  - All 138 existing tests pass with 0 deprecation warnings.

---

## Phase 1 — Hybrid AI Intelligence Engine
- **Complexity:** Medium (`M`, ~4–5 sessions)
- **Dependencies:** Phase 0 (redaction, event bus, thread safety)
- **Objectives:**
  - Define provider-agnostic contracts in `brain/providers/base.py` (`LLMProvider`, `ChatMessage`, `GenerationRequest`, `GenerationResponse`, `StreamChunk`, `ProviderCapabilities`, `ProviderHealth`).
  - Wrap existing `LLMManager` cleanly via `OllamaProvider` (`brain/providers/ollama.py`), supporting `/api/chat` (while keeping `LLMManager` 100% backward compatible for existing callers/tests).
  - Add thin, dependency-light `httpx`-based `OpenAICompatibleProvider` (`brain/providers/openai_compat.py`) supporting OpenRouter, NVIDIA NIM, LM Studio, or optional OmniRoute loopback (`127.0.0.1:20128`), plus optional `GeminiProvider` adapter — all configured strictly via env/keyring, **never** hardcoded keys.
  - Build `brain/router.py` (`ProviderRouter`):
    - Policy modes: `local_only`, `local_first`, `cloud_first_local_fallback`, `task_routed`.
    - Context-aware routing (fast local model for quick chat, stronger cloud model for complex reasoning/coding, vision-capable model for images).
    - Health monitor & circuit breaker (cooldown after consecutive failures, automatic transparent fallback to local Ollama).
    - Automatic outbound redaction via `core/redaction.py` before any non-loopback HTTP call (blocking or warning when sensitive patterns are present).
    - Per-request telemetry: provider, model, latency, TTFT, token estimate, estimated cloud cost vs `$0.00` local savings.
  - Extend `config/settings.py` with backward-compatible provider configuration fields.
- **Testing Requirements:**
  - Mock HTTP tests for each provider adapter (sync + stream + timeout + 429/5xx).
  - Failover & circuit-breaker tests (cloud fails → seamless Ollama reply).
  - Conversation continuity test across provider switch mid-session.
  - Redaction verification test guaranteeing secrets never appear in outbound payloads or logs.
  - Strict local-only mode test verifying zero outbound non-loopback calls.

---

## Phase 2 — Advanced Multi-Layer Memory System (SQLite + FTS5)
- **Complexity:** Medium (`M`, ~3–4 sessions)
- **Dependencies:** Phase 0 (thread safety, WAL mode, redaction)
- **Objectives:**
  - Keep SQLite (`ultron.db`); add backward-compatible schema migration v2 (`schema_version` table):
    - **FTS5 virtual table** `memories_fts` synced via triggers for fast ranked BM25 keyword retrieval.
    - Enrich `memories` with optional columns (`layer`, `project_id`, `access_count`, `last_accessed_at`, `expires_at`, `metadata_json`) without breaking existing rows/queries.
    - Add tables: `projects`, `tasks_history`, `task_steps`, `episodes` (episodic summaries), `preferences` (structured key/value user prefs), `memory_embeddings` (nullable BLOB table reserved for optional local embeddings).
  - Build `memory/retriever.py` (`HybridMemoryRetriever`):
    - Context-budgeted retrieval (token/character cap, never dumps full DB into prompts).
    - Ranks candidates across **BM25 (FTS5) + recency decay + importance + category/project boost** (+ optional cosine similarity if local embeddings are enabled).
    - Returns structured `MemoryContextBundle` with provenance IDs (so UI can show *which* memories influenced a reply).
  - Build conservative, secret-filtered `memory/consolidator.py` for optional episodic logging and explicit/suggested preference extraction (with user review/undo).
  - Add `/memory` CLI & API support for filtering by layer/project and viewing retrieval provenance.
- **Testing Requirements:**
  - Schema migration test on a real copy of Phase 1 `ultron.db` (data preserved).
  - FTS5 ranking, special-character escaping, and trigger-sync tests.
  - Budget-enforcement test (never exceeds prompt budget).
  - Preference & project scoping tests; secret-rejection tests across all layers.

---

## Phase 3 — Streaming, Neural Orb HUD & Desktop UI v2
- **Complexity:** Medium-High (`M-L`, ~5–6 sessions)
- **Dependencies:** Phase 1 (streaming + provider telemetry), Phase 2 (memory provenance/CRUD)
- **Objectives:**
  - Wire end-to-end token streaming + cancellation from `ProviderRouter.stream()` through `Orchestrator.process_input_stream()` to `DesktopBackendService` and `ChatPage` (preserving memory, context, computer intent routing, and task tracking).
  - Create reusable `interface/desktop_ui/orb_widget.py` — a smooth, GPU-friendly **native PySide6 `QPainter` neural orb** (no `QtWebEngine`/Node/browser required!) implementing OpenUltron-inspired state dynamics from `RuntimeEventBus`:
    - `IDLE`, `WAKE_AMBER`, `LISTENING` (mic ripple), `THINK_LOW/MEDIUM/HIGH` (curling rings/sheets), `TOOL_RINGS` (counter-rotating rings), `SPEAKING` (TTS energy pulse), `ERROR`.
    - Supports configurable accent palette (Steel Cyan default, Ultron Crimson/Amber optional) and compact HUD mini-mode.
  - Upgrade existing Desktop views from read-only Phase 1 to real interactive control:
    - **Command Center (Home)**: Animated orb hero, live provider status/health + failover state, GPU/VRAM (gracefully hidden if unavailable), TTFT/session savings, active task progress, recent audit events.
    - **Chat**: Token streaming, Stop Generation button, collapsible tool/plan/memory-provenance cards, model/provider pill indicator.
    - **Memory Center**: Full search (FTS5), filter by layer/project, add/edit/delete (with confirmation).
    - **Settings**: Persisted validated editor for providers, routing policy, theme accent, workspace roots, privacy/redaction toggles, and voice preferences.
  - Keep CLI (`main.py`) working identically and sharing the same core services.
- **Testing Requirements:**
  - Headless Qt tests for streaming chunk assembly, cancellation cleanup, memory CRUD, orb state transitions, and settings validation.
  - Verify zero UI-thread blocking during simulated slow provider/tool execution.
  - Verify no raw secret values ever render in Settings or Logs.

---

## Phase 4 — Autonomous Task Planning & Bounded Execution
- **Complexity:** High (`L`, ~5–6 sessions)
- **Dependencies:** Phase 1 (structured LLM routing), Phase 2 (`tasks_history` / `task_steps`), Phase 3 (live UI progress & confirmation cards)
- **Objectives:**
  - Implement `brain/decision_engine.py` (hybrid intent classifier: fast-path deterministic regex → lightweight LLM structured classification distinguishing `CASUAL_CHAT`, `MEMORY_QUERY`, `SINGLE_ACTION`, `MULTI_STEP_GOAL`).
  - Implement `brain/planner.py` (`TaskPlanner`):
    - Produces typed, schema-validated `ExecutionPlan` (`goal`, `steps[]` with `tool_action`, `target`, `params`, `expected_outcome`, `risk_tier`, `depends_on`).
    - Hard bounds: `max_steps` (default 8), `max_retries_per_step` (default 2), `max_wall_time_seconds`, allowlisted `Action` tools only.
    - Static pre-flight policy check via `PermissionEngine` marking every step `AUTO_ALLOWED`, `NEEDS_GRANT`, or `NEEDS_CONFIRMATION`.
  - Implement `core/plan_executor.py` (`PlanExecutor`):
    - Persists plan & step checkpoints in SQLite (`tasks_history`, `task_steps`) for pause/resume/audit.
    - **LLM is strictly planner/advisor, never permission authority.** Every step calls `ExecutionEngine.execute()`.
    - Automatically pauses for explicit user approval (bound `confirmation_token`) before any `SENSITIVE` step (deletion, overwrite, close app, email, external comms, settings, financial).
    - Bounded recovery: retry transient failures, alternate allowed strategy/provider, or pause cleanly and report exact state.
  - Wire interactive **Mission Control** page (live step timeline, pause/cancel/resume, inline approval dialog, trace history) and CLI `/plan` support.
- **Testing Requirements:**
  - Plan schema validation rejecting unknown actions, cyclic deps, or exceeding `max_steps`.
  - End-to-end mocked multi-step plan tests: happy path, transient retry recovery, pause on `SENSITIVE` confirmation, denial halt, wall-time cap.
  - Adversarial test verifying prompt-injection text inside tool outputs cannot grant permissions or insert unauthorized steps.

---

## Phase 5 — Voice Intelligence v2
- **Complexity:** High (`L`, ~5–6 sessions)
- **Dependencies:** Phase 0 (event bus), Phase 3 (orb states & Voice Center UI)
- **Objectives:**
  - Upgrade `VoiceConversationManager` with explicit state machine (`OFF`, `STANDBY_WAKE`, `LISTENING`, `THINKING`, `SPEAKING`, `MUTED`), strictly opt-in (mic OFF by default at launch).
  - Add pluggable `TTSEngine` upgrades:
    - Persistent/low-latency local neural TTS option (e.g., **Piper** or **Kokoro**, or optional Edge neural TTS when online) while retaining `WindowsSapiTTSEngine` as zero-download fallback.
    - Configurable voice personality presets (speed, pitch/voice ID, concise spoken-reply formatter that strips markdown/code blocks).
  - Add opt-in **offline wake-word detector** (e.g., `openWakeWord` behind a clean protocol so tests don't need audio hardware).
  - Add opt-in **local Speaker Verification / Voice ID** module (`voice/speaker_id.py`, inspired by OpenUltron's local ONNX embedding gate) storing enrolled embeddings locally — rejects unauthorized speakers/TV audio when enabled, **never** substitutes for bound confirmation tokens on `SENSITIVE` actions.
  - Add **continuous conversation mode** (explicit toggle with auto-return to standby timeout) and **voice interruption (barge-in)** via VAD energy detection stopping TTS immediately when user starts speaking.
  - Wire full interactive **Voice Center** UI (live mic level, mute, push-to-talk, continuous toggle, wake-word toggle, Voice ID enrollment, voice selector).
- **Testing Requirements:**
  - Fake-audio unit tests for wake trigger → speaker accept/reject → turn execution → barge-in abort → auto-timeout.
  - Spoken-text sanitizer tests (code blocks/URLs/markdown).
  - Headless Qt tests for Voice Center controls.
  - Manual Windows 11 mic/speaker verification documented before claiming live voice works.

---

## Phase 6 — Vision & Environmental Awareness
- **Complexity:** Medium-High (`M-L`, ~4–5 sessions)
- **Dependencies:** Phase 1 (vision-capable provider adapter), Phase 3 (Visual Intelligence UI & redaction)
- **Objectives:**
  - Implement `perception/screen.py` (structured screen context: active window title/process + bounded screenshot via existing `ScreenObserver` + optional local OCR).
  - Implement `perception/vision.py` (`VisionAnalyzer`):
    - Pluggable vision provider (local Ollama VLM e.g. `qwen2.5vl:3b` / `llama3.2-vision` if installed, or cloud VLM via `ProviderRouter` only with explicit user consent + privacy warning).
    - Screenshot understanding, visual Q&A, UI element/error reading, object recognition.
  - Implement `perception/camera.py` (explicit opt-in webcam capture using OpenCV only when installed; lazy import so base install stays lightweight; hardware-active indicator always shown in UI; camera **OFF** by default).
  - Implement `perception/environment.py` (on-demand environment snapshot combining active app, window title, optional screenshot summary, system load — gated by `SAFE` permissions and explicit vision opt-in).
  - Add new `CAPTURE_CAMERA` (`CONTROLLED` / explicit session toggle) and `ANALYZE_SCREEN_CLOUD` (`SENSITIVE` or explicit consent toggle) actions in `PermissionEngine`.
  - Wire interactive **Visual Intelligence** page (on-demand capture preview, "Ask about screen", camera toggle with clear live badge, privacy notice).
- **Testing Requirements:**
  - Mocked image/VLM tests (no camera/GPU required in CI).
  - Permission denial tests (camera off unless granted; cloud image egress blocked in `local_only` mode).
  - Memory cleanup tests ensuring screenshots are evicted from LRU cache.

---

## Phase 7 — Advanced PC Automation & Extensible Tool Ecosystem
- **Complexity:** Medium (`M`, ~4–5 sessions)
- **Dependencies:** Phase 4 (`PlanExecutor`), Phase 6 (screen context)
- **Objectives:**
  - Add fast-path local Windows controls (`system/device_control.py`): system volume, mute, display brightness, media play/pause/next/prev — routed through `PermissionEngine` (`CONTROLLED`/`SAFE` as appropriate).
  - Add safe **Recycle Bin / Trash** file deletion action (`DELETE_FILE`, `SENSITIVE`, requires bound confirmation token, never unrecoverable permanent delete by default).
  - Add window management (`system/windows.py`: focus, minimize, maximize, switch, verify foreground before `KEYBOARD_CONTROL`).
  - Add local SQLite **reminders & scheduled tasks** (`core/scheduler.py`) with non-intrusive desktop notifications.
  - Introduce clean plugin/tool registry (`tools/registry.py`) so future tools (`tools/web_search.py`, `tools/code_assistant.py`, calendar/email connectors) declare typed JSON schemas, risk tier, `Action` binding, and timeout — zero arbitrary shell execution.
  - Wire full interactive **Computer Control** and **Permissions Center** UI (one-click grant/revoke/expire, temporary timers, audit filter, live task monitor, confirmation dialogs).
- **Testing Requirements:**
  - Unit tests for tool registry schema validation and risk-tier enforcement.
  - Tests for window focus guard, recycle-bin deletion confirmation, reminders persistence, and interactive permission dialogs.

---

## Phase 8 — Personality, Polish, Observability & Packaging
- **Complexity:** Medium (`M`, ~3–4 sessions)
- **Dependencies:** Phases 3–7
- **Objectives:**
  - Implement `config/prompts.py` and `brain/personality.py`: consistent, sharp, dry-witted ULTRON voice (adjustable humor/verbosity/formality), strict honesty rules (no pretending to have feelings, memories, or capabilities it lacks), awareness of ongoing tasks.
  - Add compact floating **Mini-HUD / System Tray** mode (always-on-top optional orb overlay toggled by global hotkey).
  - Expand **README.md**, user setup guide, security model doc, and automated smoke test script.
  - Evaluate optional lightweight PyInstaller packaging / desktop shortcut + `.env` onboarding wizard (zero hardcoded secrets).
  - Optional future exploration (deferred beyond v1.0): MCP client/server bridge, local embeddings (`fastembed`/ONNX), or multi-device companion sync.
- **Testing Requirements:**
  - Personality prompt tests verifying honesty constraints and casual-vs-command differentiation.
  - End-to-end smoke test matrix across CLI + Desktop GUI in offline (`local_only`) and hybrid modes.
  - Clean-machine installation verification documented honestly.

---

## Complexity & Effort Summary

| Phase | Scope | Complexity | Estimated Focus Sessions | Key Risk |
|---|---|---|---|---|
| 0 | Hardening, Security Fixes, Event Bus | Low (`S`) | 2–3 | DB migration safety (mitigate with automated backup + copy test) |
| 1 | Hybrid AI Engine & Redaction | Medium (`M`) | 4–5 | Cloud free-tier rate limits / schema drift |
| 2 | Memory v2 (SQLite FTS5 + Layers) | Medium (`M`) | 3–4 | Prompt noise from weak retrieval (mitigate with scoring tests) |
| 3 | Streaming, Neural Orb & Desktop UI v2 | Med-High (`M-L`) | 5–6 | Qt thread/signal lifetime bugs on cancel/close |
| 4 | Bounded Planner & Autonomous Execution | High (`L`) | 5–6 | Prompt injection & runaway loops (mitigate with hard caps + `PermissionEngine`) |
| 5 | Voice Intelligence v2 (Wake/ID/TTS/Barge-in) | High (`L`) | 5–6 | Audio device quirks & echo/feedback loops on Windows 11 |
| 6 | Vision & Environmental Awareness | Med-High (`M-L`) | 4–5 | Local VLM RAM pressure on 16 GB machine |
| 7 | PC Automation v2 & Tool Registry | Medium (`M`) | 4–5 | Win32 API edge cases across DPI/multi-monitor setups |
| 8 | Personality, Mini-HUD, Docs & Polish | Medium (`M`) | 3–4 | Packaging bloat / cold-start time |
