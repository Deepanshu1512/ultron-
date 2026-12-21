# ULTRON vs Vision & OpenUltron — Gap Analysis

**Date:** 2026-12-21  
**Baseline:** ULTRON existing codebase (`138/138` passing tests) vs OpenUltron/OpenJarvis reference patterns vs ULTRON Ultimate Vision.

---

## 1. Capability Matrix

| Domain | Capability | Existing ULTRON | OpenUltron / OpenJarvis Reference | Gap / Action |
|---|---|---|---|---|
| **Intelligence** | Local Ollama integration | Implemented (`brain/llm_manager.py`, `/api/generate`, sync + async stream) | Ollama local fallback (`qwen3.5:2b`) | Refactor behind provider interface; add `/api/chat` support |
| | Cloud AI providers | Missing | NVIDIA Nemotron + OpenRouter `:free` via OmniRoute | Build in-process multi-provider adapters (Ollama + OpenAI-compat + Gemini/Anthropic optional) |
| | Automatic failover & circuit breaker | Missing | Cloud-first → Ollama fallback | Build `ProviderRouter` with health monitor, circuit breaker, local fallback |
| | Context-aware model selection | Missing | Variable effort levels (`easy`/`normal`/`hard`) | Route lightweight vs complex/coding/vision tasks to matching provider/model |
| | Outbound secret/OTP/PII redaction | Guard exists only on *memory write* & URL logs | Redaction before cloud routing | Build shared `core/redaction.py` applied to cloud prompts, logs, and memory |
| | Streaming in Orchestrator & UI | `LLMManager.generate_stream()` exists, **unused** by Orchestrator & GUI | `/v1/ultron/reply/stream` SSE events | Wire streaming + cancellation end-to-end |
| | Provider telemetry (TTFT, tokens, cost) | Missing | Speed/TTFT + Local `$0.0000` vs Cloud comparison | Track per-turn latency, TTFT, token estimate, and estimated savings |
| **Memory** | Short-term conversational memory | Implemented (`ContextManager`, 10-turn window) | Session transcript | Make thread-safe; add token budget + summarization spillover |
| | Long-term personal memory | Implemented (SQLite `memories`, CRUD + secret guard) | `ultron.db: memory` | Keep schema backward-compatible; add thread lock |
| | Episodic memory | Category exists (`episodic`), manual only | `traces.db` + `ultron.db: actions` | Auto-record key interaction episodes & tool outcomes with decay/importance |
| | Semantic memory / retrieval | SQL `LIKE` + stop-word scoring | SQLite **FTS5** (`knowledge_fts`, `traces_fts`) | Upgrade to **FTS5** first; add optional local embedding vectors later |
| | Project & task memory | `project` category only; tasks are volatile in-memory | `agents.db` (`agent_tasks`, `agent_checkpoints`) | Persist projects, tasks, plans, and checkpoints in SQLite |
| | User preference memory | `preference` category only | Profile/kv preferences | Dedicated structured preference retrieval injected smartly per context |
| | Auto memory extraction & consolidation | Missing | Learning log / digest | Post-turn conservative fact/preference extractor (user-reviewable, secret-filtered) |
| **Voice** | Speech-to-text (local) | Implemented (`faster-whisper` + `sounddevice`) | `faster-whisper` | Keep; add streaming/chunked VAD capture |
| | Text-to-speech (local) | Implemented (Windows SAPI5 PowerShell subprocess) | Local TTS (`Ultron` voice) | Replace per-call PowerShell spawn with persistent/faster engine (e.g. Kokoro/Piper/Edge optional) + personality presets |
| | Wake-word detection | Hook exists (`process_audio_turn`), **no detector** | Offline wake-word detector | Add opt-in offline wake word (e.g. `openWakeWord`) |
| | Speaker verification (Voice ID) | Missing | `voxceleb_resnet34_LM.onnx` + cosine gate (`0.78`) | Add optional local speaker-embedding gate (strictly local, opt-in) |
| | Voice interruption (barge-in) | Manual `stop_speaking()` only | Interruptible speech flow | Add VAD/energy-triggered barge-in while speaking |
| | Continuous conversation mode | Single explicit turn only | Continuous session loop | Add explicit toggled session mode with auto-timeout & visual indicator |
| | Configurable voice personalities | Basic rate/volume/lang | Voice persona | Tie voice preset + system tone to `PersonalityProfile` |
| **Vision** | Screenshot capture | Implemented (`ScreenObserver`, `mss`/`Pillow`) | `VISION MODE` toggle | Keep; stop storing raw PNG bytes in `ContextManager`/`_task_results` |
| | Active window inspection | Implemented (Win32 `user32` + `psutil`) | Active context awareness | Keep; expose structured context safely when opted in |
| | Camera input | Missing (`perception/` empty) | Optional vision input | Add opt-in camera capture (OFF by default, explicit consent indicator) |
| | Screenshot/image understanding & VQA | Missing | Screen parsing | Wire multimodal vision provider (local Ollama VLM like `qwen2.5vl`/cloud VLM fallback) |
| | Object recognition / OCR | Missing | Screen/object awareness | Add optional local OCR / VLM-backed analysis |
| **Automation** | Launch / list / close apps | Implemented (allowlist, `shell=False`, `WM_CLOSE` w/ confirm) | Fast-path app launching | Keep; fix persistent multi-target permanent grants |
| | Workspace file ops (list/search/read/write/copy/move/rename) | Implemented (sandboxed, secret-blocked, no delete) | File operations | Keep; add explicit safe Trash/Recycle-Bin delete with `SENSITIVE` confirmation |
| | Mouse & keyboard control | Implemented (Win32 `SendInput`, validated, timed) | Desktop control | Keep; add window focus verification before typing |
| | Volume / brightness / media fast-path | Missing | ~0.1s local fast-path | Add SAFE/CONTROLLED Windows media/volume/brightness handlers |
| | Workflow execution & progress | Missing | Multi-step agent tasks | Build workflow/plan executor atop `ExecutionEngine` |
| | Reminders / scheduled checks | Missing | `ultron.db: reminders`, `digest.db` | Add lightweight local SQLite reminders + notification hook |
| | Browser automation | Empty stub (`automation/browser.py`) | Optional external channels | Defer to later phase; require strict permission gating |
| **Autonomy** | Goal decomposition & planning | Missing (`brain/planner.py` empty) | Composable agents (`agents.db`) | Build bounded `TaskPlanner` (max steps, tool allowlist, budget) |
| | Multi-step execution & monitoring | Single-action only | `agent_tasks` + `agent_checkpoints` | Build `PlanExecutor` with step traces, verification, checkpoints |
| | Error recovery | Single-turn safe error string | Checkpoints / retry | Add bounded retry, alternate tool/provider fallback, clean rollback/pause |
| | Sensitivity gates during autonomy | Strong per-action `PermissionEngine` | Spoken confirmation gates | Require plan approval for risky plans + bound token per `SENSITIVE` step |
| **Personality** | Consistent persona & humor | 2-line static system prompt | Ultron voice persona | Build `config/prompts.py` + `PersonalityManager` (concise, witty, honest, zero fake feelings) |
| | Casual chat vs command intent | Regex/phrase fast-path only | Fast-path + LLM agent | Add hybrid classifier: fast-path regex → lightweight LLM structured intent router |
| | Task & continuity awareness | Recent 10 turns only | Session + ongoing tasks | Inject concise active-task/plan state & relevant preferences into prompt |
| **UI** | Modern dark desktop shell | Implemented (PySide6, 9 views, dark charcoal/cyan) | WebGL2 orb + 3-pane workspace | Keep PySide6! Upgrade visual polish, typography, animations |
| | Live animated neural orb / status HUD | Missing | WebGL2 orb / Sentinel hologram (`orb_state.py`) | Build native PySide6 animated orb widget driven by `RuntimeEventBus` |
| | Real-time streaming chat + tool cards | Non-streaming chat only | Streaming reply + collapsible tool steps | Add streaming tokens, stop button, collapsible plan/tool trace cards |
| | Interactive Voice / Memory / Computer / Permissions views | Mostly read-only Phase 1 | Full controls | Wire full CRUD, controls, confirmation modals, grant/revoke |
| | Provider status, telemetry & health | Basic Ollama ping + CPU/RAM/Disk | GPU/VRAM, headroom, TTFT, cost comparison | Add GPU/VRAM (when available), TTFT, provider health, cost savings |
| | Settings & customization | Read-only snapshot | Skin/theme/voice toggles | Add validated persisted settings editor (theme accent, voice, providers, policies) |
| **Security** | Tiered permissions & bound tokens | **Strong** (`PermissionEngine` + `PermissionStore`) | Simpler `approvals.db` | **Preserve core model**; fix multi-target PK bug |
| | Audit logging | SQLite `permission_audit_log` | `audit.db: security_events` | Keep; add log redaction + plan/task correlation IDs |
| | No arbitrary shell without auth | Enforced (`shell=False`, allowlist) | Confirmed terminal commands | Never add unrestricted shell tool; keep explicit allowlist & sandboxing |
| | Execution fail-closed safety | **Bug**: missing handler returns `"simulated"` | N/A | Change default to fail-closed (`not_implemented`) |

---

## 2. What Should NOT Be Changed (Preserved Core Assets)

1. **`core/permissions.py` Security Model**: The `INTERNAL` / `SAFE` / `CONTROLLED` / `SENSITIVE` tiering, prohibition of permanent grants for `SENSITIVE`, single-use bound `confirmation_token` matching `(action, target, request_id)`, atomic one-time consumption, and wildcard blocking are stronger than OpenUltron's spoken-confirmation model. **Evolve carefully; never weaken.**
2. **`core/execution_engine.py` Authorization Boundary**: The rule that bare `confirmed=True` from callers (or an LLM) is ignored and only `PermissionEngine`-verified tokens unlock sensitive handlers is foundational.
3. **SQLite as the Storage Engine**: No technical reason exists to replace SQLite with Postgres/Mongo/VectorDB servers. SQLite with WAL mode + FTS5 handles ULTRON's local-first single-user workload with zero daemon overhead.
4. **Single-Database Simplicity**: Keep `ultron.db` unified rather than splitting into 10 separate SQLite files like OpenJarvis.
5. **Existing PySide6 Desktop Stack**: `PySide6-Essentials` is lightweight, native on Windows 11, already tested headless (`QT_QPA_PLATFORM=offscreen`), and avoids running a browser + Node/WebGL2 server stack.
6. **Workspace Sandboxing & Secret Guards**: `WorkspaceFileManager` path/secret restrictions, `ApplicationManager` `shell=False` allowlist, and `memory/long_term.py` `_SENSITIVE_PATTERNS` must remain mandatory on every new tool and memory write path.
7. **Existing CLI (`interface/terminal.py`) & `main.py`**: Preserve full CLI compatibility and existing 138 tests throughout every phase.
8. **Strict Explicit-Consent Defaults**: Microphone, camera, and cloud data egress remain **opt-in / user-visible**.

---

## 3. Priority Improvement List (Immediate Fixes Before Major Features)

1. **Fix `PermissionStore` composite key** (`(action, target)` uniqueness instead of `action PRIMARY KEY`, with backward-compatible migration) so multiple target-scoped permanent grants work reliably.
2. **Add `threading.RLock` to `MemoryDatabase`, `TaskManager`, and `ContextManager`** so background workers, voice loop, and planner threads are safe without relying solely on a coarse GUI lock.
3. **Remove raw `image_bytes` from `ContextManager` / `_task_results`** (store ephemeral handle or bounded LRU cache with summary metadata instead).
4. **Fail closed on unregistered `ExecutionEngine` handlers** (require explicit `allow_simulation=True` in tests/dev only).
5. **Add `core/redaction.py`** and hook it into `core/logger.py`, outbound cloud requests, and memory validation.
6. **Replace `datetime.utcnow()`** in `core/task_manager.py` with `datetime.now(timezone.utc)`.
7. **Anchor `db_path` / `log_file`** safely (while preserving `ULTRON_DB_PATH` overrides and existing `ultron.db` in workspace).
