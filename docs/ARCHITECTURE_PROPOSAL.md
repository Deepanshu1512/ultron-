# ULTRON — Target Architecture Proposal

**Date:** 2026-12-21  
**Status:** **Approved by User** (Implementing Phase 0 Only — Phase 1+ held until Phase 0 verified)  
**Guiding Principle:** Evolve ULTRON's proven modular Python + SQLite + PySide6 foundation with OpenUltron-inspired UX, hybrid intelligence, voice gating, and bounded autonomy—while keeping `PermissionEngine` as the sole authority for real-world actions.

---

## 1. System Architecture Overview

```mermaid
flowchart TB
    subgraph Surfaces["Presentation Surfaces"]
        CLI["CLI (interface/terminal.py)"]
        GUI["PySide6 Command Center<br/>+ Neural Orb & Mini-HUD"]
        VoiceIO["Voice Session Controller<br/>(Wake · Voice ID · STT · Barge-In · TTS)"]
    end

    subgraph AppLayer["Application & Event Layer"]
        Facade["Shared Service Facade<br/>(thread-safe, UI-agnostic)"]
        Bus["core/events.py<br/>(RuntimeEventBus -> Orb/UI/Logs)"]
    end

    subgraph Intelligence["Intelligence & Planning"]
        Orch["core/orchestrator.py"]
        Decision["brain/decision_engine.py<br/>(Casual vs Query vs Action vs Goal)"]
        Personality["brain/personality.py<br/>+ config/prompts.py"]
        Planner["brain/planner.py<br/>(Bounded DAG Plan Generator)"]
        PlanExec["core/plan_executor.py<br/>(Checkpoints · Recovery · Approval Pauses)"]
        Router["brain/router.py<br/>(ProviderRouter · Health · Circuit Breaker · Cost)"]
        Providers["brain/providers/<br/>Ollama · OpenAI-Compat · Gemini"]
    end

    subgraph Context["Memory & Perception"]
        Mem["memory/<br/>MemoryManager + HybridRetriever (FTS5 + Layers)"]
        Ctx["core/context_manager.py<br/>(Short-Term Window, RLock)"]
        Perception["perception/<br/>Screen · Vision VLM · Opt-In Camera · Env"]
    end

    subgraph Security["Security Boundary (Trust Root)"]
        Redact["core/redaction.py<br/>(Outbound/Log/Memory Secret Scrubber)"]
        Exec["core/execution_engine.py<br/>(Fail-Closed · Timeout · Verify)"]
        Perm["core/permissions.py<br/>(Tiers · Grants · Expiry · Bound Tokens)"]
    end

    subgraph Tools["Controlled Tool & OS Layer"]
        Registry["tools/registry.py<br/>(Typed Tool Specs + Risk Tier)"]
        Comp["automation/computer.py"]
        Sys["system/<br/>Apps · Files · Windows · Mouse · Kbd · Device · Monitor"]
        Sched["core/scheduler.py<br/>(Local Reminders)"]
    end

    DB[("ultron.db (SQLite + WAL + FTS5)<br/>memories · memories_fts · episodes · preferences<br/>projects · tasks_history · task_steps<br/>permissions · permission_audit_log · reminders")]

    CLI --> Facade
    GUI --> Facade
    VoiceIO --> Facade
    Facade --> Orch
    Orch --> Decision
    Orch --> Personality
    Orch --> Ctx
    Orch --> Mem
    Orch --> Perception
    Orch --> Planner
    Planner --> PlanExec
    PlanExec --> Exec
    Orch --> Router
    Planner --> Router
    Perception --> Router
    Router --> Redact
    Router --> Providers
    Exec --> Perm
    Exec --> Registry
    Registry --> Comp --> Sys
    Registry --> Sched
    Mem --> DB
    Perm --> DB
    PlanExec --> DB
    Sched --> DB
    Orch -.-> Bus
    Router -.-> Bus
    PlanExec -.-> Bus
    VoiceIO -.-> Bus
    Exec -.-> Bus
    Bus -.-> GUI
```

---

## 2. Trust Boundaries & Security Architecture

```mermaid
flowchart LR
    subgraph Untrusted["Untrusted / Advisory Zone"]
        UserText["Raw User / Voice Text"]
        External["Cloud LLMs / Web / Files / Screen Text"]
    end

    subgraph TrustRoot["Deterministic Trust Root (Python Code)"]
        Redact["core/redaction.py"]
        Policy["PermissionEngine<br/>(No LLM bypass)"]
        Human["Explicit Human Approval<br/>(UI Modal / CLI Prompt)"]
        Exec["ExecutionEngine<br/>(Fail-Closed)"]
    end

    subgraph OS["OS / External Side Effects"]
        Workspace["Sandboxed Workspaces"]
        Apps["Allowlisted Apps & Controls"]
        Sensitive["Delete / Overwrite / Close / Send"]
    end

    UserText -->|"may contain prompt injection"| External
    External -->|"tool proposal only"| Exec
    Human -->|"issues bound single-use token"| Policy
    Policy -->|"authorizes"| Exec
    Exec --> Workspace
    Exec --> Apps
    Exec --> Sensitive
    External -.->|"CANNOT grant permissions<br/>CANNOT run raw shell"| Policy
    Policy -.->|"scrubs before cloud egress"| Redact
```

### Hard Security Invariants
1. **LLM is NEVER a security authority**: Neither local nor cloud models can call `PermissionEngine.grant()`, mint a `confirmation_token`, modify `allowed_roots`, or execute arbitrary shell commands.
2. **Fail-closed execution**: `ExecutionEngine` rejects unregistered actions in production mode (`allow_simulation=False`).
3. **Bound single-use confirmations**: Every `SENSITIVE` action (`OVERWRITE_FILE`, `DELETE_FILE`, `CLOSE_APPLICATION`, `SEND_EMAIL`, `MAKE_CALL`, `INSTALL_SOFTWARE`, `MODIFY_SYSTEM_SETTINGS`, `EXTERNAL_AUTOMATION`) requires a fresh token bound to `(action, normalized_target, request_id)` issued solely by direct user interaction (UI dialog or CLI prompt). Spoken "yes" alone is never sufficient for `SENSITIVE` actions.
4. **Composite target-scoped persistence**: `PermissionStore` migrates to `(action, target)` uniqueness so permanent grants for one app/folder never overwrite or widen another.
5. **Centralized secret/PII redaction (`core/redaction.py`)**: Applied to (a) outbound non-loopback LLM/VLM prompts, (b) Loguru log records, (c) memory writes, and (d) audit metadata. Detects API keys, private keys, bearer tokens, passwords, OTP-style secrets, SSNs, and payment card numbers (Luhn-checked).
6. **Loopback & egress discipline**: `routing_mode="local_only"` strictly enforces `ipaddress.is_loopback` checks (inspired by OpenUltron's `omniroute.py`) so no bytes leave the machine.
7. **Untrusted content isolation**: Text read from files, screens, or web pages is framed as data in LLM prompts; `PlanExecutor` refuses to let tool outputs inject new plan steps automatically.
8. **No unrestricted shell**: All OS operations go through typed, validated Python handlers (`shell=False`, allowlisted paths/executables).

---

## 3. Hybrid AI Provider Abstraction (`brain/providers/*` & `brain/router.py`)

### Provider Interface Contract
- **`LLMProvider` (Protocol)**:
  - `provider_id: str`, `capabilities: ProviderCapabilities` (`streaming`, `chat`, `vision`, `tool_calling`, `is_local`, `max_context_tokens`, `cost_per_1k_in/out`).
  - `health_check() -> ProviderHealth` (`healthy`, `latency_ms`, `models`, `last_error`).
  - `generate(request: GenerationRequest) -> GenerationResponse`.
  - `stream(request: GenerationRequest) -> AsyncIterator[StreamChunk]` (or cancellable sync iterator adapter for worker threads).
- **Initial Adapters** (zero extra heavy SDKs — reuse `httpx` already in `requirements.txt`):
  1. `OllamaProvider`: Wraps existing `LLMManager` + adds `/api/chat` structured message support.
  2. `OpenAICompatibleProvider`: Works with OpenRouter, NVIDIA NIM, LM Studio, vLLM, or optional local OmniRoute proxy (`127.0.0.1:20128`) via env-configured `base_url` + `api_key`.
  3. `GeminiProvider` (optional): Thin REST adapter using `GEMINI_API_KEY` from env/OS store when configured.

### Routing Policy & Continuity
- **`ProviderRouter`** selects a provider chain per `TaskKind` (`chat_fast`, `reasoning`, `coding`, `vision`, `planning`):
  - Modes: `local_only`, `local_first`, `cloud_first_local_fallback`, `task_routed`.
  - **Circuit breaker**: Tracks consecutive failures/429s per provider; opens for configurable cooldown (e.g., 60s) and transparently routes to next healthy provider ending with local Ollama.
  - **Conversation continuity**: Canonical history is stored as role-tagged `ChatMessage` objects in `ContextManager`, independent of any provider wire format — switching from cloud to local Ollama mid-conversation loses zero context.
  - **Telemetry**: Emits `ProviderCallEvent` (provider, model, TTFT ms, total ms, token estimate, estimated cloud cost vs `$0.00` local savings) to `RuntimeEventBus` and `tasks_history`.

---

## 4. Advanced Multi-Layer Memory Architecture (`memory/*`)

Single SQLite database (`ultron.db`, WAL mode, `RLock`-guarded, backward-compatible migrations via `schema_version` table):

| Memory Layer | Storage | Purpose & Retrieval |
|---|---|---|
| **Short-Term (Working)** | `ContextManager` (RAM, `RLock`) | Recent N turns + active task ID + token cap; summary spillover on overflow |
| **Long-Term Personal** | `memories` + `memories_fts` (FTS5) | Explicit facts, notes, user details; BM25 + importance + recency |
| **Preference Memory** | `preferences` table | Structured key/value prefs (tone, units, default browser, preferred workspace) always eligible for compact prompt header |
| **Episodic Memory** | `episodes` table (+ FTS5) | Timestamped summaries of significant sessions, completed plans, and user outcomes |
| **Project & Task Memory** | `projects`, `tasks_history`, `task_steps` | Persistent projects, multi-step plans, checkpoints, step outcomes, tool traces |
| **Semantic Layer (Optional)** | `memory_embeddings` table (BLOB) | Disabled by default; ready for local ONNX embeddings later without changing public API |

### Context-Budgeted Retrieval (`HybridMemoryRetriever`)
1. Always include compact active **preferences** (e.g., ≤ 300 chars) and active **task/project** summary (if any).
2. Query `memories_fts` and `episodes_fts` with BM25; fall back gracefully to existing keyword scoring if FTS returns empty.
3. Score = `w_bm25 * norm_bm25 + w_imp * importance + w_rec * recency_decay + w_proj * project_match (+ w_vec * cosine if enabled)`.
4. Cap total injected memory block by character/token budget (e.g., ≤ 1,500 chars default) and return **provenance IDs** so the UI can explain why ULTRON remembered something.
5. Every write passes secret/privacy validation.

---

## 5. Autonomous Task Planning & Execution (`brain/planner.py`, `core/plan_executor.py`)

```mermaid
stateDiagram-v2
    [*] --> Classify
    Classify --> CasualReply: CASUAL_CHAT
    Classify --> SingleTool: FAST_PATH / SINGLE_ACTION
    Classify --> PlanDraft: MULTI_STEP_GOAL
    PlanDraft --> PolicyCheck: Validate schema & max_steps
    PolicyCheck --> AwaitingApproval: Contains NEEDS_GRANT / SENSITIVE
    PolicyCheck --> RunningStep: All steps SAFE / granted
    AwaitingApproval --> RunningStep: User approves (bound token)
    AwaitingApproval --> Cancelled: User denies
    RunningStep --> VerifyStep: ExecutionEngine outcome
    VerifyStep --> RecoverStep: Recoverable failure (retries left)
    RecoverStep --> RunningStep: Bounded retry / fallback
    RecoverStep --> PausedError: Retries exhausted
    VerifyStep --> AwaitingApproval: Next step SENSITIVE
    VerifyStep --> RunningStep: Next step permitted
    VerifyStep --> Completed: All steps verified
    RunningStep --> Cancelled: User cancel
    Completed --> [*]
    Cancelled --> [*]
    PausedError --> [*]
```

- **Hard limits**: `max_steps = 8`, `max_retries_per_step = 2`, wall-time budget per plan, only registered `tools/registry.py` actions allowed.
- **Checkpointing**: Each step transition persists to `task_steps`, enabling clean crash recovery, pause/resume, and full execution-trace inspection.
- **Honest reporting**: Distinguishes `completed`, `partial`, `paused_for_approval`, `failed`, and `cancelled` — never reports success unless post-action verification passes.

---

## 6. Voice & Vision Subsystems

### Voice Pipeline (`voice/*`)
- **Explicit Consent Default**: Microphone is OFF at startup; no hidden recording.
- **Modular Protocol Chain**:
  `AudioStream` → *(optional)* `WakeWordDetector` → *(optional)* `SpeakerVerifier` (local ONNX cosine gate, e.g., threshold `0.78`) → `SpeechRecognizerBackend` (`faster-whisper`) → `VoiceConversationManager` → `Orchestrator` → `SpokenTextFormatter` → `TTSEngine` (local Piper/Kokoro option or `WindowsSapiTTSEngine` fallback).
- **Barge-In & Continuous Mode**: When continuous mode is explicitly enabled, VAD detects user speech energy to call `generator.stop()` immediately and transition smoothly back to `LISTENING`, returning to `STANDBY` after inactivity timeout.

### Vision Pipeline (`perception/*`)
- **Explicit Consent Default**: Camera is OFF by default with a prominent active indicator when enabled.
- **Bounded Screenshot Handling**: `ScreenObserver` writes PNG bytes to an in-memory bounded LRU `ScreenshotCache` (e.g., max 5 entries, TTL 5 min) and returns a lightweight `artifact_id` to `Orchestrator`/`TaskManager`/`ContextManager` — eliminating RAM leaks.
- **Vision Analysis**: Routes through `ProviderRouter` with `TaskKind.VISION` (local Ollama VLM preferred when installed; cloud VLM only if permitted and user explicitly acknowledges screenshot egress).
- **Lazy Optional Imports**: OpenCV (camera) and OCR libraries are optional extras so the core installation stays fast and lean.

---

## 7. Event-Driven UI & Personality Architecture

### `RuntimeEventBus` (`core/events.py`)
- Lightweight, thread-safe in-process pub/sub decoupling backend subsystems from PySide6 & CLI.
- Drives `OrbStateFrame` (adapted from OpenUltron's clean state-machine concept): `idle`, `wake_word`, `listening`, `thinking_easy`, `thinking_normal`, `thinking_hard`, `tool_running`, `speaking`, `error`.
- Also streams live events to Home/Chat/Mission Control/Permissions panels (token deltas, tool steps, provider health/failover, memory hits, audit entries).

### Native PySide6 Neural Orb (`interface/desktop_ui/orb_widget.py`)
- Pure `QPainter` procedural particle/ring/pulse animation at ~30–60 FPS (pauses cleanly when hidden/minimized to save CPU).
- Configurable accent themes: **Steel Cyan** (current ULTRON identity) and **Crimson Core** (OpenUltron-inspired option).
- Zero `QtWebEngine`, zero Node.js, zero background HTTP server required.

### Personality (`config/prompts.py`, `brain/personality.py`)
- Structured, concise system prompt builder injecting:
  - Consistent persona traits (sharp, calm, dry wit when appropriate, concise for voice, detailed for text/code).
  - Honesty rules (never claims human emotions, subjective experiences, or unverified capabilities).
  - Runtime snapshot (active mode, active task/plan summary, user preferences, current time).
  - Strict separation between casual conversation and actionable commands.

---

## 8. Key Architecture Decisions (ADRs)

| ID | Decision | Rationale |
|---|---|---|
| ADR-01 | Stay on **PySide6-Essentials** (no WebGL2 browser stack) | Preserves working tested GUI, avoids extra daemon/auth surface, native Windows 11 performance |
| ADR-02 | Keep **single SQLite DB (`ultron.db`)** with WAL + FTS5 | Zero server overhead, atomic cross-table transactions, simple backup; avoids OpenJarvis's 10-DB sprawl |
| ADR-03 | Build **in-process `ProviderRouter`** (OmniRoute optional) | Eliminates mandatory external proxy process while still allowing loopback proxy URLs |
| ADR-04 | Preserve **`PermissionEngine` bound tokens** over spoken confirmation | Voice can be spoofed/misheard; `SENSITIVE` actions require explicit bound UI/CLI confirmation |
| ADR-05 | Keep **CLI + GUI** sharing one backend stack | Existing 138 tests and terminal power-user workflows remain first-class |
| ADR-06 | Defer RL/LoRA self-training & multi-agent swarms | High RAM/GPU/complexity cost; core memory + FTS5 + bounded planning deliver far greater immediate value |

---

## 9. Approved Architecture Decisions (2026-12-21)

The following user decisions govern implementation across Phases 0–8:

1. **Roadmap Sequence:** Phases 0–8 approved. Start with **Phase 0 — Core Hardening & Security Fixes**; keep ULTRON independently runnable and fully tested after every phase. Do not begin Phase 1 until Phase 0 is implemented and verified.
2. **AI Providers (Phase 1):**
   - **OpenRouter** — primary cloud provider.
   - **Gemini API** — additional cloud provider.
   - **Ollama** — local AI provider and automatic fallback.
   - **Optional OmniRoute** — loopback integration (`127.0.0.1:20128`) when configured.
   - Strict provider abstraction layer (`brain/providers/*` + `brain/router.py`) so providers switch without modifying core orchestration.
3. **UI Theme & Neural Orb (Phase 3):**
   - Support both **Steel Cyan** (default) and **Crimson Core** themes as a switchable option.
   - Build the animated neural orb natively using **PySide6 `QPainter`** (no `QtWebEngine`/Node/browser stack).
4. **Voice TTS (Phase 5):**
   - Prioritize local offline neural TTS (**Kokoro** or **Piper**).
   - Keep **Windows SAPI5** as zero-download fallback.
   - Support optional **Edge Neural TTS** when online and enabled.
5. **Vision (Phase 6):**
   - Lightweight local VLM with optional cloud VLM fallback.
   - Camera and screen access remain strictly permission-controlled and OFF by default.
6. **Hard Engineering Rule:** Never report simulated success for unimplemented functionality. Preserve and strengthen `PermissionEngine`.
