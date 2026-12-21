# OpenUltron Analysis

**Analysis Date:** 2026-12-21  
**Primary Source Inspected:** `C:\Users\ravin\OneDrive\Desktop\OpenUltron-main` (code, `README.md`, `pyproject.toml`, `Screenshots/images1.png`–`images5.png`)  
**Supplementary Local Metadata Inspected (schema only, zero secrets/contents read):** `C:\Users\ravin\.openjarvis` database table lists and `voiceid/` file listing.

---

## 1. Important Distinction: Repository Package vs Full Installed Runtime

During inspection, a critical structural fact became clear:

1. **`OpenUltron-main` on disk is a lightweight companion package (`openultron-core` v1.1.0)** containing **4 tiny stdlib Python modules** (~177 lines total), a `README.md`, `pyproject.toml`, `LICENSE`, and 5 screenshots. Those modules are pure-Python reference/diagnostic components (for example, `cli.py` prints a JSON report using hardcoded sample vectors and static endpoint definitions).
2. **The full OpenUltron experience** (described in `README.md`, shown in `Screenshots/`, and reflected in `C:\Users\ravin\.openjarvis`) runs as a desktop voice companion layered on top of **Stanford OpenJarvis**, plus **OmniRoute** (local routing proxy), **Ollama** (local inference), a local assistant HTTP server, and an ONNX speaker-verification model.

> **Verification Boundary:** This document strictly distinguishes what was directly verified in `openultron_core` code and `~/.openjarvis` SQLite schemas from capabilities described in `README.md` or depicted in screenshots. No `cloud-keys.env`, `owner.key`, or database row contents were read.

---

## 2. Contents of `OpenUltron-main`

| Path | Size | Role (Verified Directly) |
|---|---|---|
| `pyproject.toml` | 355 B | Defines `openultron-core` v1.1.0, Python `>=3.11`, zero dependencies |
| `README.md` | 2.3 KB | Documents architecture: OpenJarvis + wake word + Voice ID + WebGL2 orb + OmniRoute + Ollama fallback |
| `openultron_core/__init__.py` | 603 B | Exports `OrbVisualMode`, `OrbStateFrame`, `transition_orb_state`, `ProviderEndpoint`, `RouteDecision`, `select_completion_route`, `SpeakerProfile`, `cosine_similarity`, `verify_speaker` |
| `openultron_core/omniroute.py` | 1.7 KB | Dataclasses `ProviderEndpoint`/`RouteDecision` + `select_completion_route()` enforcing `ipaddress.is_loopback` and failing over across `nvidia-nemotron` (`:20128`) → `openrouter-free` (`:20128`) → `ollama-local` (`:11434`, `qwen3.5:2b`) |
| `openultron_core/orb_state.py` | 2.2 KB | Pure state machine mapping runtime events (`idle`, `wake`, `listen`, `think` with `easy`/`normal`/`hard`, `tool`, `speak`, `error`) to `OrbStateFrame(mode, sheet_density, ring_rpm, pulse_gain, hud_skin)` |
| `openultron_core/voice_id.py` | 1.1 KB | `SpeakerProfile` + bounded `cosine_similarity()` + `verify_speaker(threshold=0.78)` |
| `openultron_core/cli.py` | 2.2 KB | Diagnostics CLI (`openultron status [--offline] [--skin orb|humanoid]`) returning JSON with sample vectors |
| `Screenshots/images1-5.png` | 1.5 MB | Visual reference for branding, dual HUD skins, OpenJarvis stack diagram, orb states, and web dashboard |

---

## 3. Observed Local Runtime Architecture (`~/.openjarvis` Schema Only)

The installed OpenJarvis runtime stores state across **10 separate SQLite databases** and one ONNX speaker model:

| File | Verified Table Names / Details | Architectural Purpose |
|---|---|---|
| `agents.db` | `managed_agents`, `agent_tasks`, `channel_bindings`, `agent_checkpoints`, `agent_messages`, `agent_learning_log` | Persistent multi-agent registry, task queue, resumable checkpoints, channel links, learning log |
| `approvals.db` | `pending_actions`, `permission_memory` | Pending confirmation queue and remembered approvals |
| `audit.db` | `security_events` | Dedicated security audit trail |
| `knowledge.db` | `knowledge_chunks`, `knowledge_fts` (+ FTS5 shadow tables) | Full-text searchable RAG/knowledge store using **SQLite FTS5** |
| `traces.db` | `traces`, `trace_steps`, `traces_fts` (+ FTS5 shadow tables) | Structured execution traces (step-by-step tool calls/reasoning) searchable with FTS5 |
| `telemetry.db` | `telemetry`, `mining_stats` | Latency, token, energy/cost metrics |
| `ultron.db` | `actions`, `memory`, `reminders`, `kv` | Companion-specific action log, memory, reminders, key-value state |
| `app_usage.db` | `usage` | Application usage tracking |
| `digest.db` | `digests` | Periodic summaries / digests |
| `sync_state.db` | `sync_state` | External connector sync cursors |
| `voiceid/voxceleb_resnet34_LM.onnx` | 26.5 MB ONNX model | Local VoxCeleb ResNet34 speaker-embedding model for Voice ID verification |

---

## 4. Documented Capabilities & UI Patterns (README + Screenshots)

### 4.1 Core Capabilities (from `README.md`)
1. **Offline Wake-Word + Speaker-Verified Voice Gate**: Enrolls 3 short spoken phrases locally under `~/.openjarvis` so TV/media/other speakers cannot trigger commands.
2. **Fast-Path Local Actions (~0.1s)**: Deterministic low-latency handling for volume, display brightness, media controls, and launching apps without waiting for LLM inference.
3. **Hybrid Zero-Cost Routing via OmniRoute**: Routes cloud free tiers (NVIDIA Nemotron, OpenRouter `:free`) through loopback (`127.0.0.1:20128`) and transparently falls back to local Ollama (`127.0.0.1:11434`, e.g., `qwen3.5:2b`).
4. **Loopback Isolation & Redaction**: Keeps assistant server (`127.0.0.1:8000`), OmniRoute, and Ollama bound strictly to localhost with secret/OTP/card redaction before outbound cloud requests.
5. **Spoken Confirmation Gates**: Prompts for confirmation on sensitive actions.
6. **Streaming Event-Driven HUD**: Consumes `/v1/ultron/reply/stream` token/state events to animate the orb across states.

### 4.2 Visual & UX Design Patterns (from `Screenshots/`)
- **`images1.png` (Brand Aesthetic)**: Deep obsidian/black canvas, luminous particle-cloud neural core (OpenUltron uses crimson/amber; ULTRON currently uses steel cyan — accent color should be configurable as a theme token).
- **`images2.png` (Voice HUD)**:
  - Dual swappable visual skins: compact **Neural Orb** vs full **Humanoid/Sentinel Hologram** mesh.
  - Floating translucent **Transcript** card on the left.
  - Dense **System Telemetry** card on the right: CPU, RAM, GPU, VRAM bars, headroom breakdown, circular **Health %** gauge, plus live `MODEL`, `GRAPHICS`, `SPEED` (time-to-first-word), `EARS` (STT source/lang), `VOICE` (TTS), and `UPTIME`.
  - Top bar with clock + minimal icon actions (Vision toggle, History/Logs, Settings).
  - Centered `STANDBY` indicator + `VISION MODE` pill button + bottom command bar (`mic` button + `Type a command...`).
- **`images3.png` (OpenJarvis Stack)**: Clean 4-domain mental model — **User Interfaces** → **Agents** → **Intelligence / Engine / Hardware** + **Tools & Memory** + **Learning**.
- **`images4.png` (Expressive Runtime State Machine)**: Visually distinct animations tell the user what the AI is doing without reading text:
  - `Listening` — soft surface ripple synced to mic amplitude.
  - `Using a tool` — two counter-rotating orbital rings.
  - `Thinking` — curling particle sheets scaled by reasoning effort (`easy` / `normal` / `hard`).
  - `Speaking` — pulsing synaptic lattice synced to TTS output.
- **`images5.png` (Workspace / Deep Research Dashboard)**:
  - Clean 3-column layout: Left sidebar (`Chat`, `Dashboard`, `Data Sources`, `Agents`, `Logs`, `Settings`), Center streaming chat with collapsible tool-search step cards and inline citations, Right telemetry panel with **Session Stats** (`Requests`, `Output Tokens`), **Device** (`Power`, `Energy`), and **Local vs Cloud Cost Comparison** (`Local $0.0000` vs GPT/Claude/Gemini).

---

## 5. Strengths vs Weaknesses of OpenUltron / OpenJarvis

### Strengths Worth Learning From
- **Event-driven runtime state machine** (`idle` → `wake` → `listen` → `think(effort)` → `tool` → `speak` → `error`) uniting backend execution with UI feedback.
- **Speaker verification (Voice ID)** with a compact 26 MB local ONNX embedding model to reject TV/background speech before triggering actions.
- **Loopback enforcement + outbound secret/OTP/card redaction** before sending prompts to cloud providers.
- **Transparent local-vs-cloud failover** with TTFT/speed telemetry and visible cost savings (`$0.0000` local).
- **SQLite FTS5** for fast offline full-text search across knowledge and execution traces (`knowledge_fts`, `traces_fts`).
- **Execution traces & resumable task checkpoints** (`traces`, `trace_steps`, `agent_checkpoints`) for multi-step autonomous tasks.
- **Fast-path local OS commands** (volume, brightness, media) bypassing LLM latency.
- **Clean 3-pane workspace** (navigation | streaming conversation + collapsible tool steps | live telemetry).

### Patterns We Should **NOT** Blindly Copy
- **Do NOT fragment storage into 10 SQLite files immediately**: Separate DB files break cross-table transactions, complicate backups, and multiply connection/lock management. One WAL-mode SQLite DB with well-normalized tables + FTS5 is cleaner for ULTRON's scale.
- **Do NOT weaken ULTRON's security model**: OpenUltron's spoken confirmation gate and generic `permission_memory` are weaker than ULTRON's existing `PermissionEngine` (tiered actions, target-scoping, single-use bound confirmation tokens, permanent-grant prohibition on `SENSITIVE`, atomic consumption). Voice can be misheard or replayed — sensitive actions must keep explicit bound confirmation.
- **Do NOT replace PySide6 with a browser/localhost HTTP + WebGL2 server**: Adding FastAPI/Node/WebGL2 introduces extra daemon processes, CORS/auth surface, and startup fragility. ULTRON already has a crisp, fast native PySide6 desktop shell that can render an animated neural orb natively (via `QPainter` or lightweight OpenGL widget) without `QtWebEngine`.
- **Do NOT adopt RL/GRPO/LoRA self-improvement ("Learning") now**: High complexity and GPU/VRAM cost with low ROI on a 16 GB RAM system compared to strong memory retrieval, tool orchestration, and task planning.
- **Do NOT require an external OmniRoute proxy as a mandatory dependency**: ULTRON can implement a clean in-process `ProviderRouter` (with direct provider adapters for Ollama, OpenAI-compatible/OpenRouter/NVIDIA NIM/Gemini, etc.) while still optionally allowing a local loopback proxy endpoint if configured.

---

## 6. Independent Features Worth Implementing in ULTRON

1. **In-process Hybrid Provider Router** (`brain/providers/*` + `brain/router.py`): Ollama local primary/fallback + optional cloud free/paid providers via clean protocol adapters, health probes, circuit breakers, outbound PII/secret redaction, TTFT & cost tracking.
2. **SQLite FTS5 + Hybrid Semantic Retrieval**: Upgrade `ultron.db` in place (backward-compatible) with FTS5 virtual tables and optional lightweight local embeddings.
3. **Structured Execution Traces & Task Checkpoints**: Persist multi-step task plans, steps, tool outputs, and recovery checkpoints in SQLite.
4. **Runtime State Bus / Orb State Machine**: Lightweight typed event emitter driving UI status & an expressive PySide6 neural-orb widget (`idle`/`wake`/`listen`/`think(effort)`/`tool`/`speak`/`error`).
5. **Speaker Verification (Voice ID) + Wake-Word Pipeline**: Optional, opt-in local wake word + ONNX speaker embedding verification wired into `VoiceConversationManager.process_audio_turn()`.
6. **Expanded Fast-Path Local Controls**: Volume, brightness, media keys, reminders, and app-usage tracking — all strictly routed through `PermissionEngine`.
7. **Collapsible Tool-Step Cards & Telemetry Rail**: Adapt the best UX patterns from `images2.png` and `images5.png` into ULTRON's existing PySide6 dark command center.
