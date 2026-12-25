# ULTRON Developer Extension Guide — Safe Tool Authoring

**Core Security Principle:** *Intelligence ULTRON ki, authority user ki.*

All desktop and system tools in ULTRON are managed through [`ToolRegistry`](../tools/registry.py) and executed exclusively through [`ExecutionEngine`](../core/execution_engine.py) under the authority of [`PermissionEngine`](../core/permissions.py).

---

## 1. Non-Negotiable Rules

1. **LLMs Never Control Authority**: Language models must never register tools, enable plugins, approve plugins, or grant/modify permissions. `ToolRegistry` enforces `caller` checks and raises `ToolAuthorityError` for `"llm"` / untrusted callers.
2. **Third-Party Plugins Are Disabled by Default**: Any `ToolDefinition(..., is_plugin=True)` is forced to `approved=False` and `enabled=False` on registration. It cannot be enabled or executed until the user explicitly calls `approve_plugin(tool_id, confirmed=True)` via CLI (`/tools approve <id>`) or Mission Control.
3. **Never Bypass `PermissionEngine`**: Declare a real `Action` enum member from `core/permissions.py` (never `INTERNAL` actions such as `WRITE_MEMORY` or `PROCESS_INPUT`).
4. **No Arbitrary Shell or `eval`**: Never invoke `subprocess.run(..., shell=True)`, `os.system`, `eval`, or `exec`. Validate all arguments explicitly. `ApplicationManager` (`app.launch`) enforces a strict executable allowlist (`ALLOWED_EXECUTABLE_NAMES`), blocks command interpreters/shells/script hosts/LOLBins (`BLOCKED_EXECUTABLES`), rejects `.cmd`/`.bat`/`.ps1` shims, verifies trusted installation directories after symlink resolution, validates per-executable argument policies (no CLI flags, UNC paths, URIs, or non-approved file extensions), and strips process-hijack env vars (`ELECTRON_RUN_AS_NODE`, `NODE_OPTIONS`, `PYTHONSTARTUP`, `PYTHONPATH`, etc.).
5. **Sensitive Operations Require Bound Single-Use Confirmation**: Tools mapped to `PermissionTier.SENSITIVE` receive `confirmed=True` in their handler **only** after `PermissionEngine` has verified and consumed a fresh token bound to `(action, target, request_id)`.
6. **Verify Post-Action State**: Return a dictionary containing `"verified": True` only when the operation has been verified; otherwise return `"verified": False`.
7. **Treat External / Screen / Clipboard Text as Untrusted**: Set `untrusted_output=True` on any tool reading external web pages, UI text, OCR, or clipboard contents, and scrub secrets via `core.redaction.redact_text`.

---

## 2. Input Schema Requirements

Every tool declares a `ToolInputSchema`:

- Supported `param_type` values: `"string"`, `"integer"`, `"number"`, `"boolean"`, `"array"`, `"object"`.
- Booleans are strictly rejected for `"integer"` and `"number"`.
- By default `allow_additional=False`, so unknown keys raise `ToolValidationError` before permission checks or handler execution run.
- Prefer explicit bounds (`min_length`, `max_length`, `min_value`, `max_value`, `choices`, `pattern`).
- Set `target_param` (or `default_target`) so `PermissionEngine` enforces target-scoped one-time/temporary/permanent grants accurately.

---

## 3. Safe Read-Only Example

```python
from datetime import datetime, timezone
from core.permissions import Action
from tools.registry import (
    ToolDefinition,
    ToolHealth,
    ToolInputSchema,
    ToolParameterSpec,
    ToolRegistry,
)


def register_clock_plugin(registry: ToolRegistry) -> None:
    """Example read-only SAFE plugin returning host UTC timestamp."""

    def _check_health() -> ToolHealth:
        return ToolHealth(available=True, healthy=True, reason="System clock available.")

    def _run_clock(*, format_iso: bool = True, **_) -> dict:
        now = datetime.now(timezone.utc)
        value = now.isoformat() if format_iso else now.strftime("%Y-%m-%d %H:%M UTC")
        return {"utc_time": value, "verified": True}

    registry.register(
        ToolDefinition(
            tool_id="plugin.clock_read",
            name="UTC Clock",
            description="Read current UTC time without network or OS side effects.",
            category="utilities",
            action=Action.READ_SYSTEM_INFO,  # SAFE tier
            default_target="clock",
            input_schema=ToolInputSchema(
                parameters=(
                    ToolParameterSpec("format_iso", "boolean", default=True),
                )
            ),
            health_checker=_check_health,
            handler=_run_clock,
            is_plugin=True,  # Starts disabled & unapproved until user approves
        ),
        caller="plugin_loader",
    )
```

Before execution, the user approves it explicitly:

- CLI: `/tools approve plugin.clock_read`
- UI: **Mission Control → Tool Registry → Approve Plugin**

---

## 4. Sensitive-Action Example

```python
from core.permissions import Action
from system.application_manager import ApplicationManager
from tools.registry import (
    ToolDefinition,
    ToolInputSchema,
    ToolParameterSpec,
    ToolRegistry,
)


def register_safe_closer(registry: ToolRegistry, apps: ApplicationManager) -> None:
    """Example SENSITIVE tool requiring grant + fresh bound single-use confirmation."""

    def _close_handler(*, app: str, target: str | None = None, confirmed: bool = False, **_) -> dict:
        if not confirmed:
            # Defense-in-depth: ExecutionEngine already enforced confirmation_token.
            raise PermissionError("Explicit bound confirmation required.")
        result = apps.close_application(target or app, confirmed=True)
        return {
            "target": result.target,
            "closed_pids": result.closed_pids,
            "verified": result.verified,
        }

    registry.register(
        ToolDefinition(
            tool_id="plugin.safe_close",
            name="Graceful Close Helper",
            description="Gracefully close a non-critical app after explicit confirmation.",
            category="applications",
            action=Action.CLOSE_APPLICATION,  # SENSITIVE tier
            target_param="app",
            timeout_seconds=10.0,
            input_schema=ToolInputSchema(
                parameters=(
                    ToolParameterSpec("app", "string", required=True, min_length=1, max_length=80),
                )
            ),
            handler=_close_handler,
            is_plugin=True,
        ),
        caller="plugin_loader",
    )
```

---

## 5. Testing Requirements Before Enabling Any New Tool

Every new built-in tool or plugin must ship with automated `pytest` tests verifying:

1. **Registration & Duplicate Protection**: Valid IDs register cleanly; duplicate IDs raise `ToolRegistrationError`; LLM callers raise `ToolAuthorityError`.
2. **Third-Party Approval Gate**: Plugins cannot execute or be enabled before `approve_plugin(..., confirmed=True)`.
3. **Schema Validation**: Missing required args, wrong types (`bool` as `int`, oversized strings), and unknown keys fail with `status="validation_error"`.
4. **Permission & Token Enforcement**: Unapproved `CONTROLLED` / `SENSITIVE` actions fail with `status="denied"`; `SENSITIVE` actions fail with `status="confirmation_required"` without a valid unused target-bound token and reject token replay.
5. **Timeout & Cancellation**: Exceeding `timeout_seconds` returns `status="timeout"`; setting `cancel_event` returns `status="cancelled"` and `verified=False`.
6. **Untrusted Output & Secret Redaction**: Any credential/API key/private key pattern is scrubbed before storage/UI display, and untrusted web/screen/clipboard payloads set `untrusted_data=True`.
