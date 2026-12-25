"""Tiered permission management with one-time, temporary, permanent grants, and bound confirmations."""

from __future__ import annotations

import math
import secrets
import threading
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from enum import Enum, auto
from typing import Any, Dict, List, Optional, Tuple

from core.permission_store import PermissionStore


class PermissionManagementError(RuntimeError):
    """Raised when a permission grant, confirmation, or revocation violates policy."""


class PermissionValidationError(PermissionManagementError):
    """Raised when permission parameters (action, duration, target) are invalid."""


class PermissionTier(str, Enum):
    """Security classification for ULTRON actions."""

    INTERNAL = "INTERNAL"
    SAFE = "SAFE"
    CONTROLLED = "CONTROLLED"
    SENSITIVE = "SENSITIVE"


class GrantType(str, Enum):
    """Lifecycle type for an active permission."""

    DEFAULT_SAFE = "default_safe"
    ONE_TIME = "one_time"
    TEMPORARY = "temporary"
    PERMANENT = "permanent"


class Action(Enum):
    """Enumerates possible actions in ULTRON."""

    # Internal operations - always allowed, not externally executable
    PROCESS_INPUT = auto()
    READ_MEMORY = auto()
    WRITE_MEMORY = auto()
    GENERATE_RESPONSE = auto()

    # SAFE - explicit read/observation operations
    READ_ACTIVE_WINDOW = auto()
    CAPTURE_SCREEN = auto()
    READ_WORKSPACE_FILES = auto()
    READ_SYSTEM_INFO = auto()

    # CONTROLLED - workspace/desktop mutations requiring grant
    EXECUTE_TASK = auto()
    LAUNCH_APPLICATION = auto()
    MOUSE_CONTROL = auto()
    KEYBOARD_CONTROL = auto()
    WRITE_WORKSPACE_FILES = auto()
    COPY_MOVE_FILES = auto()
    CAPTURE_CAMERA = auto()
    WINDOW_CONTROL = auto()
    CLIPBOARD_WRITE = auto()
    BROWSER_AUTOMATION = auto()

    # SENSITIVE - require explicit grant AND fresh bound confirmation per execution
    OVERWRITE_FILE = auto()
    CLOSE_APPLICATION = auto()
    INSTALL_SOFTWARE = auto()
    MODIFY_SYSTEM_SETTINGS = auto()
    FILE_MODIFY = auto()
    SEND_EMAIL = auto()
    MAKE_CALL = auto()
    ACCOUNT_CREATE = auto()
    EXTERNAL_AUTOMATION = auto()
    ANALYZE_IMAGE_CLOUD = auto()
    CLIPBOARD_READ = auto()


@dataclass(frozen=True)
class PermissionGrant:
    """Observable permission entry for status reporting and UI display."""

    action: Action
    tier: PermissionTier
    grant_type: GrantType
    granted_at: str
    expires_at: Optional[str] = None
    target: Optional[str] = None
    is_default: bool = False


@dataclass
class _StoredGrant:
    grant_id: str
    action: Action
    tier: PermissionTier
    grant_type: GrantType
    granted_at: datetime
    expires_at: Optional[datetime]
    target: Optional[str]

    def to_public(self, *, is_default: bool = False) -> PermissionGrant:
        return PermissionGrant(
            action=self.action,
            tier=self.tier,
            grant_type=self.grant_type,
            granted_at=self.granted_at.isoformat(),
            expires_at=self.expires_at.isoformat() if self.expires_at is not None else None,
            target=self.target,
            is_default=is_default,
        )


@dataclass
class _ConfirmationRecord:
    token: str
    action: Action
    target: Optional[str]
    request_id: Optional[str]
    issued_at: datetime
    expires_at: datetime
    used: bool = False


class PermissionEngine:
    """Thread-safe permission checker supporting one-time, temporary, permanent grants, and bound confirmations."""

    _internal_allowed = {
        Action.PROCESS_INPUT,
        Action.READ_MEMORY,
        Action.WRITE_MEMORY,
        Action.GENERATE_RESPONSE,
    }

    _safe_actions = {
        Action.READ_ACTIVE_WINDOW,
        Action.CAPTURE_SCREEN,
        Action.READ_WORKSPACE_FILES,
        Action.READ_SYSTEM_INFO,
    }

    _controlled_actions = {
        Action.EXECUTE_TASK,
        Action.LAUNCH_APPLICATION,
        Action.MOUSE_CONTROL,
        Action.KEYBOARD_CONTROL,
        Action.WRITE_WORKSPACE_FILES,
        Action.COPY_MOVE_FILES,
        Action.CAPTURE_CAMERA,
        Action.WINDOW_CONTROL,
        Action.CLIPBOARD_WRITE,
        Action.BROWSER_AUTOMATION,
    }

    _sensitive_actions = {
        Action.OVERWRITE_FILE,
        Action.CLOSE_APPLICATION,
        Action.INSTALL_SOFTWARE,
        Action.MODIFY_SYSTEM_SETTINGS,
        Action.FILE_MODIFY,
        Action.SEND_EMAIL,
        Action.MAKE_CALL,
        Action.ACCOUNT_CREATE,
        Action.EXTERNAL_AUTOMATION,
        Action.ANALYZE_IMAGE_CLOUD,
        Action.CLIPBOARD_READ,
    }

    _target_scoped_actions = {
        Action.LAUNCH_APPLICATION,
        Action.CLOSE_APPLICATION,
        Action.WRITE_WORKSPACE_FILES,
        Action.OVERWRITE_FILE,
        Action.INSTALL_SOFTWARE,
        Action.FILE_MODIFY,
        Action.SEND_EMAIL,
        Action.MAKE_CALL,
        Action.ACCOUNT_CREATE,
        Action.WINDOW_CONTROL,
        Action.BROWSER_AUTOMATION,
    }

    DEFAULT_TEMPORARY_SECONDS = 3600.0
    MAX_TEMPORARY_SECONDS = 86400.0

    def __init__(self, *, store: Optional[PermissionStore] = None) -> None:
        self._lock = threading.RLock()
        self._store = store
        self._startup_time = datetime.now(timezone.utc)
        self._revoked_safe: set[Action] = set()
        self._user_grants: Dict[Action, List[_StoredGrant]] = {}
        self._confirmations: Dict[str, _ConfirmationRecord] = {}
        if self._store is not None:
            self._load_persisted_grants()

    @property
    def store(self) -> Optional[PermissionStore]:
        return self._store

    @classmethod
    def tier_for(cls, action: Action) -> PermissionTier:
        """Return the :class:`PermissionTier` for *action*."""
        if action in cls._internal_allowed:
            return PermissionTier.INTERNAL
        if action in cls._safe_actions:
            return PermissionTier.SAFE
        if action in cls._sensitive_actions:
            return PermissionTier.SENSITIVE
        return PermissionTier.CONTROLLED

    @classmethod
    def requires_confirmation(cls, action: Action) -> bool:
        """Return ``True`` when *action* requires fresh bound confirmation per execution."""
        return action in cls._sensitive_actions

    # ------------------------------------------------------------------
    # Granting & Revoking
    # ------------------------------------------------------------------
    def grant(
        self,
        action: Action,
        *,
        grant_type: GrantType = GrantType.TEMPORARY,
        duration_seconds: Optional[float] = None,
        target: Optional[str] = None,
        confirmed: bool = False,
    ) -> PermissionGrant:
        """Grant permission for a single specific *action*.

        - ``ONE_TIME``: valid for one matching execution and consumed atomically.
        - ``TEMPORARY``: expires automatically after ``duration_seconds`` (default 3600s).
        - ``PERMANENT``: requires ``confirmed=True``, rejects ``SENSITIVE`` actions,
          and persists across restarts when a :class:`PermissionStore` is configured.
        """
        if not isinstance(action, Action):
            raise PermissionValidationError("action must be an Action enum member.")
        if action in self._internal_allowed:
            raise PermissionValidationError("Internal actions cannot be explicitly granted.")
        if not isinstance(grant_type, GrantType) or grant_type == GrantType.DEFAULT_SAFE:
            raise PermissionValidationError("grant_type must be one_time, temporary, or permanent.")

        clean_target = self._normalize_target(action, target)
        tier = self.tier_for(action)
        now = datetime.now(timezone.utc)
        expires_at: Optional[datetime] = None

        if grant_type == GrantType.ONE_TIME and action in self._target_scoped_actions and clean_target is None:
            self._audit(
                event_type="GRANT_REJECTED",
                action=action,
                grant_type=grant_type,
                target=None,
                outcome="rejected",
                reason=f"Explicit target is required for one-time {action.name} grants.",
            )
            raise PermissionValidationError(
                f"An explicit target is required for one-time {action.name} grants."
            )

        if grant_type == GrantType.PERMANENT:
            if tier == PermissionTier.SENSITIVE:
                self._audit(
                    event_type="GRANT_REJECTED",
                    action=action,
                    grant_type=grant_type,
                    target=clean_target,
                    outcome="rejected",
                    reason="Permanent grants are prohibited for SENSITIVE actions.",
                )
                raise PermissionManagementError("Permanent grants are not allowed for SENSITIVE actions.")
            if not confirmed:
                self._audit(
                    event_type="GRANT_REJECTED",
                    action=action,
                    grant_type=grant_type,
                    target=clean_target,
                    outcome="rejected",
                    reason="Permanent grants require explicit user confirmation.",
                )
                raise PermissionManagementError("Explicit user confirmation is required for permanent grants.")
        elif grant_type == GrantType.TEMPORARY:
            dur = self.DEFAULT_TEMPORARY_SECONDS if duration_seconds is None else self._validate_duration(duration_seconds)
            expires_at = now + timedelta(seconds=dur)
        elif grant_type == GrantType.ONE_TIME:
            if duration_seconds is not None:
                dur = self._validate_duration(duration_seconds)
                expires_at = now + timedelta(seconds=dur)

        stored = _StoredGrant(
            grant_id=secrets.token_hex(8),
            action=action,
            tier=tier,
            grant_type=grant_type,
            granted_at=now,
            expires_at=expires_at,
            target=clean_target,
        )

        with self._lock:
            self._purge_expired_locked(now)
            self._revoked_safe.discard(action)
            existing = self._user_grants.setdefault(action, [])
            if grant_type == GrantType.ONE_TIME:
                existing.append(stored)
            else:
                # Replace any previous non-one-time grant for this action+target.
                kept = [
                    item
                    for item in existing
                    if item.grant_type == GrantType.ONE_TIME or item.target != clean_target
                ]
                kept.append(stored)
                self._user_grants[action] = kept

            if grant_type == GrantType.PERMANENT and self._store is not None:
                self._store.save_permanent_grant(
                    action=action.name,
                    tier=tier.value,
                    grant_type=grant_type.value,
                    granted_at=now.isoformat(),
                    target=clean_target,
                )

            self._audit(
                event_type="GRANT",
                action=action,
                grant_type=grant_type,
                target=clean_target,
                outcome="granted",
                reason=f"Granted {grant_type.value} permission.",
            )
            return stored.to_public(is_default=False)

    def revoke(self, action: Action, *, target: Optional[str] = None) -> bool:
        """Revoke permissions for *action* (optionally scoped to *target*)."""
        if not isinstance(action, Action) or action in self._internal_allowed:
            return False
        clean_target = self._normalize_target(action, target) if target is not None else None

        with self._lock:
            self._purge_expired_locked(datetime.now(timezone.utc))
            changed = False
            grants = self._user_grants.get(action, [])
            if clean_target is None:
                if grants:
                    del self._user_grants[action]
                    changed = True
                if action in self._safe_actions and action not in self._revoked_safe:
                    self._revoked_safe.add(action)
                    changed = True
                if self._store is not None:
                    if self._store.delete_grant(action.name) > 0:
                        changed = True
            else:
                remaining = [
                    g
                    for g in grants
                    if (self._normalize_target(action, g.target) if g.target is not None else None) != clean_target
                ]
                if len(remaining) != len(grants):
                    changed = True
                    if remaining:
                        self._user_grants[action] = remaining
                    else:
                        self._user_grants.pop(action, None)
                    if self._store is not None:
                        # Remove only the revoked target's persisted permanent grant.
                        perm_remaining = [
                            g
                            for g in remaining
                            if g.grant_type == GrantType.PERMANENT
                            and (self._normalize_target(action, g.target) if g.target is not None else None) == clean_target
                        ]
                        if not perm_remaining:
                            self._store.delete_grant(action.name, target=clean_target)

            if changed:
                self._audit(
                    event_type="REVOKE",
                    action=action,
                    grant_type=None,
                    target=clean_target,
                    outcome="revoked",
                    reason="Permission revoked by user.",
                )
            return changed

    def revoke_temporary(self) -> int:
        """Revoke all ``ONE_TIME`` and ``TEMPORARY`` grants across all actions."""
        with self._lock:
            self._purge_expired_locked(datetime.now(timezone.utc))
            removed = 0
            for action in list(self._user_grants.keys()):
                grants = self._user_grants[action]
                kept = [g for g in grants if g.grant_type == GrantType.PERMANENT]
                removed += len(grants) - len(kept)
                if kept:
                    self._user_grants[action] = kept
                else:
                    del self._user_grants[action]
            if removed > 0:
                self._audit(
                    event_type="REVOKE_TEMPORARY",
                    action_name="ALL_TEMPORARY",
                    tier=PermissionTier.CONTROLLED.value,
                    grant_type=GrantType.TEMPORARY,
                    target=None,
                    outcome="revoked",
                    reason=f"Revoked {removed} temporary/one-time grant(s).",
                )
            return removed

    def revoke_all_user_grants(self) -> int:
        """Revoke all user-granted permissions while preserving default ``SAFE`` permissions."""
        with self._lock:
            self._purge_expired_locked(datetime.now(timezone.utc))
            removed = sum(len(items) for items in self._user_grants.values())
            self._user_grants.clear()
            self._revoked_safe.clear()
            if self._store is not None:
                persisted_removed = self._store.clear_all_grants()
                removed = max(removed, persisted_removed)
            self._audit(
                event_type="REVOKE_ALL",
                action_name="ALL_USER_GRANTS",
                tier=PermissionTier.CONTROLLED.value,
                grant_type=None,
                target=None,
                outcome="revoked",
                reason=f"Cleared {removed} user-granted permission(s); default SAFE preserved.",
            )
            return removed

    # ------------------------------------------------------------------
    # Bound Confirmation Management
    # ------------------------------------------------------------------
    def create_confirmation(
        self,
        action: Action,
        *,
        target: Optional[str] = None,
        request_id: Optional[str] = None,
        ttl_seconds: float = 120.0,
    ) -> str:
        """Issue a single-use confirmation token bound to *(action, target, request_id)*."""
        if not isinstance(action, Action) or action in self._internal_allowed:
            raise PermissionValidationError("Confirmation can only be created for executable actions.")
        dur = self._validate_duration(ttl_seconds)
        clean_target = self._normalize_target(action, target) if target is not None else None
        clean_req = request_id.strip() if isinstance(request_id, str) and request_id.strip() else None
        now = datetime.now(timezone.utc)
        token = secrets.token_urlsafe(24)

        record = _ConfirmationRecord(
            token=token,
            action=action,
            target=clean_target,
            request_id=clean_req,
            issued_at=now,
            expires_at=now + timedelta(seconds=dur),
        )
        with self._lock:
            self._purge_expired_confirmations_locked(now)
            self._confirmations[token] = record
            self._audit(
                event_type="CONFIRMATION_ISSUED",
                action=action,
                grant_type=None,
                target=clean_target,
                outcome="issued",
                reason="Single-use bound confirmation issued.",
            )
        return token

    def _consume_confirmation_locked(
        self,
        token: Optional[str],
        action: Action,
        *,
        target: Optional[str],
        request_id: Optional[str],
        now: datetime,
    ) -> Tuple[bool, str]:
        self._purge_expired_confirmations_locked(now)
        if not isinstance(token, str) or not token:
            return False, "Explicit user confirmation token is required."
        record = self._confirmations.get(token)
        if record is None:
            return False, "Confirmation token is invalid or has expired."
        if record.used:
            return False, "Confirmation token has already been used."
        # Always consume on verification attempt to prevent replay/probing.
        record.used = True
        self._confirmations.pop(token, None)
        if record.action != action:
            return False, "Confirmation token does not match the requested action."
        if record.target != target:
            return False, "Confirmation token does not match the requested target."
        if record.request_id is not None and record.request_id != request_id:
            return False, "Confirmation token does not match the execution request."
        return True, "Confirmed."

    # ------------------------------------------------------------------
    # Permission Checking & Atomic Authorization
    # ------------------------------------------------------------------
    def is_allowed(self, action: Action, *, target: Optional[str] = None) -> bool:
        """Return ``True`` if *action* currently has an active permission (non-consuming)."""
        if not isinstance(action, Action):
            return False
        if action in self._internal_allowed:
            return True
        clean_target = self._normalize_target(action, target) if target is not None else None
        with self._lock:
            self._purge_expired_locked(datetime.now(timezone.utc))
            if action in self._safe_actions and action not in self._revoked_safe:
                return True
            return self._find_matching_grant_locked(action, clean_target) is not None

    def authorize_execution(
        self,
        action: Any,
        *,
        target: Optional[str] = None,
        confirmation_token: Optional[str] = None,
        request_id: Optional[str] = None,
    ) -> Tuple[bool, str, str, Optional[GrantType]]:
        """Atomically authorize an execution attempt and consume one-time grants/confirmations.

        Returns ``(authorized, status, reason, grant_type)`` where ``status`` is one of:
        ``"authorized"``, ``"unsupported"``, ``"rejected"``, ``"denied"``, ``"confirmation_required"``.
        """
        if not isinstance(action, Action):
            return False, "unsupported", "Unsupported action.", None
        if action in self._internal_allowed:
            return False, "rejected", "Internal actions cannot be executed directly.", None

        clean_target = self._normalize_target(action, target) if target is not None else None
        clean_req = request_id.strip() if isinstance(request_id, str) and request_id.strip() else None
        now = datetime.now(timezone.utc)

        with self._lock:
            self._purge_expired_locked(now)

            grant_type: Optional[GrantType] = None
            matched_grant: Optional[_StoredGrant] = None

            if action in self._safe_actions and action not in self._revoked_safe:
                grant_type = GrantType.DEFAULT_SAFE
            else:
                matched_grant = self._find_matching_grant_locked(action, clean_target)
                if matched_grant is not None:
                    grant_type = matched_grant.grant_type

            if grant_type is None:
                self._audit(
                    event_type="EXECUTION_DENIED",
                    action=action,
                    grant_type=None,
                    target=clean_target,
                    outcome="denied",
                    reason=f"Permission denied for {action.name}.",
                )
                return False, "denied", f"Permission denied for {action.name}.", None

            if self.requires_confirmation(action):
                ok, reason = self._consume_confirmation_locked(
                    confirmation_token,
                    action,
                    target=clean_target,
                    request_id=clean_req,
                    now=now,
                )
                if not ok:
                    self._audit(
                        event_type="CONFIRMATION_REQUIRED",
                        action=action,
                        grant_type=grant_type,
                        target=clean_target,
                        outcome="confirmation_required",
                        reason=reason,
                    )
                    return False, "confirmation_required", reason, grant_type

            # Consume ONE_TIME grant atomically before returning authorization so it
            # can never be reused concurrently or restored after handler failure/timeout.
            if matched_grant is not None and matched_grant.grant_type == GrantType.ONE_TIME:
                grants = self._user_grants.get(action, [])
                self._user_grants[action] = [g for g in grants if g.grant_id != matched_grant.grant_id]
                if not self._user_grants[action]:
                    del self._user_grants[action]

            self._audit(
                event_type="EXECUTION_AUTHORIZED",
                action=action,
                grant_type=grant_type,
                target=clean_target,
                outcome="authorized",
                reason="Execution authorized.",
            )
            return True, "authorized", "Authorized.", grant_type

    def record_execution_outcome(
        self,
        action: Action,
        *,
        target: Optional[str] = None,
        grant_type: Optional[GrantType] = None,
        outcome: str,
        reason: str = "",
    ) -> None:
        """Record final handler outcome in the audit log (without secret content)."""
        clean_target = self._normalize_target(action, target) if target is not None else None
        self._audit(
            event_type="EXECUTION_RESULT",
            action=action,
            grant_type=grant_type,
            target=clean_target,
            outcome=outcome,
            reason=reason,
        )

    # ------------------------------------------------------------------
    # Visibility & Audit Access
    # ------------------------------------------------------------------
    def list_permissions(self) -> Dict[str, List[str]]:
        """Summarize currently permitted action names grouped by tier."""
        summary: Dict[str, List[str]] = {
            PermissionTier.SAFE.value: [],
            PermissionTier.CONTROLLED.value: [],
            PermissionTier.SENSITIVE.value: [],
        }
        details = self.list_permission_details()
        seen: set[Action] = set()
        for entry in details:
            if entry.action not in seen and entry.tier != PermissionTier.INTERNAL:
                seen.add(entry.action)
                summary[entry.tier.value].append(entry.action.name)
        for tier_list in summary.values():
            tier_list.sort()
        return summary

    def list_permission_details(self) -> List[PermissionGrant]:
        """Return detailed active permission grants (including tier, grant_type, expiry, and origin)."""
        with self._lock:
            self._purge_expired_locked(datetime.now(timezone.utc))
            entries: List[PermissionGrant] = []
            for action in sorted(self._safe_actions, key=lambda item: item.name):
                if action not in self._revoked_safe:
                    entries.append(
                        PermissionGrant(
                            action=action,
                            tier=PermissionTier.SAFE,
                            grant_type=GrantType.DEFAULT_SAFE,
                            granted_at=self._startup_time.isoformat(),
                            expires_at=None,
                            target=None,
                            is_default=True,
                        )
                    )
            for action in sorted(self._user_grants.keys(), key=lambda item: item.name):
                for item in self._user_grants[action]:
                    entries.append(item.to_public(is_default=False))
            return entries

    def get_audit_log(self, *, limit: int = 50) -> List[Dict[str, Any]]:
        """Return recent persistent permission audit events if a store is attached."""
        if self._store is None:
            return []
        return self._store.list_audit_events(limit=limit)

    def close(self) -> None:
        """Close the attached permission store if present."""
        if self._store is not None:
            self._store.close()

    # ------------------------------------------------------------------
    # Internal Helpers
    # ------------------------------------------------------------------
    def _find_matching_grant_locked(self, action: Action, target: Optional[str]) -> Optional[_StoredGrant]:
        grants = self._user_grants.get(action, [])
        # Prefer exact target match (supports ONE_TIME target binding).
        for item in grants:
            # Never honor malformed targetless ONE_TIME grants on target-scoped actions.
            if (
                item.grant_type == GrantType.ONE_TIME
                and action in self._target_scoped_actions
                and item.target is None
            ):
                continue
            item_target = self._normalize_target(action, item.target) if item.target is not None else None
            if item_target == target:
                return item
        # TEMPORARY and PERMANENT grants with target=None cover the action unless target-scoped.
        for item in grants:
            if item.grant_type != GrantType.ONE_TIME and item.target is None:
                return item
        return None

    def _purge_expired_locked(self, now: datetime) -> None:
        for action in list(self._user_grants.keys()):
            active: List[_StoredGrant] = []
            for item in self._user_grants[action]:
                if item.expires_at is not None and now >= item.expires_at:
                    self._audit(
                        event_type="EXPIRED",
                        action=item.action,
                        grant_type=item.grant_type,
                        target=item.target,
                        outcome="expired",
                        reason=f"{item.grant_type.value} grant expired.",
                    )
                else:
                    active.append(item)
            if active:
                self._user_grants[action] = active
            else:
                del self._user_grants[action]

    def _purge_expired_confirmations_locked(self, now: datetime) -> None:
        for token in list(self._confirmations.keys()):
            rec = self._confirmations[token]
            if rec.used or now >= rec.expires_at:
                del self._confirmations[token]

    def _load_persisted_grants(self) -> None:
        if self._store is None:
            return
        rows = self._store.load_permanent_grants()
        for row in rows:
            try:
                action = Action[str(row["action"])]
            except KeyError:
                continue
            if action in self._internal_allowed:
                continue
            tier = self.tier_for(action)
            # Never honor persisted permanent grants for SENSITIVE actions.
            if tier == PermissionTier.SENSITIVE or row.get("grant_type") != GrantType.PERMANENT.value:
                self._store.delete_grant(action.name)
                continue
            try:
                granted_at = datetime.fromisoformat(str(row["granted_at"]))
            except ValueError:
                granted_at = self._startup_time
            clean_target = row.get("target")
            if clean_target is not None:
                try:
                    clean_target = self._normalize_target(action, str(clean_target))
                except PermissionValidationError:
                    continue
            self._user_grants.setdefault(action, []).append(
                _StoredGrant(
                    grant_id=secrets.token_hex(8),
                    action=action,
                    tier=tier,
                    grant_type=GrantType.PERMANENT,
                    granted_at=granted_at,
                    expires_at=None,
                    target=clean_target,
                )
            )

    def _audit(
        self,
        *,
        event_type: str,
        outcome: str,
        reason: str,
        action: Optional[Action] = None,
        action_name: Optional[str] = None,
        tier: Optional[str] = None,
        grant_type: Optional[GrantType] = None,
        target: Optional[str] = None,
    ) -> None:
        if self._store is None:
            return
        resolved_name = action.name if action is not None else (action_name or "UNKNOWN")
        resolved_tier = self.tier_for(action).value if action is not None else (tier or "CONTROLLED")
        self._store.record_audit(
            event_type=event_type,
            action=resolved_name,
            tier=resolved_tier,
            grant_type=grant_type.value if grant_type is not None else None,
            target=target,
            outcome=outcome,
            reason=reason,
        )

    @staticmethod
    def _validate_duration(duration_seconds: float) -> float:
        if (
            isinstance(duration_seconds, bool)
            or not isinstance(duration_seconds, (int, float))
            or not math.isfinite(float(duration_seconds))
            or float(duration_seconds) <= 0
            or float(duration_seconds) > PermissionEngine.MAX_TEMPORARY_SECONDS
        ):
            raise PermissionValidationError(
                f"duration_seconds must be > 0 and <= {int(PermissionEngine.MAX_TEMPORARY_SECONDS)}."
            )
        return float(duration_seconds)

    @classmethod
    def _normalize_target(cls, action: Action, target: Optional[str]) -> Optional[str]:
        cleaned = cls._validate_optional_target(target)
        if cleaned is None:
            return None
        if action == Action.LAUNCH_APPLICATION:
            return cleaned.lower()
        return cleaned

    @staticmethod
    def _validate_optional_target(target: Optional[str]) -> Optional[str]:
        if target is None:
            return None
        if not isinstance(target, str) or not target.strip():
            raise PermissionValidationError("target must be a non-empty string when provided.")
        cleaned = target.strip()
        if cleaned.lower() in {"*", "all"}:
            raise PermissionValidationError("Wildcard targets are not permitted.")
        return cleaned
