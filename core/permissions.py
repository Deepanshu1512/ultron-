from enum import Enum, auto

class Action(Enum):
    """Enumerates possible actions in ULTRON.

    Internal operations are automatically allowed. Privileged operations require
    explicit grants. Unknown actions are denied by default.
    """

    # Internal operations – always allowed
    PROCESS_INPUT = auto()
    READ_MEMORY = auto()
    WRITE_MEMORY = auto()
    GENERATE_RESPONSE = auto()

    # Privileged operations – require explicit grant
    EXECUTE_TASK = auto()
    FILE_MODIFY = auto()
    SEND_EMAIL = auto()
    MAKE_CALL = auto()
    ACCOUNT_CREATE = auto()
    EXTERNAL_AUTOMATION = auto()

class PermissionEngine:
    """Permission checker with a default‑deny policy.

    Internal actions are automatically permitted. Privileged actions are stored
    in the ``_allowed`` set when granted. Revoking removes them immediately.
    """

    # Set of actions that are always permitted (internal operations)
    _internal_allowed = {
        Action.PROCESS_INPUT,
        Action.READ_MEMORY,
        Action.WRITE_MEMORY,
        Action.GENERATE_RESPONSE,
    }

    def __init__(self) -> None:
        # Explicitly granted privileged actions
        self._allowed: set[Action] = set()

    def grant(self, action: Action) -> None:
        """Grant permission for a privileged *action*.

        Internal actions are already allowed and are not stored.
        """
        if action not in self._internal_allowed:
            self._allowed.add(action)

    def revoke(self, action: Action) -> None:
        """Revoke permission for a privileged *action*.

        Removing an internal action has no effect because it is never stored.
        """
        self._allowed.discard(action)

    def is_allowed(self, action: Action) -> bool:
        """Return ``True`` if *action* is permitted.

        Internal actions are always permitted. Privileged actions are permitted
        only when explicitly granted. Unknown actions (not in ``Action``) are
        denied.
        """
        # Internal operations are automatically permitted
        if action in self._internal_allowed:
            return True
        # Privileged actions require explicit grant
        return action in self._allowed
