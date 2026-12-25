"""Centralized secret, credential, OTP, and PII detection/redaction utilities.

Used across logging, audit storage, memory validation, and future outbound
cloud provider requests so sensitive values are scrubbed consistently.
"""

from __future__ import annotations

import re
from typing import Any, Mapping, Pattern, Tuple

# Ordered patterns matching high-confidence secrets and credentials.
SENSITIVE_PATTERNS: Tuple[Pattern[str], ...] = (
    re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?(?:-----END [A-Z0-9 ]*PRIVATE KEY-----|$)"),
    re.compile(r"\bsk-(?:or-v1-|proj-)?[A-Za-z0-9_-]{16,}\b"),
    re.compile(r"\b(?:nvapi|gsk|xai)-[A-Za-z0-9_-]{16,}\b"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\bAIza[0-9A-Za-z_-]{20,}\b"),
    re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._\-]{16,}\b"),
    re.compile(
        r"(?i)\b(?:password|passcode|pin\s*code|api[_ -]?key|secret[_ -]?key|access[_ -]?token|auth[_ -]?token|client[_ -]?secret)\s*[:=]\s*\S+"
    ),
    re.compile(r"(?i)\b(?:my\s+)?password\s+is\s+\S+"),
    re.compile(r"(?i)\b(?:otp|one[- ]time[- ](?:password|code)|verification\s+code|2fa\s+code)\s*(?:is|[:=])\s*\d{4,8}\b"),
    re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
)

# Candidate payment card digit sequences (13-19 digits, optional spaces/dashes).
_CARD_CANDIDATE_RE = re.compile(r"(?<!\d)(?:\d[ -]?){12,18}\d(?!\d)")

REDACTED_PLACEHOLDER = "[REDACTED]"


def _luhn_check(digits: str) -> bool:
    """Return True if *digits* passes the Luhn payment-card checksum."""
    if not (13 <= len(digits) <= 19) or not digits.isdigit():
        return False
    total = 0
    reverse_digits = digits[::-1]
    for idx, ch in enumerate(reverse_digits):
        num = ord(ch) - ord("0")
        if idx % 2 == 1:
            num *= 2
            if num > 9:
                num -= 9
        total += num
    return total % 10 == 0


def _looks_like_card_number(text: str) -> bool:
    for match in _CARD_CANDIDATE_RE.finditer(text):
        digits = "".join(ch for ch in match.group(0) if ch.isdigit())
        if _luhn_check(digits):
            return True
    return False


def _redact_card_numbers(text: str) -> str:
    def _replace(match: re.Match[str]) -> str:
        raw = match.group(0)
        digits = "".join(ch for ch in raw if ch.isdigit())
        if _luhn_check(digits):
            return f"{REDACTED_PLACEHOLDER}"
        return raw

    return _CARD_CANDIDATE_RE.sub(_replace, text)


def contains_sensitive_data(text: str, *, include_cards: bool = True) -> bool:
    """Return ``True`` when *text* matches any secret, credential, OTP, SSN, or card pattern."""
    if not isinstance(text, str) or not text:
        return False
    if any(pattern.search(text) for pattern in SENSITIVE_PATTERNS):
        return True
    if include_cards and _looks_like_card_number(text):
        return True
    return False


def redact_text(text: str, *, replacement: str = REDACTED_PLACEHOLDER) -> str:
    """Scrub detected secrets, tokens, OTPs, SSNs, and Luhn-valid card numbers from *text*."""
    if not isinstance(text, str) or not text:
        return text
    scrubbed = text
    for pattern in SENSITIVE_PATTERNS:
        scrubbed = pattern.sub(replacement, scrubbed)
    scrubbed = _redact_card_numbers(scrubbed)
    return scrubbed


def redact_value(value: Any, *, replacement: str = REDACTED_PLACEHOLDER) -> Any:
    """Recursively redact string values inside dicts, lists, and tuples."""
    if isinstance(value, str):
        return redact_text(value, replacement=replacement)
    if isinstance(value, Mapping):
        return {k: redact_value(v, replacement=replacement) for k, v in value.items()}
    if isinstance(value, list):
        return [redact_value(item, replacement=replacement) for item in value]
    if isinstance(value, tuple):
        return tuple(redact_value(item, replacement=replacement) for item in value)
    return value
