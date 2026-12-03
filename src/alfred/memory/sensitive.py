"""Refuses to store secrets. Pattern-based and deliberately conservative: a false positive is
a refusal the user can rephrase; a false negative would put a credential in memory."""
from __future__ import annotations

import re

_PATTERNS: list[tuple[str, re.Pattern]] = [
    ("a password", re.compile(r"\b(password|passwd|passphrase|pwd)\b", re.I)),
    ("an API key or token", re.compile(r"\b(api[_ -]?key|access[_ -]?token|secret[_ -]?key|auth[_ -]?token|bearer)\b", re.I)),
    ("a private key", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
    ("a PIN, OTP or CVV", re.compile(r"\b(pin|otp|cvv|cvc|one[- ]time code)\b", re.I)),
    ("a card number", re.compile(r"\b(?:\d[ -]?){13,19}\b")),
    ("a bank account number", re.compile(r"\b(iban|account number|routing number)\b", re.I)),
    ("a long random string", re.compile(r"\b(?=[A-Za-z0-9_\-]*\d)(?=[A-Za-z0-9_\-]*[A-Za-z])[A-Za-z0-9_\-]{24,}\b")),
]


def sensitive_reason(text: str) -> str | None:
    """Return a description of the kind of secret found, or None if the text looks safe."""
    for label, pattern in _PATTERNS:
        if pattern.search(text):
            return label
    return None
