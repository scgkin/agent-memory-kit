"""Secret guard: high-confidence credential shapes only.

Design (design review): default reject, never echo the suspected secret,
mere words like "token"/"password" never trigger, placeholders excluded,
UUIDs and pure hex hashes excluded. Pattern detection cannot guarantee
no secret is ever stored; it lowers accidental persistence risk.
"""
from __future__ import annotations

import re

_PLACEHOLDER = re.compile(
    r"(your[_-]?|example|changeme|placeholder|xxxx|demo|test[_-]?key|"
    r"<[^>]+>|\$\{[^}]+\})", re.I)

_RULES = [
    ("private-key", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
    ("api-key-prefix", re.compile(
        r"\b(sk-(?:proj-)?[A-Za-z0-9_-]{20,}|ghp_[A-Za-z0-9]{20,}|"
        r"github_pat_[A-Za-z0-9_]{20,}|AKIA[0-9A-Z]{16}|"
        r"xox[baprs]-[A-Za-z0-9-]{10,}|AIza[A-Za-z0-9_-]{30,})\b")),
    ("jwt", re.compile(
        r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{5,}\b")),
    ("bearer", re.compile(r"\bBearer\s+[A-Za-z0-9._~+/=-]{16,}", re.I)),
    ("connection-string", re.compile(
        r"\b[a-z][a-z0-9+.-]*://[^\s:/@]+:[^\s/@]{4,}@[^\s/]+", re.I)),
    ("url-token", re.compile(
        r"[?&](token|api[_-]?key|secret|sig|password)=[A-Za-z0-9._~+/=-]{12,}",
        re.I)),
    ("credential-assignment", re.compile(
        r"\b(api[_-]?key|secret|token|password|passwd|密码|密钥)\s*[:=]\s*"
        r"['\"]?(?P<v>[^\s'\"]{12,})", re.I)),
]


class SecretDetected(ValueError):
    """Raised when content looks like a credential. Never echoes it."""

    def __init__(self, category: str):
        self.category = category
        super().__init__(
            f"refused to store: content matches credential pattern "
            f"({category}). Remove the secret and retry, or construct "
            f"AgentMemory(secret_guard='redact'|'off') explicitly.")


def _is_placeholder(value: str) -> bool:
    return bool(_PLACEHOLDER.search(value))


def _looks_like_hash(value: str) -> bool:
    return bool(re.fullmatch(r"[0-9a-fA-F]{32,64}", value)
                or re.fullmatch(
                    r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-"
                    r"[0-9a-fA-F]{4}-[0-9a-fA-F]{12}", value))


def find_secret(content: str) -> str | None:
    """Return the category of the first high-confidence match, else None."""
    for category, pattern in _RULES:
        for m in pattern.finditer(content):
            value = m.groupdict().get("v") or m.group(0)
            if _is_placeholder(value):
                continue
            # Hash/UUID shape only excuses context-free matches; in a
            # credential field/URL/Bearer slot a hex string IS the secret.
            if category not in ("credential-assignment", "url-token",
                                "bearer") and _looks_like_hash(value):
                continue
            return category
    return None


def redact_secrets(content: str) -> str:
    out = content
    for category, pattern in _RULES:
        def _sub(m, category=category):
            value = m.groupdict().get("v") or m.group(0)
            if _is_placeholder(value):
                return m.group(0)
            if category not in ("credential-assignment", "url-token",
                                "bearer") and _looks_like_hash(value):
                return m.group(0)
            return f"[REDACTED:{category}]"
        out = pattern.sub(_sub, out)
    return out
