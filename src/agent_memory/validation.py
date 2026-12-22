"""Pure input validation shared by every entry point (DRY)."""

from __future__ import annotations

from typing import Optional

KINDS = ("episodic", "semantic", "procedural")


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def check_limit(limit: int) -> None:
    require(isinstance(limit, int) and limit >= 0,
            "limit must be a non-negative integer")


def check_kind(kind: Optional[str]) -> None:
    require(kind is None or kind in KINDS,
            f"kind must be one of {KINDS}, got {kind!r}")
