"""Time helpers. Every datetime in the system is timezone-aware UTC.

SQLModel >= 0.0.50 stores aware datetimes and returns them in UTC, so no naive
values are ever persisted.
"""

from __future__ import annotations

from datetime import UTC, datetime


def utcnow() -> datetime:
    return datetime.now(UTC)


def ensure_utc(value: datetime) -> datetime:
    """Normalize an aware datetime to UTC. Naive input is ambiguous and rejected."""
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("naive datetimes are ambiguous; pass a timezone-aware value")
    return value.astimezone(UTC)
