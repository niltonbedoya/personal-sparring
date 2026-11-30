"""Local-time helpers for reminders and the weekly digest.

Dates are rendered in Spanish from fixed tables, never from the OS locale. Stored values
are always aware UTC; the user's timezone is only used to read and render wall times.
"""

from __future__ import annotations

from datetime import UTC, date, datetime
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

WEEKDAYS = ("lunes", "martes", "miércoles", "jueves", "viernes", "sábado", "domingo")
MONTHS = (
    "enero",
    "febrero",
    "marzo",
    "abril",
    "mayo",
    "junio",
    "julio",
    "agosto",
    "septiembre",
    "octubre",
    "noviembre",
    "diciembre",
)


def zone_or(name: str, fallback: ZoneInfo) -> ZoneInfo:
    """The user's zone, or `fallback` when the stored name is not a valid IANA zone."""
    try:
        return ZoneInfo(name)
    except (ZoneInfoNotFoundError, ValueError):
        return fallback


def to_utc(local: datetime, zone: ZoneInfo) -> datetime:
    """Interpret a naive wall time in `zone` and return it as aware UTC.

    `fold=0` makes both DST edge cases deterministic: an ambiguous wall time (it happens
    twice when clocks go back) is the first occurrence, and a nonexistent one (skipped
    when clocks go forward) moves forward by the size of the gap.
    """
    return local.replace(tzinfo=zone, fold=0).astimezone(UTC)


def local_today(now: datetime, zone: ZoneInfo) -> date:
    return now.astimezone(zone).date()


def format_local_date(
    value: date, *, now: datetime | None = None, zone: ZoneInfo | None = None
) -> str:
    """ "domingo 6 de diciembre"; the year is added when it differs from `now`'s year."""
    text = f"{WEEKDAYS[value.weekday()]} {value.day} de {MONTHS[value.month - 1]}"
    if now is not None:
        current_year = now.astimezone(zone).year if zone is not None else now.year
        if value.year != current_year:
            text += f" de {value.year}"
    return text


def format_local(value: datetime, zone: ZoneInfo, *, now: datetime | None = None) -> str:
    """ "domingo 6 de diciembre a las 18:00" for an aware datetime, in `zone`."""
    local = value.astimezone(zone)
    return f"{format_local_date(local.date(), now=now, zone=zone)} a las {local:%H:%M}"


def iso_week_key(now: datetime, zone: ZoneInfo) -> str:
    """ISO week of `now` in `zone`, e.g. "2026-W53" (the ISO year can differ from the
    calendar year around New Year)."""
    year, week, _ = now.astimezone(zone).isocalendar()
    return f"{year}-W{week:02d}"
