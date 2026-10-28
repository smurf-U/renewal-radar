"""All stored times are UTC ISO-8601 strings with a Z suffix, so they compare correctly as text in SQL."""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone

UTC = timezone.utc
FMT = "%Y-%m-%dT%H:%M:%SZ"


def iso(dt: datetime) -> str:
    if dt.tzinfo is None:
        raise ValueError("naive datetime")
    return dt.astimezone(UTC).strftime(FMT)


def parse_iso(s: str) -> datetime:
    return datetime.strptime(s, FMT).replace(tzinfo=UTC)


def day_start(d: date) -> str:
    return f"{d.isoformat()}T00:00:00Z"


def from_epoch(seconds: float) -> str:
    return iso(datetime.fromtimestamp(seconds, UTC))


def shift(s: str, **delta: float) -> str:
    return iso(parse_iso(s) + timedelta(**delta))


def now() -> str:
    return iso(datetime.now(UTC))
