from __future__ import annotations

from datetime import date, datetime, timedelta


def recording_dates(start: datetime, duration_s: float | None) -> tuple[date, ...]:
    if duration_s is None or duration_s <= 0:
        return (start.date(),)

    end = start + timedelta(seconds=duration_s)
    if end <= start:
        return (start.date(),)
    last_day = (end - timedelta(microseconds=1)).date()
    days = []
    current = start.date()
    while current <= last_day:
        days.append(current)
        current += timedelta(days=1)
    return tuple(days)
