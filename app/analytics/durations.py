from __future__ import annotations

from datetime import datetime

from sqlalchemy import and_, case, func


def duration_greater_than_sql(duration, threshold_s: float, dialect: str):
    # Keep exact whole-second durations below the strict threshold despite SQLite rounding.
    epsilon = 0.00005 if dialect == "sqlite" else 0.0
    return duration > threshold_s + epsilon


def activity_duration_s(start: datetime | None, end: datetime | None,
                        detection_time: datetime | None, stored_s: float | None) -> float | None:
    """Return duration using CCTV timestamps, falling back only to a positive stored duration."""
    if start is not None:
        for endpoint in (end, detection_time):
            if endpoint is not None and endpoint >= start:
                elapsed = (endpoint - start).total_seconds()
                if elapsed > 0:
                    return elapsed
    return float(stored_s) if stored_s is not None and stored_s > 0 else None


def activity_duration_sql(start, end, detection_time, stored_s, dialect: str):
    def elapsed_seconds(endpoint):
        if dialect == "postgresql":
            return func.extract("epoch", endpoint - start)
        return (func.julianday(endpoint) - func.julianday(start)) * 86400

    return case(
        (and_(start.isnot(None), end > start), elapsed_seconds(end)),
        (and_(start.isnot(None), detection_time > start), elapsed_seconds(detection_time)),
        else_=stored_s,
    )
