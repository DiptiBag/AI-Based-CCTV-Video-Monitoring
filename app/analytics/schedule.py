"""Working-hours / lunch / break-session logic (pure functions, no I/O)."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from typing import Optional

from ..config import settings


@dataclass
class WorkSchedule:
    work_start: time = settings.work_start
    work_end: time = settings.work_end
    lunch_start: time = settings.lunch_start
    lunch_end: time = settings.lunch_end
    allowance_s: float = settings.break_allowance_min * 60.0

    @classmethod
    def from_settings(cls) -> "WorkSchedule":
        return cls(settings.work_start, settings.work_end, settings.lunch_start, settings.lunch_end,
                   settings.break_allowance_min * 60.0)

    def _at(self, d: date, t: time) -> datetime:
        return datetime.combine(d, t)

    def sessions(self, d: date) -> dict[str, tuple[datetime, datetime]]:
        return {
            "morning": (self._at(d, self.work_start), self._at(d, self.lunch_start)),
            "afternoon": (self._at(d, self.lunch_end), self._at(d, self.work_end)),
        }

    def session_of(self, ts: datetime) -> Optional[str]:
        """'morning' 09:30-13:30, 'afternoon' 14:00-18:30, None for lunch / outside working hours."""
        for name, (a, b) in self.sessions(ts.date()).items():
            if a <= ts < b:
                return name
        return None

    def is_active_time(self, ts: datetime) -> bool:
        return self.session_of(ts) is not None

    def is_lunch(self, ts: datetime) -> bool:
        """True during the configured lunch window (default 13:30–14:00), half-open [start, end)."""
        start = self._at(ts.date(), self.lunch_start)
        end = self._at(ts.date(), self.lunch_end)
        return start <= ts < end

    def next_active_after(self, ts: datetime) -> Optional[datetime]:
        """If ts is inside lunch / before work, the next moment monitoring resumes; None if after work."""
        if self.is_active_time(ts):
            return ts
        s = self.sessions(ts.date())
        for name in ("morning", "afternoon"):
            if ts < s[name][0]:
                return s[name][0]
        return None

    def next_after_lunch(self, ts: datetime) -> Optional[datetime]:
        """Resume instant after lunch when ts is inside lunch; otherwise ts itself."""
        if not self.is_lunch(ts):
            return ts
        return self._at(ts.date(), self.lunch_end)

    def clip(self, start: datetime, end: datetime) -> list[tuple[str, datetime, datetime]]:
        """Split [start,end] into per-session pieces, dropping lunch and non-working time."""
        out = []
        d = start.date()
        while d <= end.date():
            for name, (a, b) in self.sessions(d).items():
                s, e = max(start, a), min(end, b)
                if e > s:
                    out.append((name, s, e))
            d += timedelta(days=1)
        return out

    def lunch_seconds(self, start: datetime, end: datetime) -> float:
        """Seconds of [start, end] that fall inside the lunch window."""
        if end <= start:
            return 0.0
        total = 0.0
        d = start.date()
        while d <= end.date():
            lunch_a, lunch_b = self._at(d, self.lunch_start), self._at(d, self.lunch_end)
            s, e = max(start, lunch_a), min(end, lunch_b)
            if e > s:
                total += (e - s).total_seconds()
            d += timedelta(days=1)
        return total

    def eligible_seconds(self, start: datetime, end: datetime, *, lunch_only: bool = False) -> float:
        """Seconds that count toward behaviour duration.

        lunch_only=True (standing-interaction jobs): drop only 13:30–14:00.
        lunch_only=False: drop lunch and all non-working hours.
        """
        if end <= start:
            return 0.0
        wall = (end - start).total_seconds()
        if lunch_only:
            return max(0.0, wall - self.lunch_seconds(start, end))
        return sum((piece_end - piece_start).total_seconds()
                   for _, piece_start, piece_end in self.clip(start, end))

    def gap_is_inactive(self, start: datetime, end: datetime, tol_s: float = 2.0,
                        *, lunch_only: bool = False) -> bool:
        """True when [start, end] is almost entirely excluded schedule time."""
        if end <= start:
            return False
        wall = (end - start).total_seconds()
        if lunch_only:
            return wall > 0 and self.lunch_seconds(start, end) >= wall - max(0.0, tol_s)
        return wall > 0 and self.eligible_seconds(start, end) <= max(0.0, tol_s)
