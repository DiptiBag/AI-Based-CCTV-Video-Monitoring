"""Seat zones: calibrated polygons (preferred) or an adaptive 'home position' learned per employee."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

import numpy as np


def point_in_poly(x: float, y: float, poly: list[list[float]]) -> bool:
    inside = False
    n = len(poly)
    j = n - 1
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[j]
        if (yi > y) != (yj > y) and x < (xj - xi) * (y - yi) / ((yj - yi) or 1e-12) + xi:
            inside = not inside
        j = i
    return inside


def poly_bbox(poly: list[list[float]], w: int, h: int) -> tuple[int, int, int, int]:
    xs = [p[0] * w for p in poly]
    ys = [p[1] * h for p in poly]
    return int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))


def anchor_of(box: tuple[float, float, float, float]) -> tuple[float, float]:
    """Body anchor used for seat tests: horizontal centre, 60% down the box (roughly the lap / chair)."""
    x1, y1, x2, y2 = box
    return (x1 + x2) / 2.0, y1 + 0.6 * (y2 - y1)


@dataclass
class AdaptiveHome:
    x: float = 0.0
    y: float = 0.0
    width: float = 0.0
    seated_samples: int = 0

    def update(self, ax: float, ay: float, bw: float) -> None:
        a = 0.05 if self.seated_samples > 20 else 0.3
        self.x = ax if self.seated_samples == 0 else (1 - a) * self.x + a * ax
        self.y = ay if self.seated_samples == 0 else (1 - a) * self.y + a * ay
        self.width = bw if self.seated_samples == 0 else (1 - a) * self.width + a * bw
        self.seated_samples += 1

    def contains(self, ax: float, ay: float) -> bool:
        r = max(self.width * 0.9, 20.0)
        return math.hypot(ax - self.x, ay - self.y) <= r


class SeatModel:
    """Per-camera seat knowledge. Polygons are normalised (0..1) so they survive resolution changes."""

    def __init__(self, polygons: dict[str, list[list[float]]], adaptive_establish_samples: int = 240):
        self.polygons = polygons
        self.adaptive: dict[str, AdaptiveHome] = {}
        self.establish = adaptive_establish_samples

    def seats_containing(self, ax: float, ay: float, w: int, h: int) -> list[str]:
        nx, ny = ax / w, ay / h
        return [e for e, poly in self.polygons.items() if point_in_poly(nx, ny, poly)]

    def in_seat(self, emp: str, ax: float, ay: float, w: int, h: int, seated: bool, box_w: float) -> bool:
        poly = self.polygons.get(emp)
        if poly:
            return point_in_poly(ax / w, ay / h, poly)
        home = self.adaptive.setdefault(emp, AdaptiveHome())
        if seated and (home.seated_samples < self.establish or home.contains(ax, ay)):
            home.update(ax, ay, box_w)
            return True
        return home.seated_samples >= 1 and home.contains(ax, ay)

    def expected(self) -> set[str]:
        """Employees whose absence from their seat can be judged on this camera."""
        e = set(self.polygons)
        e |= {k for k, v in self.adaptive.items() if v.seated_samples >= self.establish}
        return e
