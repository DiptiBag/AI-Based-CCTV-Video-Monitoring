"""Evidence rendering: red bounding box + labels on a COPY of the CCTV frame (the original is stored untouched)."""
from __future__ import annotations

import unicodedata
from datetime import datetime

import cv2
import numpy as np

RED = (0, 0, 255)


def _ascii(s: str) -> str:
    return unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode() or "?"


def fmt_duration(sec: float) -> str:
    sec = int(round(sec))
    h, r = divmod(sec, 3600)
    m, s = divmod(r, 60)
    return f"{h}h {m:02d}m {s:02d}s" if h else f"{m}m {s:02d}s"


def draw_evidence(frame: np.ndarray, box: tuple[float, float, float, float] | None, lines: list[str],
                  caption: str | None = None,
                  extra_boxes: list[tuple[tuple[float, float, float, float], list[str]]] | None = None) -> np.ndarray:
    """Red box around the employee (or the vacant seat), label lines above it, timestamp banner at the bottom."""
    img = frame.copy()
    H, W = img.shape[:2]
    # Fit labels to both large full frames and tight person crops (small distant walkers).
    scale = max(0.35, min(1.15, min(W / 640.0, H / 480.0)))
    th = max(2, int(round(3 * scale)))
    fs = 0.45 * scale
    labeled_boxes = ([(box, lines)] if box is not None else []) + (extra_boxes or [])
    for current_box, current_lines in labeled_boxes:
        current_lines = [_ascii(l) for l in current_lines if l]
        x1, y1, x2, y2 = [int(v) for v in current_box]
        cv2.rectangle(img, (x1, y1), (x2, y2), RED, th)
        # Shrink font until the label block fits inside the available frame.
        local_fs = fs
        for _ in range(8):
            sizes = [cv2.getTextSize(l, cv2.FONT_HERSHEY_SIMPLEX, local_fs, 1)[0] for l in current_lines]
            lh = int(max((s[1] for s in sizes), default=10) + 6)
            total_h = lh * len(current_lines)
            tw = max((s[0] for s in sizes), default=0) + 10
            if tw <= max(24, W - 4) and total_h <= max(24, H - 4):
                break
            local_fs *= 0.85
        sizes = [cv2.getTextSize(l, cv2.FONT_HERSHEY_SIMPLEX, local_fs, 1)[0] for l in current_lines]
        lh = int(max((s[1] for s in sizes), default=10) + 6)
        total_h = lh * len(current_lines)
        tw = max((s[0] for s in sizes), default=0) + 10
        top = y1 - total_h
        if top < 0:
            top = min(max(0, H - total_h), max(0, y2))
        left = min(max(0, x1), max(0, W - tw))
        cv2.rectangle(img, (left, top), (left + tw, top + total_h), RED, -1)
        for i, l in enumerate(current_lines):
            cv2.putText(img, l, (left + 5, top + (i + 1) * lh - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, local_fs, (255, 255, 255), 1, cv2.LINE_AA)
    if caption:
        bh = int(28 * max(0.8, scale))
        cv2.rectangle(img, (0, H - bh), (W, H), (0, 0, 0), -1)
        cv2.putText(img, _ascii(caption), (8, H - bh // 3), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def evidence_lines(emp_id: str | None, name: str | None, activity: str, start: datetime | str, duration_s: float,
                   identity_note: str = "") -> list[str]:
    if emp_id and name:
        who = f"{emp_id} | {name}"
    elif emp_id:
        who = str(emp_id)
    elif name:
        who = str(name)
    else:
        who = "UNIDENTIFIED"
    if identity_note:
        who += f" ({identity_note})"
    start_text = start if isinstance(start, str) else f"{start:%d-%b-%Y %H:%M:%S}"
    return [who, activity, f"{start_text}  |  {duration_s:.2f}s ({fmt_duration(duration_s)})"]
