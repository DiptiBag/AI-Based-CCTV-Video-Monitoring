"""Write timestamp-spaced annotated samples as a streaming, browser-playable MP4."""
from __future__ import annotations

from pathlib import Path

import imageio_ffmpeg
import numpy as np


class AnnotatedVideoWriter:
    def __init__(self, path: Path, size: tuple[int, int], sample_fps: float):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.width, self.height = size
        self.output_width = self.width + self.width % 2
        self.output_height = self.height + self.height % 2
        self.fps = max(1.0, sample_fps)
        self.encoder = imageio_ffmpeg.write_frames(
            str(self.path),
            (self.output_width, self.output_height),
            pix_fmt_in="bgr24",
            pix_fmt_out="yuv420p",
            fps=self.fps,
            codec="libx264",
            quality=7,
            macro_block_size=1,
            # ultrafast keeps annotated-video encode from dragging analysis below 2× real-time.
            output_params=["-preset", "ultrafast", "-tune", "zerolatency", "-movflags", "+faststart"],
        )
        self.encoder.send(None)
        self.pending: tuple[float, np.ndarray] | None = None
        self.written_frames = 0
        self.closed = False

    def write(self, position_s: float, frame: np.ndarray) -> None:
        if self.closed:
            raise RuntimeError("annotated video writer is already closed")
        if frame.shape[:2] != (self.height, self.width):
            raise ValueError("annotated video frame size changed during processing")
        target_frames = max(0, round(position_s * self.fps))
        if self.pending is None:
            if target_frames:
                self._send(frame, target_frames)
                self.written_frames = target_frames
        else:
            _, previous_frame = self.pending
            repeats = max(0, target_frames - self.written_frames)
            if repeats:
                self._send(previous_frame, repeats)
                self.written_frames += repeats
        self.pending = (position_s, frame)

    def close(self, duration_s: float | None = None) -> None:
        if self.closed:
            return
        try:
            if self.pending is not None:
                position_s, frame = self.pending
                end_s = duration_s if duration_s is not None and duration_s > position_s else position_s + 1 / self.fps
                target_frames = max(1, round(end_s * self.fps))
                repeats = max(1, target_frames - self.written_frames)
                self._send(frame, repeats)
                self.written_frames += repeats
        finally:
            self.encoder.close()
            self.closed = True

    def _send(self, frame: np.ndarray, count: int) -> None:
        if self.output_width != self.width or self.output_height != self.height:
            frame = np.pad(
                frame,
                ((0, self.output_height - self.height), (0, self.output_width - self.width), (0, 0)),
                mode="edge",
            )
        payload = np.ascontiguousarray(frame).tobytes()
        for _ in range(count):
            self.encoder.send(payload)
