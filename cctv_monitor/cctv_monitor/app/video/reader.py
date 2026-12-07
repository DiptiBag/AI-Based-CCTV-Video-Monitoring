"""Streaming video readers. Frames are decoded one at a time, so RAM use is independent of file size.

* OpenCvReader   - cv2.VideoCapture (FFmpeg backend). Fast path, handles most H.264/H.265/MPEG-4/MJPEG files.
* FFmpegPipeReader - spawns ffmpeg and reads raw frames from a pipe. Fallback for codecs/containers OpenCV's
  build cannot open (many DVR formats), and it can use hardware decoding.
Both sample at `step_s` seconds and support seeking (used to skip lunch/after-hours and to resume).
"""
from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from datetime import datetime
from typing import Callable, Iterator, Optional

import cv2
import numpy as np

from ..config import settings


class VideoReadError(Exception):
    pass


@dataclass
class VideoInfo:
    fps: float
    width: int
    height: int
    frame_count: int
    duration_s: Optional[float]
    codec: str
    backend: str
    metadata_time: Optional[datetime] = None


FrameItem = tuple[float, int, np.ndarray]          # (position_seconds, frame_index, BGR frame)
SkipFn = Callable[[float], Optional[float]]        # pos_s -> jump-to seconds (or None)


def ffmpeg_exe() -> Optional[str]:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def _fourcc(cap) -> str:
    v = int(cap.get(cv2.CAP_PROP_FOURCC) or 0)
    return "".join(chr((v >> 8 * i) & 0xFF) for i in range(4)).strip("\x00 ") if v else ""


class OpenCvReader:
    backend = "opencv"

    def __init__(self, path: str):
        self.path = path
        self.cap = cv2.VideoCapture(path, cv2.CAP_FFMPEG)
        if not self.cap.isOpened():
            raise VideoReadError("OpenCV could not open the file")
        ok, probe = self.cap.read()
        if not ok or probe is None:
            self.cap.release()
            raise VideoReadError("OpenCV opened the file but could not decode the first frame")
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        fps = float(self.cap.get(cv2.CAP_PROP_FPS) or 0)
        if not (1 <= fps <= 240):
            fps = 25.0
        n = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        n = n if n > 0 else 0
        self.info = VideoInfo(fps=fps, width=int(probe.shape[1]), height=int(probe.shape[0]), frame_count=n,
                              duration_s=(n / fps) if n else None, codec=_fourcc(self.cap), backend="opencv")

    def frames(self, step_s: float, start_s: float = 0.0, skip_fn: Optional[SkipFn] = None,
               max_bad: int = 200) -> Iterator[FrameItem]:
        fps = self.info.fps
        idx = 0
        if start_s > 0:
            self.cap.set(cv2.CAP_PROP_POS_MSEC, start_s * 1000.0)
            idx = int(round(self.cap.get(cv2.CAP_PROP_POS_FRAMES) or start_s * fps))
        next_t = start_s
        bad = 0
        while True:
            if not self.cap.grab():
                bad += 1
                if self.info.frame_count and bad > max_bad:
                    raise VideoReadError(f"too many undecodable frames near frame {idx}")
                if self.info.frame_count and idx >= self.info.frame_count - 1:
                    break
                if not self.info.frame_count:
                    break
                idx += 1
                continue
            idx += 1
            pos = self.cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            if pos <= 0 and idx > 1:
                pos = idx / fps
            if pos + 1e-6 < next_t:
                continue
            ok, frame = self.cap.retrieve()
            if not ok or frame is None:
                bad += 1
                if bad > max_bad:
                    raise VideoReadError(f"too many undecodable frames near {pos:.1f}s")
                continue
            bad = 0
            yield pos, idx, frame
            next_t = pos + step_s
            if skip_fn:
                jump = skip_fn(pos)
                if jump and jump > pos + 5:
                    self.cap.set(cv2.CAP_PROP_POS_MSEC, jump * 1000.0)
                    idx = int(round(self.cap.get(cv2.CAP_PROP_POS_FRAMES) or jump * fps))
                    next_t = jump

    def close(self) -> None:
        self.cap.release()


_DUR = re.compile(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)")
_VID = re.compile(r"Video:\s*([A-Za-z0-9_]+).*?,\s*(\d{2,5})x(\d{2,5})")
_FPS = re.compile(r"(\d+(?:\.\d+)?)\s*(?:fps|tbr)")
_CT = re.compile(r"creation_time\s*:\s*(\d{4}-\d{2}-\d{2})[T ](\d{2}:\d{2}:\d{2})")


def _measure_ffmpeg_duration(path: str, exe: str, fps: float) -> tuple[int, float]:
    cmd = [
        exe, "-hide_banner", "-nostdin", "-v", "error", "-i", path,
        "-map", "0:v:0", "-an", "-sn", "-progress", "pipe:1", "-nostats", "-f", "null", "-",
    ]
    frames = 0
    out_time_s = 0.0
    with tempfile.TemporaryFile() as stderr_file:
        proc = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=stderr_file, text=True, encoding="utf-8",
            errors="replace", bufsize=1,
        )
        try:
            if proc.stdout is None:
                raise VideoReadError("ffmpeg duration scan did not provide a progress stream")
            for line in proc.stdout:
                key, separator, value = line.strip().partition("=")
                if not separator:
                    continue
                if key == "frame":
                    try:
                        frames = max(frames, int(value))
                    except ValueError:
                        continue
                elif key in ("out_time_us", "out_time_ms"):
                    try:
                        out_time_s = max(out_time_s, float(value) / 1_000_000)
                    except ValueError:
                        continue
            code = proc.wait()
        except BaseException:
            if proc.poll() is None:
                proc.kill()
            proc.wait()
            raise
        if code:
            stderr_file.seek(0, 2)
            size = stderr_file.tell()
            stderr_file.seek(max(0, size - 8192))
            detail = stderr_file.read().decode("utf-8", errors="replace").strip()
            raise VideoReadError(f"ffmpeg could not measure the video duration (exit code {code}): {detail}")

    frame_duration_s = frames / fps if frames and fps > 0 else 0.0
    duration_s = max(out_time_s, frame_duration_s)
    if duration_s <= 0:
        raise VideoReadError("ffmpeg decoded no frames and reported no usable video duration")
    return frames, duration_s


def probe_ffmpeg(path: str) -> VideoInfo:
    exe = ffmpeg_exe()
    if not exe:
        raise VideoReadError("ffmpeg not found (install ffmpeg or `pip install imageio-ffmpeg`)")
    r = subprocess.run([exe, "-hide_banner", "-i", path], capture_output=True, text=True, errors="replace", timeout=60)
    txt = r.stderr
    v = _VID.search(txt)
    if not v:
        if re.search(r"moov atom not found|partial file|truncated", txt, re.IGNORECASE):
            raise VideoReadError(
                "MP4 is incomplete or truncated (the file is missing required video metadata); "
                "regenerate this chunk from the original recording"
            )
        raise VideoReadError("ffmpeg could not find a decodable video stream")
    d = _DUR.search(txt)
    f = _FPS.search(txt[v.start():])
    fps = float(f[1]) if f else 25.0
    dur = int(d[1]) * 3600 + int(d[2]) * 60 + float(d[3]) if d else None
    frame_count = int(dur * fps) if dur else 0
    if dur is None or dur <= 0:
        frame_count, dur = _measure_ffmpeg_duration(path, exe, fps)
    ct = _CT.search(txt)
    mt = datetime.fromisoformat(f"{ct[1]}T{ct[2]}") if ct else None
    return VideoInfo(fps=fps, width=int(v[2]), height=int(v[3]), frame_count=frame_count,
                     duration_s=dur, codec=v[1], backend="ffmpeg", metadata_time=mt)


def _validate_with_opencv(path: str, on_progress: Optional[Callable[[float, float], None]],
                          ffmpeg_error: VideoReadError) -> VideoInfo:
    try:
        reader = OpenCvReader(path)
    except VideoReadError as e:
        raise VideoReadError(f"{ffmpeg_error}; opencv validation failed: {e}") from e
    try:
        cap = reader.cap
        expected = reader.info.frame_count
        frames = 0
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            frames += 1
            if on_progress:
                on_progress(frames / reader.info.fps, reader.info.duration_s or 0.0)
        allowance = max(2, int(expected * 0.01))
        if frames == 0 or (expected and frames + allowance < expected):
            raise VideoReadError(
                f"opencv validation decoded {frames} of {expected} reported frames"
            )
        return reader.info
    finally:
        reader.close()


def validate_video(path: str, on_progress: Optional[Callable[[float, float], None]] = None) -> VideoInfo:
    """Decode the complete video with FFmpeg before inference; fail on corrupt packets or truncated streams."""
    try:
        info = probe_ffmpeg(path)
    except VideoReadError as e:
        return _validate_with_opencv(path, on_progress, e)
    exe = ffmpeg_exe()
    if not exe:
        return _validate_with_opencv(path, on_progress, VideoReadError("ffmpeg executable disappeared during validation"))
    cmd = [
        exe, "-hide_banner", "-nostdin", "-v", "error", "-xerror", "-err_detect", "explode",
        "-i", path, "-map", "0:v:0", "-an", "-sn", "-progress", "pipe:1", "-nostats",
        "-f", "null", "-",
    ]
    with tempfile.TemporaryFile() as stderr_file:
        proc = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=stderr_file, text=True, encoding="utf-8",
            errors="replace", bufsize=1,
        )
        try:
            if proc.stdout is None:
                raise VideoReadError("ffmpeg validation did not provide a progress stream")
            for line in proc.stdout:
                if on_progress and line.startswith("out_time="):
                    match = re.match(r"out_time=(\d+):(\d{2}):(\d{2}(?:\.\d+)?)", line.strip())
                    if match:
                        position = int(match[1]) * 3600 + int(match[2]) * 60 + float(match[3])
                        on_progress(position, info.duration_s or 0.0)
            code = proc.wait()
        except BaseException:
            if proc.poll() is None:
                proc.kill()
            proc.wait()
            raise

        if code:
            stderr_file.seek(0, 2)
            size = stderr_file.tell()
            stderr_file.seek(max(0, size - 8192))
            detail = stderr_file.read().decode("utf-8", errors="replace").strip()
            suffix = f": {detail}" if detail else ""
            error = VideoReadError(f"ffmpeg could not fully decode the video (exit code {code}){suffix}")
            return _validate_with_opencv(path, on_progress, error)

    if on_progress and info.duration_s:
        on_progress(info.duration_s, info.duration_s)
    return info


class FFmpegPipeReader:
    backend = "ffmpeg"

    def __init__(self, path: str):
        self.path = path
        self.info = probe_ffmpeg(path)
        self.proc: Optional[subprocess.Popen] = None

    def _spawn(self, start_s: float, step_s: float) -> None:
        self._kill()
        cmd = [ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-nostdin"]
        if start_s > 0:
            cmd += ["-ss", f"{start_s:.3f}"]
        cmd += ["-i", self.path, "-an", "-sn", "-vf", f"fps=1/{step_s:.4f}", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
        self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=10 ** 7)

    def _kill(self) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.kill()
        if self.proc:
            try:
                self.proc.wait(timeout=5)
            except Exception:
                pass
        self.proc = None

    def frames(self, step_s: float, start_s: float = 0.0, skip_fn: Optional[SkipFn] = None,
               max_bad: int = 200) -> Iterator[FrameItem]:
        w, h = self.info.width, self.info.height
        size = w * h * 3
        pos = start_s
        self._spawn(start_s, step_s)
        n = 0
        while True:
            buf = self.proc.stdout.read(size) if self.proc else b""
            if len(buf) < size:
                proc = self.proc
                if len(buf):
                    raise VideoReadError("ffmpeg ended with a truncated raw frame")
                if proc:
                    code = proc.wait()
                    if code:
                        raise VideoReadError(f"ffmpeg decoder exited with code {code}")
                break
            frame = np.frombuffer(buf, dtype=np.uint8).reshape(h, w, 3).copy()
            n += 1
            yield pos, int(pos * self.info.fps), frame
            pos += step_s
            if skip_fn:
                jump = skip_fn(pos)
                if jump and jump > pos + 5:
                    pos = jump
                    self._spawn(pos, step_s)

    def close(self) -> None:
        self._kill()


def open_video(path: str, backend: str | None = None):
    """Open with the configured strategy. 'auto' tries OpenCV, then the ffmpeg pipe."""
    backend = (backend or settings.reader_backend or "auto").lower()
    errors = []
    if backend in ("auto", "opencv"):
        try:
            return OpenCvReader(path)
        except VideoReadError as e:
            errors.append(f"opencv: {e}")
            if backend == "opencv":
                raise
    try:
        return FFmpegPipeReader(path)
    except VideoReadError as e:
        errors.append(f"ffmpeg: {e}")
    raise VideoReadError("; ".join(errors))
