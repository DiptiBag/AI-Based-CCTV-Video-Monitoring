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
from datetime import datetime, timedelta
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
    sample_aspect: Optional[float] = None    # pixel aspect (SAR) reported by the container, if any
    coded_size: Optional[tuple[int, int]] = None   # decoded (width, height) before display-aspect correction


# DVR "N" / half-D1 streams store a 16:9 or 4:3 picture at half width (e.g. Dahua 1080N = 960x1080)
# without signalling a pixel aspect; people appear squashed to half width and person detectors miss them.
_HALF_WIDTH_SIZES = {(960, 1080), (640, 720), (1280, 1440), (352, 576), (352, 480), (480, 540)}


def display_size(width: int, height: int, sample_aspect: Optional[float] = None) -> Optional[tuple[int, int]]:
    """Frame size to analyse at so people keep natural proportions; None when no correction is needed."""
    mode = (getattr(settings, "video_display_aspect", "auto") or "auto").strip().lower()
    if mode in ("off", "none", "native") or width <= 0 or height <= 0:
        return None
    target_w = None
    if ":" in mode:
        try:
            num, den = (float(part) for part in mode.split(":", 1))
            target_w = round(height * num / den)
        except ValueError:
            target_w = None
    elif sample_aspect and abs(sample_aspect - 1.0) > 0.05:
        target_w = round(width * sample_aspect)
    elif (width, height) in _HALF_WIDTH_SIZES:
        target_w = width * 2
    if not target_w or abs(target_w - width) <= 2:
        return None
    return int(target_w + target_w % 2), int(height)


def _apply_display(info: VideoInfo) -> Optional[tuple[int, int]]:
    size = display_size(info.width, info.height, info.sample_aspect)
    if size is not None:
        info.coded_size = (info.width, info.height)
        info.width, info.height = size
    return size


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
        sar_num = float(self.cap.get(getattr(cv2, "CAP_PROP_SAR_NUM", 40)) or 0)
        sar_den = float(self.cap.get(getattr(cv2, "CAP_PROP_SAR_DEN", 41)) or 0)
        self.info = VideoInfo(fps=fps, width=int(probe.shape[1]), height=int(probe.shape[0]), frame_count=n,
                              duration_s=(n / fps) if n else None, codec=_fourcc(self.cap), backend="opencv",
                              sample_aspect=(sar_num / sar_den) if sar_num > 0 and sar_den > 0 else None)
        self.display = _apply_display(self.info)

    def _seek_seconds(self, position_s: float, fps: float) -> int:
        self.cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, position_s) * 1000.0)
        return int(round(self.cap.get(cv2.CAP_PROP_POS_FRAMES) or max(0.0, position_s) * fps))

    def frames(self, step_s: float, start_s: float = 0.0, skip_fn: Optional[SkipFn] = None,
               max_bad: int = 200) -> Iterator[FrameItem]:
        """Yield sampled frames, seeking past short corrupt stretches instead of aborting prep.

        CCTV exports often contain brief undecodable packets. Raising immediately blocked
        large-upload timestamp OCR; skip ahead a few times, then treat persistent failure
        near the reported end as EOF.
        """
        fps = self.info.fps
        duration_s = float(self.info.duration_s or 0.0)
        # Always seek, including start_s=0: frames() is often called again for edge OCR
        # after a full scan left the capture at EOF. Without a rewind, grab() fails and
        # the undecodable skip/seek path spins while prep progress sits near 19%.
        idx = self._seek_seconds(max(0.0, start_s), fps)
        next_t = start_s
        bad = 0
        skip_attempts = 0
        max_skips = 25
        while True:
            if not self.cap.grab():
                bad += 1
                near_end = bool(
                    (self.info.frame_count and idx >= max(0, self.info.frame_count - 2))
                    or (duration_s and (idx / max(fps, 1.0)) >= duration_s - max(1.0, step_s))
                )
                if near_end or (not self.info.frame_count and bad > 5 and skip_attempts == 0):
                    break
                if bad <= max_bad:
                    idx += 1
                    continue
                # Corrupt stretch: jump forward and keep scanning for OCR / analysis.
                skip_attempts += 1
                if skip_attempts > max_skips:
                    raise VideoReadError(
                        f"too many undecodable frames near frame {idx}; "
                        "re-encode the recording or try the FFmpeg reader backend"
                    )
                jump_s = max(next_t, idx / max(fps, 1.0)) + max(1.0, step_s) * min(skip_attempts, 8)
                if duration_s and jump_s >= duration_s - 0.05:
                    break
                idx = self._seek_seconds(jump_s, fps)
                next_t = jump_s
                bad = 0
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
                    skip_attempts += 1
                    if skip_attempts > max_skips:
                        raise VideoReadError(
                            f"too many undecodable frames near {pos:.1f}s; "
                            "re-encode the recording or try the FFmpeg reader backend"
                        )
                    jump_s = max(next_t, pos) + max(1.0, step_s) * min(skip_attempts, 8)
                    if duration_s and jump_s >= duration_s - 0.05:
                        break
                    idx = self._seek_seconds(jump_s, fps)
                    next_t = jump_s
                    bad = 0
                continue
            bad = 0
            skip_attempts = 0
            if self.display is not None:
                frame = cv2.resize(frame, self.display, interpolation=cv2.INTER_LINEAR)
            yield pos, idx, frame
            next_t = pos + step_s
            if skip_fn:
                jump = skip_fn(pos)
                # Allow OCR to jump to the next sample interval (often ~10s) without
                # decoding every retry_step frame after a successful read.
                if jump is not None and jump > pos + max(1.0, step_s):
                    idx = self._seek_seconds(jump, fps)
                    next_t = jump

    def close(self) -> None:
        self.cap.release()


_DUR = re.compile(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)")
_VID = re.compile(r"Video:\s*([A-Za-z0-9_]+).*?,\s*(\d{2,5})x(\d{2,5})")
_FPS = re.compile(r"(\d+(?:\.\d+)?)\s*(?:fps|tbr)")
_CT = re.compile(r"creation_time\s*:\s*(\d{4}-\d{2}-\d{2})[T ](\d{2}:\d{2}:\d{2})")
_SAR = re.compile(r"\[SAR (\d+):(\d+) DAR \d+:\d+\]")
_START = re.compile(r"Duration:[^\n]*?start:\s*(\d+(?:\.\d+)?)")


def _dvr_start_time(probe_text: str) -> Optional[datetime]:
    """DVR containers (e.g. Dahua .dav) carry the recording start as an epoch in the stream start time.

    The recorder writes its local wall clock as if it were UTC, so it is decoded without a timezone shift.
    Ordinary files start near 0 and are ignored.
    """
    match = _START.search(probe_text)
    if not match:
        return None
    seconds = float(match[1])
    if not 946_684_800 <= seconds <= 4_102_444_800:      # 2000-01-01 .. 2100-01-01
        return None
    return datetime(1970, 1, 1) + timedelta(seconds=round(seconds))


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
    if mt is None:
        mt = _dvr_start_time(txt)
    sar = _SAR.search(txt[v.start():])
    sample_aspect = int(sar[1]) / int(sar[2]) if sar and int(sar[2]) else None
    return VideoInfo(fps=fps, width=int(v[2]), height=int(v[3]), frame_count=frame_count,
                     duration_s=dur, codec=v[1], backend="ffmpeg", metadata_time=mt,
                     sample_aspect=sample_aspect)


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
        self.display = _apply_display(self.info)
        self.proc: Optional[subprocess.Popen] = None

    def _spawn(self, start_s: float, step_s: float) -> None:
        self._kill()
        cmd = [ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-nostdin"]
        if start_s > 0:
            cmd += ["-ss", f"{start_s:.3f}"]
        filters = f"fps=1/{step_s:.4f}"
        if self.display is not None:
            filters += f",scale={self.display[0]}:{self.display[1]}:flags=bilinear,setsar=1"
        cmd += ["-i", self.path, "-an", "-sn", "-vf", filters, "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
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
                if jump is not None and jump > pos + max(1.0, step_s):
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
