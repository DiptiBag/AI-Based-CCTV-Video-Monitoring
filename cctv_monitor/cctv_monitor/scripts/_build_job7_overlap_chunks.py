"""Build smaller overlapping chunks of the Job #7 WhatsApp video for denser reanalysis."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

from app.video.reader import ffmpeg_exe, validate_video

SOURCE = Path(r"C:\CCTV\WhatsApp Video 2026-11-30 at 4.43.46 PM (2).mp4")
OUT_DIR = Path(r"C:\CCTV\chunks_job7_overlap\CAM-UNKNOWN")
CHUNK_S = 120.0
OVERLAP_S = 25.0
STEM = "WhatsApp_Video_2026-11-30_at_4_43_46_PM_2_overlap"


def main() -> None:
    if not SOURCE.is_file():
        raise SystemExit(f"missing source {SOURCE}")
    exe = ffmpeg_exe()
    if not exe:
        raise SystemExit("ffmpeg required")
    info = validate_video(str(SOURCE))
    duration = float(info.duration_s or 0.0)
    if duration <= 0:
        raise SystemExit("invalid duration")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    step = max(1.0, CHUNK_S - OVERLAP_S)
    starts: list[float] = []
    t = 0.0
    while t < duration - 0.5:
        starts.append(t)
        if t + CHUNK_S >= duration:
            break
        t += step
    chunks = []
    for index, start in enumerate(starts, start=1):
        length = min(CHUNK_S, duration - start)
        out = OUT_DIR / f"{STEM}_chunk_{index:03d}.mp4"
        if out.exists():
            out.unlink()
        cmd = [
            exe, "-hide_banner", "-loglevel", "error", "-y", "-nostdin",
            "-ss", f"{start:.6f}", "-i", str(SOURCE),
            "-t", f"{length:.6f}", "-map", "0:v:0",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
            "-an", "-movflags", "+faststart", str(out),
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, errors="replace")
        if result.returncode:
            raise SystemExit(f"ffmpeg failed for chunk {index}: {(result.stderr or '')[-1000:]}")
        meta = validate_video(str(out))
        item = {
            "chunk_filename": out.name,
            "sequence": index,
            "source_start_offset_s": start,
            "duration_s": float(meta.duration_s or length),
            "path": str(out),
            "timestamp_mode": "video_relative",
        }
        chunks.append(item)
        print(f"chunk {index:02d} start={start:7.2f}s dur={item['duration_s']:.2f}s -> {out.name}")
    manifest = {
        "original_filename": SOURCE.name,
        "timestamp_mode": "video_relative",
        "chunk_duration_s": CHUNK_S,
        "overlap_s": OVERLAP_S,
        "chunks": chunks,
    }
    manifest_path = OUT_DIR / f"{STEM}.manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"wrote {len(chunks)} overlapping chunks -> {manifest_path}")


if __name__ == "__main__":
    main()
