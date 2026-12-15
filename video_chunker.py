from __future__ import annotations

import argparse
from collections import deque
import json
import math
import re
import subprocess
from datetime import datetime, timedelta
from pathlib import Path
from typing import Callable

from app.config import settings
from app.video.reader import VideoReadError, ffmpeg_exe, probe_ffmpeg, validate_video
from app.video.camera_timestamp import camera_time_at, verify_camera_timestamp
from app.video.timeparse import camera_from_path, parse_recording_date_from_name
from app.video.upload_sessions import atomic_write_text, replace_with_retry


def _validate_chunk(path: Path, expected_duration_s: float) -> float:
    info = validate_video(str(path))
    if (info.duration_s is None or info.duration_s <= 0
            or abs(info.duration_s - expected_duration_s) > max(0.1, 1 / max(info.fps, 1))):
        raise RuntimeError(f"Chunk playback duration {info.duration_s} s does not match expected "
                           f"{expected_duration_s:.3f} s: {path}")
    return info.duration_s


def _run_ffmpeg_chunk(command: list[str], progress_callback, progress_context: dict,
                      chunk_offset_s: float, selected_duration_s: float) -> tuple[int, str]:
    if progress_callback is None:
        result = subprocess.run(command, capture_output=True, text=True, errors="replace")
        return result.returncode, (result.stderr or result.stdout).strip()

    command = command.copy()
    command[1:1] = ["-progress", "pipe:1", "-nostats"]
    process = subprocess.Popen(
        command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        errors="replace", bufsize=1,
    )
    tail = deque(maxlen=40)
    elapsed_s = 0.0
    try:
        assert process.stdout is not None
        for line in process.stdout:
            text = line.strip()
            if text.startswith("out_time_us="):
                try:
                    elapsed_s = max(elapsed_s, float(text.partition("=")[2]) / 1_000_000)
                except ValueError:
                    continue
                encode_fraction = min(1.0, max(0.0, (chunk_offset_s + elapsed_s) / selected_duration_s))
                # OCR owns 0–20%; keep encode progress monotonic in the remaining 80%.
                progress_callback({
                    **progress_context,
                    "progress": 0.2 + 0.8 * encode_fraction,
                    "phase": "chunking",
                })
            elif text.startswith("out_time_ms=") and elapsed_s == 0:
                try:
                    elapsed_s = max(elapsed_s, float(text.partition("=")[2]) / 1_000_000)
                except ValueError:
                    continue
                encode_fraction = min(1.0, max(0.0, (chunk_offset_s + elapsed_s) / selected_duration_s))
                progress_callback({
                    **progress_context,
                    "progress": 0.2 + 0.8 * encode_fraction,
                    "phase": "chunking",
                })
            elif text and "=" not in text:
                tail.append(text)
        returncode = process.wait()
    except Exception:
        if process.poll() is None:
            process.terminate()
            process.wait()
        raise
    return returncode, "\n".join(tail)


def split_video(video_path, output_folder, chunk_duration=300, camera_id=None, start_time=None,
                start_offset_s=0.0, end_offset_s=None, target_chunks=None,
                progress_callback: Callable[[dict], None] | None = None,
                quick_timestamp: bool = False):
    source = Path(video_path)
    output_root = Path(output_folder)
    if start_time is not None:
        raise ValueError("manually supplied timestamps are not accepted; use a camera overlay or embedded metadata")
    if chunk_duration <= 0:
        raise ValueError("chunk_duration must be greater than zero")
    if start_offset_s < 0 or (end_offset_s is not None and end_offset_s <= start_offset_s):
        raise ValueError("video offsets must satisfy 0 <= start_offset_s < end_offset_s")

    info = probe_ffmpeg(str(source))
    overlay_error = None
    duration_s = float(info.duration_s or 0.0)
    estimated_chunks = max(1, int(math.ceil((duration_s or float(chunk_duration)) / float(chunk_duration))))
    if progress_callback is not None:
        progress_callback({
            "chunk_number": 0,
            "total_chunks": estimated_chunks,
            "progress": 0.0,
            "phase": "verifying_timestamp",
        })

    def _ocr_progress(position_s: float, duration_s: float) -> None:
        if progress_callback is None:
            return
        fraction = 0.0 if duration_s <= 0 else min(1.0, max(0.0, position_s / duration_s))
        # Timestamp OCR runs before FFmpeg; keep it in the first 20% of overall progress.
        progress_callback({
            "chunk_number": 0,
            "total_chunks": estimated_chunks,
            "progress": 0.2 * fraction,
            "phase": "verifying_timestamp",
        })

    overlay_verification = None
    overlay_time = None
    overlay_error = None
    # Fast prep may skip full-video OCR only when video-relative fallback is explicitly allowed.
    # Default policy requires verified CCTV date/time from the footage before chunking.
    if quick_timestamp and settings.allow_video_relative_time:
        overlay_error = (
            "Fast prep skipped full-video overlay OCR; analysis will verify CCTV timestamps per chunk."
        )
        print(f"Fast timestamp prep for {source.name}: deferring overlay OCR until analysis.")
    else:
        # Keep OCR dense enough for begin→end tracking (seek-between-interval keeps this fast).
        # Cap at 60s so verification cannot bridge multi-minute unverified holes on long files.
        ocr_step = 10.0
        if duration_s > 0:
            ocr_step = min(60.0, max(10.0, duration_s / 36.0))
        try:
            try:
                overlay_verification = verify_camera_timestamp(
                    str(source), step_s=ocr_step, on_progress=_ocr_progress,
                )
            except TypeError as exc:
                # Some integrations/tests replace the verifier with a single-path callable.
                if "on_progress" not in str(exc) and "step_s" not in str(exc):
                    raise
                overlay_verification = verify_camera_timestamp(str(source))
                if progress_callback is not None:
                    progress_callback({
                        "chunk_number": 0,
                        "total_chunks": estimated_chunks,
                        "progress": 0.2,
                        "phase": "verifying_timestamp",
                    })
            overlay_time = overlay_verification.start_time
        except (RuntimeError, VideoReadError) as exc:
            overlay_error = str(exc)
            print(f"Warning: {exc}; checking embedded recording metadata.")
            overlay_verification = None
            overlay_time = None
    if progress_callback is not None:
        progress_callback({
            "chunk_number": 0,
            "total_chunks": estimated_chunks,
            "progress": 0.2,
            "phase": "verifying_timestamp",
        })
    if overlay_time is not None:
        base_time, source_time = overlay_time, "overlay"
    elif info.metadata_time is not None:
        base_time, source_time = info.metadata_time, "metadata"
    elif settings.allow_video_relative_time:
        base_time, source_time = None, "video_relative"
    else:
        raise ValueError(
            "A verified CCTV date/time was not found on the footage (camera overlay OCR or embedded "
            "recording metadata). Video-relative fallback is disabled. Use a recording with a clear "
            "on-screen date/time; filename and manually entered times are not used as the analysis clock."
        )
    timestamp_verification = (
        overlay_verification.as_dict() if overlay_verification else {
            "status": "unavailable",
            "source": "overlay",
            "reason": overlay_error or "Overlay OCR verification was not performed.",
            "samples_verified": 0,
            "anchors": [],
            "quick_timestamp": bool(quick_timestamp),
        }
    )
    if source_time == "overlay" and info.metadata_time is not None:
        # Independent check: the container's recording start versus the overlay clock at position 0.
        timestamp_verification["metadata_start_time"] = info.metadata_time.isoformat()
        timestamp_verification["metadata_delta_s"] = round((info.metadata_time - base_time).total_seconds(), 3)
    anchors = tuple(getattr(overlay_verification, "anchors", ()) or ()) if source_time == "overlay" else ()
    if source_time != "overlay":
        timestamp_verification["fallback_source"] = source_time
    if source_time == "video_relative":
        timestamp_verification["fallback_reason"] = (
            timestamp_verification.get("reason")
            or "The CCTV overlay did not yield consistent timestamps across the video."
        )
    filename_date = parse_recording_date_from_name(source.name)
    recording_date = base_time.date() if base_time else filename_date
    recording_date_source = source_time if base_time else ("filename" if filename_date else None)
    camera = (camera_id or camera_from_path(source)).strip().upper()
    camera = re.sub(r"[^A-Za-z0-9_-]+", "-", camera.strip()).strip("-_") or "CAM-UNKNOWN"
    output_dir = output_root / camera
    output_dir.mkdir(parents=True, exist_ok=True)
    safe_stem = re.sub(r"[^A-Za-z0-9_-]+", "_", source.stem).strip("_")[:80] or "recording"
    manifest_path = output_dir / f"{safe_stem}.manifest.json"
    if manifest_path.exists():
        raise FileExistsError(f"Refusing to overwrite an existing chunk manifest: {manifest_path}")

    exe = ffmpeg_exe()
    if not exe:
        raise RuntimeError("FFmpeg is required to rebuild video chunks; install FFmpeg or imageio-ffmpeg")
    fps = float(info.fps)
    source_duration_s = float(info.duration_s or 0.0)
    if not (1 <= fps <= 240) or source_duration_s <= 0:
        raise RuntimeError("Source video has invalid FPS or duration")

    start_offset_s = float(start_offset_s)
    end_offset = min(source_duration_s, float(end_offset_s)) if end_offset_s is not None else source_duration_s
    if start_offset_s >= source_duration_s or end_offset <= start_offset_s:
        raise ValueError("requested video offsets do not overlap the source recording")
    sequence_chunk_duration = float(chunk_duration)
    selected_duration_s = end_offset - start_offset_s
    if target_chunks is not None:
        if target_chunks <= 0:
            raise ValueError("target_chunks must be greater than zero")
        sequence_chunk_duration = selected_duration_s / target_chunks

    created: list[str] = []
    manifest_chunks = []
    source_chunk_offset = start_offset_s
    chunk_number = math.floor(start_offset_s / float(chunk_duration)) + 1
    partial_paths: list[Path] = []
    try:
        while source_chunk_offset < end_offset:
            duration_s = min(sequence_chunk_duration, end_offset - source_chunk_offset)
            if duration_s <= 0:
                break
            # The displayed clock drifts against video time on some DVRs; use the verified anchors.
            chunk_start = camera_time_at(base_time, source_chunk_offset, anchors) if base_time else None
            if chunk_start:
                stamp = (chunk_start + timedelta(milliseconds=500)).strftime("%Y%m%d_%H%M%S")
                stem = f"{stamp}_chunk_{chunk_number:03d}"
            else:
                stem = f"{safe_stem}_relative_chunk_{chunk_number:03d}"
            output_path = output_dir / f"{stem}.mp4"
            partial_path = output_dir / f"{stem}.partial.mp4"
            partial_paths.append(partial_path)
            command = [
                exe, "-hide_banner", "-loglevel", "error", "-xerror", "-nostdin",
                "-ss", f"{source_chunk_offset:.9f}", "-i", str(source),
                "-t", f"{duration_s:.9f}", "-map", "0:v:0", "-map", "0:a?",
                "-sn", "-dn", "-c:v", "libx264", "-preset", "veryfast", "-threads", "0",
                "-crf", "20", "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart",
                "-f", "mp4", str(partial_path),
            ]
            progress_chunk_number = len(manifest_chunks) + 1
            total_chunks = max(1, math.ceil(selected_duration_s / sequence_chunk_duration))
            progress_context = {
                "chunk_number": progress_chunk_number,
                "total_chunks": total_chunks,
            }
            encode_start_fraction = max(0.0, (source_chunk_offset - start_offset_s) / selected_duration_s)
            if progress_callback is not None:
                progress_callback({
                    **progress_context,
                    "progress": 0.2 + 0.8 * encode_start_fraction,
                    "phase": "chunking",
                })
            resumed = False
            if output_path.is_file():
                try:
                    actual_duration_s = _validate_chunk(output_path, duration_s)
                except (OSError, RuntimeError, VideoReadError) as e:
                    print(f"Discarding invalid existing chunk {output_path}: {e}")
                    output_path.unlink()
                else:
                    resumed = True
                    partial_path.unlink(missing_ok=True)

            if not resumed:
                for attempt in range(max(0, settings.job_max_retries) + 1):
                    if partial_path.exists():
                        partial_path.unlink()
                    try:
                        returncode, detail = _run_ffmpeg_chunk(
                            command, progress_callback, progress_context,
                            source_chunk_offset - start_offset_s, selected_duration_s,
                        )
                        if returncode:
                            raise RuntimeError(
                                f"FFmpeg failed to rebuild chunk {chunk_number} from {source}: "
                                f"{detail[-2000:] or f'exit code {returncode}'}"
                            )
                        actual_duration_s = _validate_chunk(partial_path, duration_s)
                        break
                    except (OSError, RuntimeError, VideoReadError) as e:
                        if attempt >= max(0, settings.job_max_retries):
                            raise RuntimeError(
                                f"Chunk {chunk_number} failed after {attempt + 1} attempt(s): {e}"
                            ) from e
                        print(f"Retrying chunk {chunk_number} after attempt {attempt + 1}: {e}")
                replace_with_retry(partial_path, output_path)
            created.append(str(output_path))
            manifest_chunks.append({
                "chunk_filename": output_path.name,
                "sequence": chunk_number,
                "source_start_offset_s": source_chunk_offset,
                "source_end_offset_s": source_chunk_offset + duration_s,
                "duration_s": actual_duration_s,
                "timestamp_mode": source_time,
                "camera_timestamp": chunk_start.isoformat() if chunk_start else None,
                "recording_date": (chunk_start.date() if chunk_start else recording_date).isoformat()
                if chunk_start or recording_date else None,
                "recording_date_source": source_time if chunk_start else recording_date_source,
            })
            if progress_callback:
                done_fraction = min(1.0, (source_chunk_offset + actual_duration_s - start_offset_s)
                                    / selected_duration_s)
                progress_callback({
                    "chunk_number": progress_chunk_number,
                    "total_chunks": total_chunks,
                    "progress": 0.2 + 0.8 * done_fraction,
                    "phase": "chunking",
                })
            print(f"Created: {output_path} ({actual_duration_s:.2f} seconds)")
            chunk_number += 1
            source_chunk_offset += duration_s

        if not created:
            raise RuntimeError(f"No playable chunks were created from {source}")
        if target_chunks is not None and len(created) != target_chunks:
            raise RuntimeError(f"Expected {target_chunks} chunks but created {len(created)} from {source}")
        coverage_cursor = start_offset_s
        for chunk in manifest_chunks:
            chunk_start = float(chunk["source_start_offset_s"])
            chunk_end = float(chunk["source_end_offset_s"])
            if abs(chunk_start - coverage_cursor) > 1e-6 or chunk_end <= chunk_start:
                raise RuntimeError(f"Chunk manifest has a gap or overlap at source offset "
                                   f"{coverage_cursor:.6f} seconds for {source}")
            coverage_cursor = chunk_end
        if abs(coverage_cursor - end_offset) > 1e-6:
            raise RuntimeError(f"Chunk manifest covers source offsets through {coverage_cursor:.6f} seconds, "
                               f"not the requested end offset {end_offset:.6f} seconds for {source}")
        manifest = {
            "original_filename": source.name,
            "timestamp_mode": "verified_camera" if source_time in ("overlay", "metadata") else "video_relative",
            "timestamp_source": source_time,
            "timestamp_verification": timestamp_verification,
            "verified_camera_start": base_time.isoformat() if base_time else None,
            "source_duration_s": source_duration_s,
            "selected_start_offset_s": start_offset_s,
            "selected_end_offset_s": end_offset,
            "recording_date": recording_date.isoformat() if recording_date else None,
            "recording_date_source": recording_date_source,
            "chunks": manifest_chunks,
        }
        atomic_write_text(manifest_path, json.dumps(manifest, indent=2))
    except Exception:
        for path in partial_paths:
            path.unlink(missing_ok=True)
        raise
    print(f"Video splitting completed: {len(created)} playable chunks")
    return created


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Create validated, timestamped MP4 chunks from a recording.")
    parser.add_argument("--source", default=r"C:\CCTV\demo_video_30min.mp4")
    parser.add_argument("--output", default=r"C:\CCTV\chunks_rebuilt")
    parser.add_argument("--duration", type=int, default=300, help="Chunk length in seconds")
    parser.add_argument("--camera", help="Override the camera ID inferred from the source path")
    parser.add_argument("--start-time", help="Rejected; timestamp must be verified from the video itself")
    parser.add_argument("--start-offset", type=float, default=0.0, help="Start offset in source seconds")
    parser.add_argument("--end-offset", type=float, help="Stop offset in source seconds")
    args = parser.parse_args()
    split_video(
        video_path=args.source,
        output_folder=args.output,
        chunk_duration=args.duration,
        camera_id=args.camera,
        start_time=datetime.fromisoformat(args.start_time) if args.start_time else None,
        start_offset_s=args.start_offset,
        end_offset_s=args.end_offset,
    )
