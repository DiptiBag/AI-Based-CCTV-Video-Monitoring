from __future__ import annotations

import json
from pathlib import Path

from .timeparse import parse_recording_date_from_name


def _manifest_entries(root: Path) -> dict[str, dict]:
    entries = {}
    for path in sorted(root.glob("*.manifest.json")):
        manifest = json.loads(path.read_text(encoding="utf-8"))
        mode = manifest.get("timestamp_mode")
        if mode not in ("verified_camera", "video_relative"):
            raise ValueError(f"unsupported timestamp mode in chunk manifest: {path}")
        source = manifest.get("timestamp_source")
        if (mode == "verified_camera" and source not in ("overlay", "metadata")
                or mode == "video_relative" and source != "video_relative"):
            raise ValueError(f"invalid timestamp source in chunk manifest: {path}")
        for chunk in manifest.get("chunks", []):
            if (not chunk.get("chunk_filename") or float(chunk.get("source_start_offset_s", -1)) < 0
                    or float(chunk.get("duration_s", 0)) <= 0):
                raise ValueError(f"invalid chunk metadata in manifest: {path}")
            if (mode == "verified_camera") != bool(chunk.get("camera_timestamp")):
                raise ValueError(f"camera timestamp does not match manifest mode: {path}")
            if chunk["chunk_filename"] in entries:
                raise ValueError(f"duplicate chunk entry in manifests under {root}: {chunk['chunk_filename']}")
            filename_date = parse_recording_date_from_name(manifest["original_filename"])
            entries[chunk["chunk_filename"]] = {
                **chunk,
                "manifest_filename": path.name,
                "original_filename": manifest["original_filename"],
                "recording_date": chunk.get("recording_date", manifest.get("recording_date"))
                or (filename_date.isoformat() if filename_date else None),
                "recording_date_source": chunk.get("recording_date_source")
                or manifest.get("recording_date_source")
                or ("filename" if filename_date else None),
                "timestamp_mode": mode,
                "timestamp_source": source,
                "timestamp_verification": manifest.get("timestamp_verification"),
                "selected_start_offset_s": manifest.get("selected_start_offset_s"),
                "selected_end_offset_s": manifest.get("selected_end_offset_s"),
            }
    return entries


def chunk_metadata_index(paths: list[str | Path]) -> tuple[dict[Path, dict | None],
                                                            dict[Path, list[tuple[Path, dict]]]]:
    entries_by_root: dict[Path, dict[str, dict]] = {}
    metadata_by_path: dict[Path, dict | None] = {}
    for raw_path in paths:
        path = Path(raw_path).resolve()
        if path.parent not in entries_by_root:
            entries_by_root[path.parent] = _manifest_entries(path.parent)
        entries = entries_by_root[path.parent]
        metadata_by_path[path] = entries.get(path.name)

    chunks_by_manifest: dict[Path, list[tuple[Path, dict]]] = {}
    for root, entries in entries_by_root.items():
        for name, metadata in entries.items():
            manifest_path = (root / metadata["manifest_filename"]).resolve()
            chunks_by_manifest.setdefault(manifest_path, []).append((root / name, metadata))
    return metadata_by_path, chunks_by_manifest


def validate_complete_chunk_selection(paths: list[str | Path],
                                      metadata_by_path: dict[Path, dict | None],
                                      chunks_by_manifest: dict[Path, list[tuple[Path, dict]]]) -> None:
    selected = {Path(path).resolve() for path in paths}
    checked: set[Path] = set()
    for path in selected:
        metadata = metadata_by_path.get(path)
        if metadata is None:
            continue
        manifest_path = (path.parent / metadata["manifest_filename"]).resolve()
        if manifest_path in checked:
            continue
        checked.add(manifest_path)
        chunks = chunks_by_manifest.get(manifest_path, [])
        if not chunks:
            raise ValueError(f"chunk manifest has no chunks: {manifest_path}")
        missing_files = [chunk_path for chunk_path, _ in chunks if not chunk_path.is_file()]
        if missing_files:
            raise ValueError(f"chunk manifest references missing video files: {missing_files[:5]}")
        missing_selection = [chunk_path for chunk_path, _ in chunks if chunk_path.resolve() not in selected]
        if missing_selection:
            raise ValueError(
                f"incomplete chunk selection for {manifest_path.name}; "
                f"{len(missing_selection)} manifest chunk(s) were not selected"
            )

        ordered = sorted(chunks, key=lambda item: float(item[1]["source_start_offset_s"]))
        selected_start = ordered[0][1].get("selected_start_offset_s")
        selected_end = ordered[0][1].get("selected_end_offset_s")
        cursor = float(selected_start) if selected_start is not None else float(
            ordered[0][1]["source_start_offset_s"]
        )
        for _, chunk in ordered:
            start = float(chunk["source_start_offset_s"])
            end = float(chunk.get("source_end_offset_s", start + float(chunk["duration_s"])))
            if abs(start - cursor) > 1e-6 or end <= start:
                raise ValueError(f"chunk manifest has a gap or overlap near {cursor:.6f}s: {manifest_path}")
            cursor = end
        if selected_end is not None and abs(cursor - float(selected_end)) > 1e-6:
            raise ValueError(f"chunk manifest does not cover its selected end offset: {manifest_path}")


def chunk_metadata(path: str | Path) -> dict | None:
    video = Path(path)
    metadata_by_path, _ = chunk_metadata_index([video])
    return metadata_by_path[video.resolve()]


def validate_manifest_coverage(manifest_path: str | Path) -> None:
    """Reject manifests with gaps, overlaps, missing files, or incomplete end coverage."""
    path = Path(manifest_path)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"unreadable chunk manifest: {path}") from exc
    chunks = list(data.get("chunks") or [])
    if not chunks:
        raise ValueError(f"chunk manifest has no chunks: {path}")
    ordered = sorted(chunks, key=lambda item: float(item.get("source_start_offset_s", -1)))
    selected_start = data.get("selected_start_offset_s")
    selected_end = data.get("selected_end_offset_s")
    cursor = float(selected_start) if selected_start is not None else float(
        ordered[0].get("source_start_offset_s", -1)
    )
    for entry in ordered:
        name = entry.get("chunk_filename")
        if not name:
            raise ValueError(f"chunk manifest entry missing filename: {path}")
        video = path.parent / name
        if not video.is_file():
            raise ValueError(f"chunk manifest references missing video file: {video}")
        start = float(entry["source_start_offset_s"])
        end = float(entry.get("source_end_offset_s", start + float(entry.get("duration_s") or 0)))
        if abs(start - cursor) > 1e-6 or end <= start:
            raise ValueError(f"chunk manifest has a gap or overlap near {cursor:.6f}s: {path}")
        cursor = end
    expected_end = selected_end
    if expected_end is None and data.get("source_duration_s") is not None:
        if float(ordered[0].get("source_start_offset_s", 0) or 0) <= 1e-6:
            expected_end = data.get("source_duration_s")
    if expected_end is not None and abs(cursor - float(expected_end)) > 1e-6:
        raise ValueError(f"chunk manifest does not cover its selected end offset: {path}")
