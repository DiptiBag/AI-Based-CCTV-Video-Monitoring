"""Safe, lazy access to videos that already live on the hard disk (no uploads, no copies)."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Iterator

from ..config import settings


class PathNotAllowed(Exception):
    pass


def allowed_roots() -> list[Path]:
    roots = [
        *settings.video_roots,
        settings.cctv_dir,
        settings.data_dir / "video_uploads",
        settings.upload_staging_dir / "chunks_rebuilt",
        settings.temp_processing_dir / "chunks",
        settings.temp_processing_dir,
    ]
    return list(dict.fromkeys(r.resolve() for r in roots))


def resolve_safe(path: str | Path) -> Path:
    """Resolve a path and make sure it is inside one of the configured VIDEO_ROOTS."""
    p = Path(path).expanduser().resolve()
    for root in allowed_roots():
        try:
            p.relative_to(root)
            return p
        except ValueError:
            continue
    raise PathNotAllowed(f"{path} is outside the configured VIDEO_ROOTS")


def is_video(name: str) -> bool:
    lower_name = name.lower()
    return ".partial." not in lower_name and lower_name.endswith(settings.video_exts)


def list_dir(path: str | Path, limit: int = 3000) -> dict:
    """One directory level, lazily; directories first. Safe for folders with 100k+ files."""
    p = resolve_safe(path)
    dirs, files, truncated = [], [], False
    with os.scandir(p) as it:
        for i, e in enumerate(it):
            try:
                if e.is_dir(follow_symlinks=False):
                    dirs.append({"name": e.name, "path": str(Path(e.path))})
                elif e.is_file() and is_video(e.name):
                    st = e.stat()
                    files.append({"name": e.name, "path": str(Path(e.path)), "size": st.st_size, "mtime": st.st_mtime})
            except OSError:
                continue
            if i >= limit * 4:
                truncated = True
                break
    dirs.sort(key=lambda d: d["name"].lower())
    files.sort(key=lambda f: f["name"].lower())
    if len(files) > limit:
        files, truncated = files[:limit], True
    parent = None
    if not any(p == r for r in allowed_roots()):
        parent = str(p.parent)
    return {"path": str(p), "parent": parent, "dirs": dirs, "files": files, "truncated": truncated}


def iter_videos(paths: list[str], recursive: bool = True) -> Iterator[Path]:
    """Yield video files for a mixed list of files/folders (generator: never builds a giant list in memory)."""
    seen: set[Path] = set()
    for raw in paths:
        p = resolve_safe(raw)
        if p.is_file():
            if ".partial." not in p.name.lower() and p not in seen:
                seen.add(p)
                yield p
        elif p.is_dir():
            walker = os.walk(p) if recursive else [(str(p), [], [f.name for f in p.iterdir() if f.is_file()])]
            for base, _dirs, names in walker:
                for n in names:
                    if is_video(n):
                        fp = Path(base) / n
                        if fp not in seen:
                            seen.add(fp)
                            yield fp
