from __future__ import annotations

import logging
import logging.handlers
import sys
from pathlib import Path

from .config import settings


def setup_logging(name: str = "cctv", log_file: str | None = None, level: int = logging.INFO) -> logging.Logger:
    """Console + rotating file logging. Workers pass a per-job log file."""
    settings.log_dir.mkdir(parents=True, exist_ok=True)
    root = logging.getLogger()
    root.setLevel(level)
    fmt = logging.Formatter("%(asctime)s %(levelname)s [%(name)s] %(message)s")
    if not any(isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler) for h in root.handlers):
        sh = logging.StreamHandler(sys.stdout)
        sh.setFormatter(fmt)
        root.addHandler(sh)
    path = Path(settings.log_dir) / (log_file or f"{name}.log")
    if not any(isinstance(h, logging.FileHandler) and getattr(h, "baseFilename", "") == str(path.resolve())
               for h in root.handlers):
        fh = logging.handlers.RotatingFileHandler(path, maxBytes=10_000_000, backupCount=5, encoding="utf-8")
        fh.setFormatter(fmt)
        root.addHandler(fh)
    return logging.getLogger(name)
