"""Build face embeddings from data/reference_faces/<EMPLOYEE_ID>/*.jpg."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.db import SessionLocal  # noqa: E402
from app.pipeline.identity import enroll_directory  # noqa: E402
from app.vision.faces import FaceEngine  # noqa: E402

if __name__ == "__main__":
    with SessionLocal() as db:
        print(json.dumps(enroll_directory(db, FaceEngine()), indent=2))
