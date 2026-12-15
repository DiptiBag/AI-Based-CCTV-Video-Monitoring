"""Verify every Job #7 event has linked full-body + face evidence files."""
from collections import Counter

from app.db import Activity, SessionLocal
from app.pipeline.store import abs_evidence


def main() -> None:
    with SessionLocal() as db:
        acts = db.query(Activity).filter_by(job_id=7).order_by(Activity.id).all()
        print(f"events={len(acts)} tracks={len({a.track_id for a in acts})}")
        print("face_status", dict(Counter(a.face_status or "none" for a in acts)))
        missing_body = []
        missing_face_file = []
        for a in acts:
            body_ok = bool(abs_evidence(a.annotated_path) or abs_evidence(a.original_path))
            face_file = abs_evidence(a.face_path)
            if not body_ok:
                missing_body.append(a.id)
            if a.face_path and not face_file:
                missing_face_file.append(a.id)
            print(
                f"id={a.id} track={a.track_id} type={a.activity_type} "
                f"body={'ok' if body_ok else 'MISSING'} face={a.face_status} "
                f"face_file={'ok' if face_file else 'none'} q={a.face_quality}"
            )
        print(f"missing_body={missing_body} missing_face_files={missing_face_file}")


if __name__ == "__main__":
    main()
