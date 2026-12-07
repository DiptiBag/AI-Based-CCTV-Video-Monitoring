"""Verify Job #7 conversation-only results."""
from collections import Counter

from app.db import Activity, JobVideo, SessionLocal, VideoJob
from app.pipeline.store import abs_evidence


def main() -> None:
    with SessionLocal() as db:
        job = db.get(VideoJob, 7)
        print(
            f"status={job.status} progress={job.progress:.3f} "
            f"done={job.done_videos}/{job.total_videos} failed={job.failed_videos} "
            f"params={job.params}"
        )
        chunks = db.query(JobVideo).filter_by(job_id=7).order_by(JobVideo.sort_key).all()
        for video in chunks:
            print(
                f"  chunk{video.sort_key} status={video.status} frames={video.frames_processed} "
                f"progress={video.progress:.3f} offset={video.source_start_offset_s}"
            )
        acts = db.query(Activity).filter_by(job_id=7).order_by(Activity.video_start_s, Activity.id).all()
        types = Counter(a.activity_type for a in acts)
        tracks = sorted({a.track_id for a in acts if a.track_id is not None})
        body = sum(1 for a in acts if abs_evidence(a.annotated_path))
        faces = sum(1 for a in acts if abs_evidence(a.face_path))
        print(f"events={len(acts)} types={dict(types)}")
        print(f"unique_tracks={len(tracks)} tracks={tracks}")
        print(f"annotated_images={body} face_crops={faces}")
        print(f"tracked_people={(job.params or {}).get('tracked_people_count')}")
        non_conv = [a for a in acts if a.activity_type not in ("INTERACTION", "GROUP_DISCUSSION")]
        print(f"non_conversation_events={len(non_conv)}")
        for a in acts[:12]:
            print(
                f"  id={a.id} {a.activity_type} track={a.track_id} "
                f"start={a.video_start_s} dur={a.duration_s:.1f} "
                f"face={a.face_status} body={bool(a.annotated_path)}"
            )


if __name__ == "__main__":
    main()
