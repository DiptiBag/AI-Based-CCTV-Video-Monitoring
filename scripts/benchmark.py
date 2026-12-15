"""Performance benchmark on a real recording: per-stage latency and end-to-end analysis speed.
Usage: python scripts/benchmark.py <video> [--seconds 60]   -> data/benchmarks/bench_<timestamp>.json"""
import json
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import psutil  # noqa: E402

from app.config import settings  # noqa: E402
from app.vision.enhance import Enhancer, clahe_bgr, denoise_light  # noqa: E402
from app.vision.quality import frame_quality  # noqa: E402
from app.video.reader import open_video  # noqa: E402


def timed(fn, n=1):
    t = time.perf_counter()
    for _ in range(n):
        out = fn()
    return (time.perf_counter() - t) / n * 1000, out


def main():
    video = sys.argv[1]
    secs = float(sys.argv[sys.argv.index("--seconds") + 1]) if "--seconds" in sys.argv else 60.0
    settings.ensure_dirs()
    r = open_video(video)
    res = {"video": video, "info": vars(r.info) | {"metadata_time": None}, "sample_fps": settings.sample_fps, "stages_ms": {}}
    t0 = time.perf_counter()
    frames = []
    for pos, _, f in r.frames(1.0 / settings.sample_fps):
        frames.append(f)
        if pos >= secs or len(frames) >= 40:
            break
    dec = time.perf_counter() - t0
    r.close()
    res["decode_fps_sampled"] = round(len(frames) / dec, 2)
    f = frames[len(frames) // 2]
    res["stages_ms"]["frame_quality"] = round(timed(lambda: frame_quality(f), 5)[0], 1)
    res["stages_ms"]["clahe"] = round(timed(lambda: clahe_bgr(f), 3)[0], 1)
    res["stages_ms"]["denoise_bilateral"] = round(timed(lambda: denoise_light(f), 3)[0], 1)
    try:
        from app.vision.persons import PersonTracker
        pt = PersonTracker()
        pt.track(f, True)
        ms, persons = timed(lambda: pt.track(f, False), 5)
        res["stages_ms"]["yolo_pose_track"] = round(ms, 1)
        res["persons_in_frame"] = len(persons)
    except Exception as e:
        res["yolo_error"] = str(e)
    try:
        from app.vision.faces import FaceEngine
        fe = FaceEngine()
        ms, dets = timed(lambda: fe.detect(f), 3)
        res["stages_ms"]["yunet_fullframe"] = round(ms, 1)
        if dets:
            res["stages_ms"]["sface_embed"] = round(timed(lambda: fe.embed(f, dets[0]), 5)[0], 1)
    except Exception as e:
        res["face_error"] = str(e)
    total = sum(v for k, v in res["stages_ms"].items() if k in ("frame_quality", "yolo_pose_track"))
    res["est_analysis_fps_core"] = round(1000 / total, 2) if total else None
    res["rss_mb"] = round(psutil.Process().memory_info().rss / 1e6)
    out = settings.benchmark_dir / f"bench_{datetime.now():%Y%m%d_%H%M%S}.json"
    out.write_text(json.dumps(res, indent=2, default=str))
    print(json.dumps(res, indent=2, default=str))
    print("saved", out)


if __name__ == "__main__":
    main()
