"""Draw seat zones on a real CCTV frame and save them to the employees table.
Usage: python scripts/seat_calibrator.py <video> <EMP_ID> [<EMP_ID> ...] [--t 600] [--camera CAM-01]
Left-click = add polygon point, Enter = save polygon & next employee, Backspace = undo point, Esc = quit.
Draw each zone around the person AND chair (the body anchor is ~60% down the person box)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import cv2  # noqa: E402
import numpy as np  # noqa: E402

from app.db import Employee, SessionLocal  # noqa: E402
from app.video.reader import open_video  # noqa: E402
from app.video.timeparse import camera_from_path  # noqa: E402


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    t = float(sys.argv[sys.argv.index("--t") + 1]) if "--t" in sys.argv else 5.0
    cam = sys.argv[sys.argv.index("--camera") + 1] if "--camera" in sys.argv else None
    video, ids = args[0], [a for a in args[1:] if a != str(t) and a != cam]
    r = open_video(video)
    frame = next(f for _, _, f in r.frames(1.0, start_s=t))
    r.close()
    H, W = frame.shape[:2]
    cam = (cam or camera_from_path(video)).upper()
    pts: list = []
    done: dict = {}
    state = {"i": 0}

    def on_mouse(ev, x, y, *_):
        if ev == cv2.EVENT_LBUTTONDOWN:
            pts.append((x, y))

    cv2.namedWindow("seats")
    cv2.setMouseCallback("seats", on_mouse)
    while state["i"] < len(ids):
        img = frame.copy()
        for e, poly in done.items():
            cv2.polylines(img, [np.array([(int(x * W), int(y * H)) for x, y in poly])], True, (0, 200, 0), 2)
        for p in pts:
            cv2.circle(img, p, 4, (0, 0, 255), -1)
        if len(pts) > 1:
            cv2.polylines(img, [np.array(pts)], False, (0, 0, 255), 2)
        cv2.putText(img, f"{ids[state['i']]}  ({cam})  Enter=save Backspace=undo Esc=quit", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.imshow("seats", img)
        k = cv2.waitKey(30) & 0xFF
        if k == 27:
            break
        if k == 8 and pts:
            pts.pop()
        if k == 13 and len(pts) >= 3:
            done[ids[state["i"]]] = [[round(x / W, 4), round(y / H, 4)] for x, y in pts]
            pts.clear()
            state["i"] += 1
    cv2.destroyAllWindows()
    with SessionLocal() as db:
        for e, poly in done.items():
            emp = db.get(Employee, e)
            if emp:
                emp.seat_camera, emp.seat_polygon = cam, poly
        db.commit()
    print(f"saved {len(done)} seat zone(s) for camera {cam}")


if __name__ == "__main__":
    main()
