import numpy as np

from app.vision.quality import classify_face_view, face_quality, face_view_allowed


def _lmk(nose_x: float, eye_span: float = 40.0, mouth_span: float = 30.0) -> np.ndarray:
    mid = 50.0
    re = np.array([mid - eye_span / 2, 40.0], dtype=np.float32)
    le = np.array([mid + eye_span / 2, 40.0], dtype=np.float32)
    nose = np.array([nose_x, 55.0], dtype=np.float32)
    rm = np.array([mid - mouth_span / 2, 70.0], dtype=np.float32)
    lm = np.array([mid + mouth_span / 2, 70.0], dtype=np.float32)
    return np.stack([re, le, nose, rm, lm])


def test_face_view_classifies_front_and_profiles_and_rejects_backside():
    assert classify_face_view(_lmk(50.0), 0.05) == "front"
    assert classify_face_view(_lmk(35.0), 0.40) == "right_profile"
    assert classify_face_view(_lmk(65.0), 0.40) == "left_profile"
    assert classify_face_view(_lmk(10.0), 0.95) == "backside"
    assert classify_face_view(None) == "unknown"
    assert face_view_allowed("front")
    assert face_view_allowed("left_profile")
    assert face_view_allowed("right_profile")
    assert not face_view_allowed("backside")
    assert not face_view_allowed("unknown")


def test_face_quality_marks_backside_unusable():
    crop = np.full((96, 96, 3), 120, dtype=np.uint8)
    # Add texture so sharpness is not the failure mode.
    crop[20:80, 20:80] = np.random.RandomState(0).randint(60, 180, (60, 60, 3), dtype=np.uint8)
    backside = face_quality(crop, det_score=0.9, face_w_px=72, lmk=_lmk(5.0, eye_span=20.0, mouth_span=8.0))
    assert backside["view"] == "backside"
    assert backside["status"] == "unusable"
    assert "backside" in " ".join(backside["reasons"])

    front = face_quality(crop, det_score=0.95, face_w_px=72, lmk=_lmk(50.0, eye_span=42.0, mouth_span=32.0))
    assert front["view"] == "front"
    assert front["status"] in {"good", "low"}


def test_low_confidence_frontal_landmarks_on_a_small_head_are_never_a_clear_face():
    crop = np.full((96, 96, 3), 120, dtype=np.uint8)
    crop[10:90, 10:90] = np.random.RandomState(1).randint(30, 220, (80, 80, 3), dtype=np.uint8)
    confident = face_quality(crop, det_score=0.95, face_w_px=90, lmk=_lmk(50.0, eye_span=42.0, mouth_span=32.0))
    doubtful = face_quality(crop, det_score=0.555, face_w_px=90, lmk=_lmk(50.0, eye_span=42.0, mouth_span=32.0))
    assert confident["status"] == "good"
    assert doubtful["status"] != "good"
    assert any("not confident" in reason for reason in doubtful["reasons"])
