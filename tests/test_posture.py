import numpy as np

from app.vision.persons import L_ANK, L_HIP, L_KNEE, L_SH, R_ANK, R_HIP, R_KNEE, R_SH
from app.vision.posture import TrackPosture, raw_posture


def _pose(knee_y: float, ankle_y: float) -> np.ndarray:
    keypoints = np.zeros((17, 3), dtype=np.float32)
    keypoints[L_SH] = [40, 30, 0.9]
    keypoints[R_SH] = [60, 30, 0.9]
    keypoints[L_HIP] = [45, 80, 0.9]
    keypoints[R_HIP] = [55, 80, 0.9]
    keypoints[L_KNEE] = [45, knee_y, 0.9]
    keypoints[R_KNEE] = [55, knee_y, 0.9]
    keypoints[L_ANK] = [45, ankle_y, 0.9]
    keypoints[R_ANK] = [55, ankle_y, 0.9]
    return keypoints


def test_sitting_pose_cannot_be_overridden_by_a_tall_detection_box():
    sitting = _pose(knee_y=90, ankle_y=105)

    assert raw_posture(sitting, (20, 0, 50, 180), None)[0] == "sitting"
    assert raw_posture(None, (20, 0, 50, 180), None)[0] == "sitting"


def test_standing_requires_both_extended_knee_and_ankle_cues():
    standing = _pose(knee_y=130, ankle_y=195)
    partial = _pose(knee_y=130, ankle_y=115)

    assert raw_posture(standing, (20, 0, 60, 220), None)[0] == "standing"
    assert raw_posture(partial, (20, 0, 60, 220), None)[0] == "sitting"


def test_standing_can_use_one_extension_cue_when_height_exceeds_seated_baseline():
    partially_occluded = _pose(knee_y=130, ankle_y=195)
    partially_occluded[L_ANK, 2] = 0
    partially_occluded[R_ANK, 2] = 0

    assert raw_posture(partially_occluded, (20, 0, 60, 220), 150)[0] == "standing"
    assert raw_posture(partially_occluded, (20, 0, 60, 220), 190)[0] == "sitting"
    assert raw_posture(partially_occluded, (20, 0, 60, 220), None)[0] == "standing"


def test_overhead_compression_does_not_turn_a_full_body_stand_into_sitting():
    # Knee and ankle ratios fall in the old "seated" band, but the ankles reach the floor of a tall box.
    standing = _pose(knee_y=111, ankle_y=139)
    assert raw_posture(standing, (20, 0, 90, 190), None)[0] == "standing"


def test_tall_body_without_leg_keypoints_is_standing_and_a_short_box_stays_seated():
    standing = _pose(knee_y=130, ankle_y=195)
    standing[L_KNEE, 2] = 0
    standing[R_KNEE, 2] = 0
    standing[L_ANK, 2] = 0
    standing[R_ANK, 2] = 0

    assert raw_posture(standing, (20, 0, 60, 220), None)[0] == "standing"
    # Hips near the bottom of a short box: seated at a desk, legs hidden.
    assert raw_posture(standing, (20, 40, 90, 130), None)[0] == "sitting"


def test_oblique_cctv_view_accepts_tall_full_body_pose_with_ambiguous_vertical_ratios():
    standing = _pose(knee_y=115, ankle_y=155)

    assert raw_posture(standing, (269, 95, 347, 323), None)[0] == "standing"


def test_posture_state_uses_consensus_and_tolerates_brief_uncertain_poses():
    posture = TrackPosture()
    sitting = _pose(knee_y=90, ankle_y=105)
    standing = _pose(knee_y=130, ankle_y=195)

    assert [posture.update(standing, (20, 0, 60, 220)) for _ in range(5)] == [
        "sitting", "sitting", "standing", "standing", "standing",
    ]
    assert posture.update(None, (20, 0, 60, 220)) == "standing"
    assert posture.update(sitting, (20, 0, 50, 150)) == "standing"
    assert posture.update(sitting, (20, 0, 50, 150)) == "standing"
    assert posture.update(sitting, (20, 0, 50, 150)) == "sitting"
