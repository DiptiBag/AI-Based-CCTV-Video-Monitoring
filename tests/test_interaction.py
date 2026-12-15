import numpy as np

from app.analytics.engine import GROUP_DISCUSSION, INTERACTION
from app.vision.interaction import (
    ConversationClassifier, _pair_talking, is_conversation_participant,
    is_standing_conversation_participant,
)
from app.vision.persons import Person


def _person(track_id: int, box, nose_x: float | None = None) -> Person:
    kpts = np.zeros((17, 3), dtype=np.float32)
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    # Shoulders
    kpts[5] = [cx - 12, cy - 10, 0.9]
    kpts[6] = [cx + 12, cy - 10, 0.9]
    if nose_x is None:
        nose_x = cx
    kpts[0] = [nose_x, cy - 28, 0.9]
    return Person(track_id, box, 0.9, kpts)


def test_only_standing_still_people_qualify_for_conversation():
    assert is_standing_conversation_participant(True, False)
    assert not is_standing_conversation_participant(False, False)
    assert not is_standing_conversation_participant(True, True)
    assert not is_standing_conversation_participant(False, True)
    # Sitting still may join a standing partner; walkers never do.
    assert is_conversation_participant(False, False)
    assert is_conversation_participant(True, False)
    assert not is_conversation_participant(True, True)
    assert not is_conversation_participant(False, True)


def test_pair_talking_accepts_one_visible_orientation_cue_and_checks_distance():
    left = _person(1, (40, 40, 100, 180), nose_x=110)
    right = _person(2, (130, 40, 190, 180), nose_x=160)
    assert _pair_talking(left, right)

    far = _person(3, (500, 40, 560, 180), nose_x=480)
    assert not _pair_talking(left, far)
    no_pose = Person(4, (130, 40, 190, 180), 0.9, None)
    assert not _pair_talking(left, no_pose)


def test_classifier_emits_interaction_then_group_discussion():
    clf = ConversationClassifier(maxlen=4, min_true=3)
    a = _person(1, (40, 40, 100, 180), nose_x=110)
    b = _person(2, (130, 40, 190, 180), nose_x=120)
    c = _person(3, (95, 50, 155, 190), nose_x=125)

    out = {}
    for _ in range(3):
        out = clf.update([("T1", a, False), ("T2", b, False)])
    assert out["T1"][0] == INTERACTION and out["T1"][1] == ("T1", "T2")

    for _ in range(3):
        out = clf.update([("T1", a, False), ("T2", b, False), ("T3", c, False)])
    assert out["T1"][0] == GROUP_DISCUSSION
    assert set(out["T1"][1]) == {"T1", "T2", "T3"}


def test_classifier_rejects_a_pair_when_either_person_is_walking():
    clf = ConversationClassifier()
    a = _person(1, (40, 40, 100, 180), nose_x=110)
    b = _person(2, (130, 40, 190, 180), nose_x=120)

    for _ in range(6):
        assert clf.update([("T1", a, True), ("T2", b, False)]) == {}
    assert clf.update([("T1", a, False), ("T2", b, False)]) == {}


def test_established_pair_survives_lost_keypoints_but_not_a_mutual_turn_away():
    clf = ConversationClassifier(maxlen=4, min_true=3)
    a = _person(1, (40, 40, 100, 180), nose_x=110)
    b = _person(2, (130, 40, 190, 180), nose_x=120)
    out = {}
    for _ in range(3):
        out = clf.update([("T1", a, False), ("T2", b, False)])
    assert out["T1"][0] == INTERACTION

    lost = _person(1, (40, 40, 100, 180))
    lost.kpts[:, 2] = 0
    other = _person(2, (130, 40, 190, 180))
    other.kpts[:, 2] = 0
    held = clf.update([("T1", lost, False), ("T2", other, False)])
    assert held["T1"][0] == INTERACTION

    turned_away_a = _person(1, (40, 40, 100, 180), nose_x=42)
    turned_away_b = _person(2, (130, 40, 190, 180), nose_x=188)
    assert clf.update([("T1", turned_away_a, False), ("T2", turned_away_b, False)]) == {}


def test_standing_side_by_side_without_a_facing_cue_is_not_a_conversation():
    clf = ConversationClassifier()
    # Noses stay centered: both look at the camera, not at each other.
    a = _person(1, (40, 40, 100, 180))
    b = _person(2, (130, 40, 190, 180))
    for _ in range(8):
        assert clf.update([("T1", a, False), ("T2", b, False)]) == {}


def test_classifier_does_not_keep_emitting_after_conversation_cue_ends():
    clf = ConversationClassifier(maxlen=4, min_true=3)
    a = _person(1, (40, 40, 100, 180), nose_x=110)
    b = _person(2, (130, 40, 190, 180), nose_x=120)
    out = {}
    for _ in range(3):
        out = clf.update([("T1", a, False), ("T2", b, False)])
    assert out

    turned_away_a = _person(1, (40, 40, 100, 180), nose_x=42)
    turned_away_b = _person(2, (130, 40, 190, 180), nose_x=188)
    assert clf.update([("T1", turned_away_a, False), ("T2", turned_away_b, False)]) == {}


def test_classifier_accepts_standing_with_sitting_but_rejects_sitting_only_pairs():
    clf = ConversationClassifier(maxlen=4, min_true=3)
    standing = _person(1, (40, 20, 100, 200), nose_x=110)
    sitting = _person(2, (130, 80, 190, 170), nose_x=120)
    out = {}
    for _ in range(3):
        out = clf.update([
            ("T1", standing, False, True),
            ("T2", sitting, False, False),
        ])
    assert out["T1"][0] == INTERACTION and set(out["T1"][1]) == {"T1", "T2"}
    assert out["T2"][0] == INTERACTION

    seated_only = ConversationClassifier(maxlen=4, min_true=3)
    a = _person(1, (40, 80, 100, 170), nose_x=110)
    b = _person(2, (130, 80, 190, 170), nose_x=120)
    for _ in range(6):
        assert seated_only.update([
            ("T1", a, False, False),
            ("T2", b, False, False),
        ]) == {}
