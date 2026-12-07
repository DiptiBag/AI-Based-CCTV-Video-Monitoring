import numpy as np

from app.analytics.engine import GROUP_DISCUSSION, INTERACTION
from app.vision.interaction import ConversationClassifier, _pair_talking, is_standing_conversation_participant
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
