import numpy as np

from app.config import settings
from app.vision import persons
from app.vision.persons import PersonTracker


class Tensor:
    def __init__(self, value):
        self.value = np.asarray(value)

    def cpu(self):
        return self

    def numpy(self):
        return self.value


class Boxes:
    id = None

    def __init__(self, boxes):
        self.xyxy = Tensor(boxes)
        self.conf = Tensor([0.9] * len(boxes))

    def __len__(self):
        return len(self.xyxy.value)


class Result:
    keypoints = None

    def __init__(self, boxes):
        self.boxes = Boxes(boxes)


def test_missing_bytetrack_ids_still_return_person_boxes():
    class Model:
        def __init__(self):
            self.kwargs = []

        def track(self, frame, **kwargs):
            self.kwargs.append(kwargs)
            return [Result([(10, 10, 40, 80), (100, 10, 130, 80)])]

    tracker = PersonTracker.__new__(PersonTracker)
    tracker.model = Model()
    tracker.dev = None
    tracker._frame_index = 0
    tracker._next_fallback_id = -1
    tracker._fallback_tracks = {}
    tracker._fallback_hold_frames = 6
    tracker._tracker_cfg = "fake_tracker.yaml"

    first = tracker.track(np.zeros((120, 160, 3), dtype=np.uint8), first=True)
    following = tracker.track(np.zeros((120, 160, 3), dtype=np.uint8), first=False)

    assert [person.track_id for person in first] == [-1, -2]
    assert [person.track_id for person in following] == [-1, -2]
    assert [person.box for person in first] == [(10.0, 10.0, 40.0, 80.0), (100.0, 10.0, 130.0, 80.0)]
    assert all(call["classes"] == [0] for call in tracker.model.kwargs)
    assert all(call["tracker"] == "fake_tracker.yaml" for call in tracker.model.kwargs)


def test_bytetrack_state_persists_between_frames_and_resets_only_for_a_new_recording():
    class FakeByteTrack:
        def __init__(self):
            self.resets = 0

        def reset(self):
            self.resets += 1

    class Model:
        def __init__(self):
            self.persist = []
            self.predictor = None

        def track(self, frame, **kwargs):
            self.persist.append(kwargs["persist"])
            if self.predictor is None:
                self.predictor = type("Predictor", (), {"trackers": [FakeByteTrack()]})()
            return [Result([])]

    tracker = PersonTracker.__new__(PersonTracker)
    tracker.model = Model()
    tracker.dev = None
    tracker._frame_index = 0
    tracker._next_fallback_id = -1
    tracker._fallback_tracks = {}
    tracker._fallback_hold_frames = 6
    tracker._tracker_cfg = "fake_tracker.yaml"
    frame = np.zeros((120, 160, 3), dtype=np.uint8)

    tracker.track(frame, first=True)
    tracker.track(frame, first=False)
    tracker.track(frame, first=False)
    # Ultralytics keeps the persist flag of the very first call, so it must never be False.
    assert tracker.model.persist == [True, True, True]
    assert tracker.model.predictor.trackers[0].resets == 0
    tracker.track(frame, first=True)
    assert tracker.model.predictor.trackers[0].resets == 1


def _person_frame(boxes_colors, shape=(240, 320)):
    frame = np.full((*shape, 3), 40, dtype=np.uint8)
    for (x1, y1, x2, y2), color in boxes_colors:
        frame[int(y1):int(y2), int(x1):int(x2)] = color
    return frame


def test_track_linker_keeps_one_id_when_bytetrack_reassigns_a_briefly_lost_person():
    linker = persons.TrackLinker(sample_fps=2.0)
    seated = (100.0, 60.0, 140.0, 160.0)
    frame = _person_frame([(seated, (30, 90, 200))])

    assert linker.assign(frame, 1, [seated], [7]) == [7]
    assert linker.assign(frame, 2, [], []) == []
    # ByteTrack opens a new ID for the same person at the same desk after a short occlusion.
    shifted = (102.0, 61.0, 142.0, 161.0)
    assert linker.assign(_person_frame([(shifted, (30, 90, 200))]), 4, [shifted], [12]) == [7]
    assert linker.assign(_person_frame([(shifted, (30, 90, 200))]), 5, [shifted], [12]) == [7]


def test_track_linker_never_merges_a_visible_person_or_someone_elsewhere():
    linker = persons.TrackLinker(sample_fps=2.0)
    a, b = (100.0, 60.0, 140.0, 160.0), (104.0, 62.0, 144.0, 162.0)
    frame = _person_frame([(a, (30, 90, 200))])
    linker.assign(frame, 1, [a], [3])
    # Person 3 is still visible: a second detection next to them is a different person.
    assert linker.assign(_person_frame([(a, (30, 90, 200)), (b, (30, 90, 200))]), 2, [a, b], [3, 4]) == [3, 4]
    far = (250.0, 60.0, 290.0, 160.0)
    linker.assign(_person_frame([]), 3, [], [])
    # Both lost; a new detection far from either spot starts its own identity.
    assert linker.assign(_person_frame([(far, (30, 90, 200))]), 4, [far], [9]) == [9]


def test_track_linker_leaves_ambiguous_reappearance_unlinked():
    linker = persons.TrackLinker(sample_fps=2.0)
    left, right = (100.0, 60.0, 140.0, 160.0), (116.0, 60.0, 156.0, 160.0)
    color = (30, 90, 200)
    linker.assign(_person_frame([(left, color), (right, color)]), 1, [left, right], [1, 2])
    linker.assign(_person_frame([]), 2, [], [])
    between = (108.0, 60.0, 148.0, 160.0)
    # Equally close to two lost people with the same clothing: keep it separate, do not guess.
    assert linker.assign(_person_frame([(between, color)]), 3, [between], [5]) == [5]


def test_letterbox_shape_matches_ultralytics_rect_inference_shape():
    assert persons._letterbox_shape(478, 848, 960) == (544, 960)
    assert persons._letterbox_shape(1080, 1920, 960) == (544, 960)
    assert persons._letterbox_shape(576, 704, 960) == (800, 960)


def test_yolo11_models_are_selected_once_for_distinct_pipeline_tasks(monkeypatch):
    loaded = []

    def fake_load(path):
        model = object()
        loaded.append((path, model))
        return model

    monkeypatch.setattr(persons, "_load_yolo", fake_load)
    tracker = PersonTracker()
    phone_detector = persons.PhoneDetector()

    assert settings.yolo_pose_model.name == "yolo11m-pose.pt"
    assert settings.yolo_det_model.name == "yolo11m.pt"
    assert [path for path, _ in loaded] == [settings.yolo_pose_model, settings.yolo_det_model]
    assert tracker.model is loaded[0][1]
    assert phone_detector.model is loaded[1][1]
