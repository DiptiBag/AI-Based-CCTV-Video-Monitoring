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
