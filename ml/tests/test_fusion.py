from ml.detectors import EnsembleDetector, MockDetector
from ml.fusion import iou, nms, weighted_box_fusion
from ml.types import Detection


def test_iou():
    assert iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1
    assert iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0
    assert abs(iou((0, 0, 10, 10), (5, 0, 15, 10)) - 1 / 3) < 1e-9


def test_nms_is_per_class():
    dets = [Detection((0, 0, 10, 10), "car", 0.9), Detection((1, 0, 11, 10), "car", 0.8),
            Detection((1, 0, 11, 10), "person", 0.7)]
    out = nms(dets, 0.5)
    assert sorted(d.category for d in out) == ["car", "person"]


def test_wbf_averages_and_penalises_disagreement():
    a = [Detection((0, 0, 10, 10), "car", 0.9)]
    b = [Detection((2, 0, 12, 10), "car", 0.9), Detection((50, 50, 60, 60), "dog", 0.8)]
    out = weighted_box_fusion([a, b], iou_thr=0.5)
    car = next(d for d in out if d.category == "car")
    dog = next(d for d in out if d.category == "dog")
    assert abs(car.bbox_xyxy[0] - 1) < 1e-6 and abs(car.confidence - 0.9) < 1e-6
    assert abs(dog.confidence - 0.4) < 1e-6  # found by 1 of 2 models


class _Fake:
    def __init__(self, name, classes, dets):
        self.name, self.version, self._classes, self._dets = name, name, classes, dets

    def class_names(self, classes):
        return self._classes

    def predict(self, images, classes):
        return [self._dets for _ in images]


def test_ensemble_does_not_penalise_classes_only_one_model_knows():
    coco = _Fake("coco", ["car"], [Detection((0, 0, 10, 10), "car", 0.9)])
    world = _Fake("world", ["car", "tree"], [Detection((0, 0, 10, 10), "car", 0.7),
                                             Detection((30, 30, 40, 40), "tree", 0.6)])
    out = EnsembleDetector([coco, world]).predict([object()], [])[0]
    tree = next(d for d in out if d.category == "tree")
    assert abs(tree.confidence - 0.6) < 1e-6
    assert len([d for d in out if d.category == "car"]) == 1


def test_mock_detector_deterministic():
    from PIL import Image

    img = Image.new("RGB", (100, 80), (10, 200, 30))
    assert MockDetector().predict([img], []) == MockDetector().predict([img], [])


def test_cross_class_suppress_keeps_best_and_records_alternative():
    from ml.fusion import cross_class_suppress

    car = Detection((766, 378, 979, 613), "car", 0.42)
    truck = Detection((765, 380, 980, 611), "truck", 0.41)
    person = Detection((100, 100, 150, 250), "person", 0.9)
    bike_near_person = Detection((95, 150, 160, 260), "bicycle", 0.8)  # overlapping but distinct object
    out = cross_class_suppress([truck, person, car, bike_near_person], 0.85)
    winners = {d.category: alts for d, alts in out}
    assert set(winners) == {"car", "person", "bicycle"}
    assert [a.category for a in winners["car"]] == ["truck"]
