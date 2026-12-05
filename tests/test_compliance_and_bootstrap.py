import numpy as np
import pytest

from ovd.eval.bootstrap import bootstrap, mean_std, paired_bootstrap_delta
from ovd.eval.compliance import ComplianceEval, best_f1_threshold, pick_threshold, violation_units
from ovd.eval.detection import DetectionEval

VIOLATOR = [0, 0, 100, 300]
WEARER = [200, 0, 300, 300]
ORPHAN_HEAD = [400, 10, 430, 40]   # bare head with no person box around it


def _gt():
    return {
        "img1": {
            "boxes": [["no-hardhat", [30, 10, 60, 40]], ["hardhat", [230, 10, 260, 40]], ["no-hardhat", ORPHAN_HEAD]],
            "persons": [[VIOLATOR, True], [WEARER, False]],
        },
        "img2": {"boxes": [["hardhat", [10, 10, 40, 40]]], "persons": [[[0, 0, 80, 200], False]]},
    }


def test_violation_units_include_orphan_heads_only():
    units = violation_units(_gt()["img1"])
    assert units == [("person", VIOLATOR), ("head", ORPHAN_HEAD)]


def test_person_level_counts():
    preds = {
        "img1": [
            ["no-hardhat", 0.9, [32, 12, 58, 38]],    # inside the violator -> TP
            ["no-hardhat", 0.8, [35, 15, 55, 35]],    # duplicate on the same person -> FP
            ["no-hardhat", 0.7, [232, 12, 258, 38]],  # on the worker wearing a hat -> FP
            ["no-hardhat", 0.6, [401, 11, 429, 39]],  # orphan head, IoU >= 0.5 -> TP
            ["hardhat", 0.99, [230, 10, 260, 40]],    # not an alert
        ],
        "img2": [["no-hardhat", 0.3, [10, 10, 40, 40]]],  # false alarm on a compliant image
    }
    ev = ComplianceEval(_gt(), preds)
    r = ev.person_level(0.5)
    assert (r["tp"], r["fp"], r["fn"]) == (2, 2, 0)
    r = ev.person_level(0.85)
    assert (r["tp"], r["fp"], r["fn"]) == (1, 0, 1)
    img = ev.image_level(0.25)
    assert (img["tp"], img["fp"], img["fn"]) == (1, 1, 0)
    img = ev.image_level(0.5)
    assert (img["tp"], img["fp"], img["fn"]) == (1, 0, 0)


def test_threshold_pickers():
    curve = [
        {"threshold": 0.1, "recall": 0.95, "precision": 0.3, "f1": 0.45},
        {"threshold": 0.3, "recall": 0.91, "precision": 0.5, "f1": 0.65},
        {"threshold": 0.5, "recall": 0.70, "precision": 0.8, "f1": 0.75},
    ]
    assert pick_threshold(curve, 0.9) == {"threshold": 0.3, "reached": True}
    assert pick_threshold(curve, 0.99) == {"threshold": 0.1, "reached": False}
    assert best_f1_threshold(curve) == 0.5


def test_bootstrap_ci_contains_point_and_is_deterministic():
    gts = {f"i{k}": {"boxes": [["person", [0, 0, 10, 10]]]} for k in range(30)}
    preds = {f"i{k}": [["person", 0.5 + k / 100, [0, 0, 10, 10] if k % 3 else [50, 50, 60, 60]]] for k in range(30)}
    ev = DetectionEval(gts, preds, ["person"])
    fn = lambda w: ev.summary(weights=w)["mAP50"]  # noqa: E731
    a = bootstrap(fn, ev.n_images, n_boot=200, seed=1)
    b = bootstrap(fn, ev.n_images, n_boot=200, seed=1)
    assert a == b
    assert a["ci_low"] <= a["value"] <= a["ci_high"]
    d = paired_bootstrap_delta(fn, fn, ev.n_images, n_boot=50)
    assert d["delta"] == 0 and d["ci_low"] == 0 and d["ci_high"] == 0


def test_mean_std():
    assert mean_std([0.1, 0.3, None]) == pytest.approx({"mean": 0.2, "std": np.std([0.1, 0.3], ddof=1), "n": 2})
    assert mean_std([]) == {"mean": None, "std": None, "n": 0}
