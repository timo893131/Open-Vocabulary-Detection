import json

import numpy as np
import pytest

from ovd.eval.detection import DetectionEval, evaluate, iou_matrix, match_image
from ovd.eval.legacy_pooled import pooled_map50

CLASSES = ["person", "hardhat", "no-hardhat"]


def _random_case(seed, n_images=40):
    rng = np.random.default_rng(seed)
    gts, preds = {}, {}
    for i in range(n_images):
        name = f"img{i}.png"
        boxes, dets = [], []
        for _ in range(rng.integers(0, 8)):
            cls = CLASSES[rng.integers(0, 3)]
            x, y = rng.uniform(0, 300, 2)
            w, h = rng.uniform(10, 100, 2)
            box = [x, y, x + w, y + h]
            boxes.append([cls, box])
            if rng.random() < 0.8:  # a jittered true-ish detection
                j = rng.normal(0, 6, 4)
                xs = sorted((box[0] + j[0], box[2] + j[2]))
                ys = sorted((box[1] + j[1], box[3] + j[3]))
                dets.append([cls, float(rng.random()), [xs[0], ys[0], xs[1], ys[1]]])
        for _ in range(rng.integers(0, 6)):  # pure false positives
            x, y = rng.uniform(0, 300, 2)
            w, h = rng.uniform(10, 100, 2)
            dets.append([CLASSES[rng.integers(0, 3)], float(rng.random()), [x, y, x + w, y + h]])
        gts[name] = {"boxes": boxes}
        preds[name] = dets
    return gts, preds


def _pycocotools_stats(gts, preds):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    images = sorted(gts)
    cat = {c: i + 1 for i, c in enumerate(CLASSES)}
    ann, ann_id = [], 1
    for i, name in enumerate(images):
        for cls, (x1, y1, x2, y2) in gts[name]["boxes"]:
            ann.append({"id": ann_id, "image_id": i + 1, "category_id": cat[cls],
                        "bbox": [x1, y1, x2 - x1, y2 - y1], "area": (x2 - x1) * (y2 - y1), "iscrowd": 0})
            ann_id += 1
    coco = COCO()
    coco.dataset = {"images": [{"id": i + 1} for i in range(len(images))],
                    "categories": [{"id": v, "name": k} for k, v in cat.items()],
                    "annotations": ann}
    coco.createIndex()
    dets = [{"image_id": i + 1, "category_id": cat[c], "score": s, "bbox": [b[0], b[1], b[2] - b[0], b[3] - b[1]]}
            for i, name in enumerate(images) for c, s, b in preds[name]]
    cd = coco.loadRes(dets)
    ev = COCOeval(coco, cd, "bbox")
    ev.params.areaRng = [[0, 1e10]]
    ev.params.areaRngLbl = ["all"]
    ev.params.maxDets = [100]
    ev.evaluate()
    ev.accumulate()
    p = ev.eval["precision"][:, :, :, 0, 0]  # [T, R, K]
    map50_95 = float(np.mean(p[p > -1]))
    p50 = p[0]
    map50 = float(np.mean(p50[p50 > -1]))
    return map50, map50_95


@pytest.mark.parametrize("seed", range(10))
def test_matches_pycocotools(seed):
    pytest.importorskip("pycocotools")
    gts, preds = _random_case(seed)
    ours = evaluate(gts, preds, CLASSES)
    ref50, ref50_95 = _pycocotools_stats(gts, preds)
    assert ours["mAP50"] == pytest.approx(ref50, abs=1e-6)
    assert ours["mAP50_95"] == pytest.approx(ref50_95, abs=1e-6)


def test_predictions_never_match_ground_truth_in_another_image():
    # image A has a person GT, image B has a prediction at the same coordinates
    gts = {"a.png": {"boxes": [["person", [0, 0, 10, 10]]]}, "b.png": {"boxes": []}}
    preds = {"b.png": [["person", 0.9, [0, 0, 10, 10]]]}
    assert evaluate(gts, preds, ["person"])["mAP50"] == 0.0
    # the old pooled evaluator counts it as a perfect hit -- the bug this module fixes
    m_ap, _ = pooled_map50(gts, preds, ["person"])
    assert m_ap == pytest.approx(1.0)


def test_one_gt_one_match():
    tp = match_image([[0, 0, 10, 10], [0, 0, 10, 10]], [[0, 0, 10, 10]], [0.5])
    assert tp.tolist() == [[True, False]]  # the duplicate is a false positive


def test_class_without_gt_is_excluded_and_perfect_case():
    gts = {"a": {"boxes": [["person", [0, 0, 10, 10]]]}}
    preds = {"a": [["person", 0.9, [0, 0, 10, 10]], ["hardhat", 0.8, [50, 50, 60, 60]]]}
    s = evaluate(gts, preds, CLASSES)
    assert s["mAP50"] == pytest.approx(1.0) and s["mAP50_95"] == pytest.approx(1.0)
    assert s["per_class"]["hardhat"]["AP50"] is None


def test_weights_equal_duplicated_images():
    gts, preds = _random_case(7, n_images=10)
    ev = DetectionEval(gts, preds, CLASSES)
    w = np.array([2, 0, 1, 1, 3, 0, 1, 1, 1, 0])
    dup_g, dup_p = {}, {}
    for i, name in enumerate(sorted(gts)):
        for k in range(w[i]):
            dup_g[f"{name}#{k}"] = gts[name]
            dup_p[f"{name}#{k}"] = preds[name]
    # duplicated images interleave ties differently, so compare all-point AP loosely
    a = ev.summary(weights=w)["mAP50"]
    b = evaluate(dup_g, dup_p, CLASSES)["mAP50"]
    assert a == pytest.approx(b, abs=0.02)


def test_iou_matrix():
    m = iou_matrix([[0, 0, 10, 10]], [[5, 0, 15, 10], [20, 20, 30, 30]])
    assert m[0, 0] == pytest.approx(50 / 150) and m[0, 1] == 0


def test_all_point_single_image_equals_legacy():
    gts = {"a": {"boxes": [["person", [0, 0, 10, 10]], ["person", [20, 0, 30, 10]]]}}
    preds = {"a": [["person", 0.9, [0, 0, 10, 10]], ["person", 0.8, [50, 0, 60, 10]], ["person", 0.7, [20, 0, 30, 10]]]}
    new = evaluate(gts, preds, ["person"], interp="all_point")["mAP50"]
    old, _ = pooled_map50(gts, preds, ["person"])
    assert new == pytest.approx(old)
    json.dumps(evaluate(gts, preds, ["person"]))  # summary is JSON-serialisable
