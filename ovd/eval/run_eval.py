"""
Evaluate one run (one method / one trained model) into a self-contained metrics dict.

Protocol: alert thresholds are chosen on val (highest threshold with person-level
recall >= TARGET_RECALL, and the F1-optimal one), then applied unchanged to test.
Test numbers are never used to choose anything.
"""
from ovd import TARGET_CLASSES
from ovd.config import N_BOOT, TARGET_RECALL, THRESHOLD_GRID
from ovd.eval.bootstrap import bootstrap
from ovd.eval.compliance import ComplianceEval, best_f1_threshold, pick_threshold
from ovd.eval.detection import DetectionEval
from ovd.eval.errors import recall_by_attribute
from ovd.eval.legacy_pooled import pooled_map50


def evaluate_split(gts, preds, classes=TARGET_CLASSES):
    det = DetectionEval(gts, preds, classes)
    comp = ComplianceEval(gts, preds)
    legacy, _ = pooled_map50(gts, preds, classes)
    return det, comp, {
        "n_images": det.n_images,
        "detection": det.summary(),
        "legacy_pooled_map50": legacy,
        "curve_person": comp.curve(THRESHOLD_GRID, "person"),
        "curve_image": comp.curve(THRESHOLD_GRID, "image"),
    }


def evaluate_run(gt_val, preds_val, gt_test, preds_test, n_boot=N_BOOT, seed=0):
    _, _, val = evaluate_split(gt_val, preds_val)
    pick = pick_threshold(val["curve_person"], TARGET_RECALL)
    thresholds = {
        "recall_target": TARGET_RECALL,
        "recall90": pick["threshold"],
        "recall90_reached_on_val": pick["reached"],
        "best_f1": best_f1_threshold(val["curve_person"]),
    }
    det, comp, test = evaluate_split(gt_test, preds_test)
    test["at_threshold"] = {
        name: {"threshold": thresholds[name],
               "person": comp.person_level(thresholds[name]),
               "image": comp.image_level(thresholds[name])}
        for name in ("recall90", "best_f1")
    }
    test["recall_by_attribute"] = recall_by_attribute(comp.units, gt_test, thresholds["recall90"])
    out = {"val": val, "test": test, "thresholds": thresholds}
    if n_boot:
        t90 = thresholds["recall90"]
        n = det.n_images
        out["test_ci"] = {
            "mAP50": bootstrap(lambda w: det.summary(weights=w)["mAP50"], n, n_boot, seed),
            "mAP50_95": bootstrap(lambda w: det.summary(weights=w)["mAP50_95"], n, n_boot, seed),
            "person_recall@recall90": bootstrap(lambda w: comp.person_level(t90, w)["recall"], n, n_boot, seed),
            "person_precision@recall90": bootstrap(lambda w: comp.person_level(t90, w)["precision"], n, n_boot, seed),
            "person_f1@recall90": bootstrap(lambda w: comp.person_level(t90, w)["f1"], n, n_boot, seed),
        }
    return out
