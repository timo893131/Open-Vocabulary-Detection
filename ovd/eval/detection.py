"""
COCO-style detection metrics: mAP@0.5 and mAP@0.5:0.95, matched per image.

Why this exists instead of the old ``evaluate.py``: the old evaluator pooled every
prediction and ground-truth box of a class across all images and matched them in one
list, with no image id. A prediction in image A could be scored as a true positive
against a ground-truth box in image B that happened to sit at similar pixel
coordinates. This module matches strictly within each image, and its numbers are
checked against pycocotools in ``tests/test_detection_eval.py``. The old pooled
algorithm is kept verbatim in ``ovd.eval.legacy_pooled`` only to measure how far the
old numbers were off.

Inputs (JSON-friendly):
    gts:   {image: {"boxes": [[cls, [x1, y1, x2, y2]], ...], ...}}
    preds: {image: [[cls, score, [x1, y1, x2, y2]], ...]}

Only images present in ``gts`` are evaluated (an image with no boxes still counts:
its detections are false positives).
"""
import numpy as np

COCO_IOUS = np.round(np.linspace(0.5, 0.95, 10), 2)
COCO_REC_THRS = np.linspace(0.0, 1.0, 101)


def iou_matrix(a, b):
    """IoU between boxes a [N,4] and b [M,4] (x1, y1, x2, y2; no +1 pixel convention,
    the same as pycocotools)."""
    a = np.asarray(a, dtype=float).reshape(-1, 4)
    b = np.asarray(b, dtype=float).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / np.where(union > 0, union, 1), 0.0)


def match_image(det_boxes, gt_boxes, iou_thrs=COCO_IOUS):
    """Greedy COCO matching inside one image for one class.

    det_boxes must already be sorted by descending score. Returns a bool array
    [T, n_det]: True where the detection is a true positive at that IoU threshold.
    Each detection takes the still-unmatched ground truth with the highest IoU at or
    above the threshold (ties go to the later ground truth, as in pycocotools).
    """
    n_det = len(det_boxes)
    tp = np.zeros((len(iou_thrs), n_det), dtype=bool)
    if n_det == 0 or len(gt_boxes) == 0:
        return tp
    ious = iou_matrix(det_boxes, gt_boxes)
    for ti, thr in enumerate(iou_thrs):
        thr = min(thr, 1 - 1e-10)
        taken = np.zeros(len(gt_boxes), dtype=bool)
        for d in range(n_det):
            row = np.where(taken, -1.0, ious[d])
            best = row.max()
            if best < thr:
                continue
            g = len(row) - 1 - int(np.argmax(row[::-1]))  # last index holding the max
            taken[g] = True
            tp[ti, d] = True
    return tp


def _precision_envelope(pr):
    return np.maximum.accumulate(pr[::-1])[::-1]


def ap_from_arrays(tp, fp, n_gt, interp="coco101"):
    """AP from score-sorted cumulative inputs. tp, fp: [n] float (possibly weighted)."""
    if n_gt <= 0:
        return np.nan
    tp_c, fp_c = np.cumsum(tp), np.cumsum(fp)
    if len(tp_c) == 0:
        return 0.0
    rc = tp_c / n_gt
    pr = tp_c / (tp_c + fp_c + np.spacing(1))
    pr = _precision_envelope(pr)
    if interp == "coco101":
        inds = np.searchsorted(rc, COCO_REC_THRS, side="left")
        q = np.zeros(len(COCO_REC_THRS))
        valid = inds < len(pr)
        q[valid] = pr[inds[valid]]
        return float(q.mean())
    if interp == "all_point":
        mrec = np.concatenate([[0.0], rc, [1.0]])
        mpre = np.concatenate([[0.0], pr, [0.0]])
        mpre = _precision_envelope(mpre)
        idx = np.where(mrec[1:] != mrec[:-1])[0] + 1
        return float(np.sum((mrec[idx] - mrec[idx - 1]) * mpre[idx]))
    raise ValueError(interp)


class DetectionEval:
    """Match once, then compute AP for any image weighting (used by the bootstrap)."""

    def __init__(self, gts, preds, classes, iou_thrs=COCO_IOUS, max_dets=100):
        self.images = sorted(gts)
        self.classes = list(classes)
        self.iou_thrs = np.asarray(iou_thrs, dtype=float)
        img_index = {name: i for i, name in enumerate(self.images)}
        self._per_class = {}
        for cls in self.classes:
            scores, img_ids, tps = [], [], []
            n_gt = np.zeros(len(self.images))
            for name in self.images:
                i = img_index[name]
                g = [b for c, b in gts[name]["boxes"] if c == cls]
                n_gt[i] = len(g)
                d = [(s, b) for c, s, b in preds.get(name, []) if c == cls]
                order = np.argsort([-s for s, _ in d], kind="mergesort")[:max_dets]
                d = [d[j] for j in order]
                scores.extend(s for s, _ in d)
                img_ids.extend([i] * len(d))
                tps.append(match_image([b for _, b in d], g, self.iou_thrs))
            tp = np.concatenate(tps, axis=1) if tps else np.zeros((len(self.iou_thrs), 0), bool)
            scores = np.asarray(scores, dtype=float)
            order = np.argsort(-scores, kind="mergesort")
            self._per_class[cls] = {
                "scores": scores[order],
                "img": np.asarray(img_ids, dtype=int)[order],
                "tp": tp[:, order],
                "n_gt": n_gt,
            }

    @property
    def n_images(self):
        return len(self.images)

    def ap_table(self, weights=None, interp="coco101"):
        """[n_classes, n_ious] AP; NaN for a class with no ground truth."""
        w = np.ones(self.n_images) if weights is None else np.asarray(weights, dtype=float)
        out = np.full((len(self.classes), len(self.iou_thrs)), np.nan)
        for k, cls in enumerate(self.classes):
            pc = self._per_class[cls]
            n_gt = float(np.dot(pc["n_gt"], w))
            dw = w[pc["img"]]
            for t in range(len(self.iou_thrs)):
                tp = pc["tp"][t] * dw
                fp = (~pc["tp"][t]) * dw
                out[k, t] = ap_from_arrays(tp, fp, n_gt, interp)
        return out

    def summary(self, weights=None, interp="coco101"):
        table = self.ap_table(weights, interp)
        i50 = int(np.argmin(np.abs(self.iou_thrs - 0.5)))
        per_class = {
            cls: {"AP50": _nan_to_none(table[k, i50]), "AP50_95": _nan_to_none(np.nanmean(table[k]) if not np.all(np.isnan(table[k])) else np.nan)}
            for k, cls in enumerate(self.classes)
        }
        return {
            "mAP50": _nan_to_none(np.nanmean(table[:, i50]) if not np.all(np.isnan(table[:, i50])) else np.nan),
            "mAP50_95": _nan_to_none(np.nanmean(table) if not np.all(np.isnan(table)) else np.nan),
            "per_class": per_class,
        }


def _nan_to_none(x):
    x = float(x)
    return None if np.isnan(x) else x


def evaluate(gts, preds, classes, interp="coco101", max_dets=100):
    return DetectionEval(gts, preds, classes, max_dets=max_dets).summary(interp=interp)
