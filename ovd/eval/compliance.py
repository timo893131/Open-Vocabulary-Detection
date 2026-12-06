"""
Business-level metric: was every worker without a hard hat flagged?

Unit of recall: a *violation unit*, one per worker without a hard hat.
  - every ground-truth ``person_no_helmet`` box, plus
  - every ground-truth bare head (``no-hardhat``) whose centre lies inside no
    ``person_no_helmet`` box (SHEL5K sometimes labels a head without its body;
    without this, a correct alert on such a head would be scored as a false alarm).

Unit of precision: an *alert*, i.e. a predicted ``no-hardhat`` box at or above the
threshold. Alerts are processed per image in descending score. An alert is assigned
to a still-uncaught violation unit if its centre lies inside that unit's person box,
or it overlaps that unit's head box with IoU >= 0.5 (smallest unit first when several
qualify). Otherwise it is a false alarm: a worker wearing a hat, background, or a
duplicate alert on someone already caught.

Because the assignment is greedy in score order, the outcome of each alert does not
depend on the threshold: raising the threshold only drops the lowest-scored alerts.
So matching runs once and every threshold is read off cumulative sums, the same way
average precision is computed.

Image-level view (does this camera frame need an alarm?): positive if the image has
any violation unit; the image's score is its highest alert score.
"""
import numpy as np

from ovd.eval.detection import iou_matrix

ALERT_CLASS = "no-hardhat"
HEAD_IOU = 0.5


def _inside(box, x, y):
    return box[0] <= x <= box[2] and box[1] <= y <= box[3]


def _area(b):
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def violation_units(gt):
    persons = [b for b, violation in gt.get("persons", []) if violation]
    units = [("person", b) for b in persons]
    for cls, b in gt["boxes"]:
        if cls != "no-hardhat":
            continue
        cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        if not any(_inside(p, cx, cy) for p in persons):
            units.append(("head", b))
    return units


def match_alerts(units, alerts, return_units=False):
    """alerts: [(score, box)] sorted by descending score -> bool array (True = caught a unit).

    With ``return_units`` also returns, per unit, the score of the alert that caught it
    (None if never caught): the unit counts as caught at threshold t iff that score >= t.
    """
    caught = [False] * len(units)
    catch_score = [None] * len(units)
    hits = np.zeros(len(alerts), dtype=bool)
    for a, (_, box) in enumerate(alerts):
        cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        candidates = []
        for u, (kind, ubox) in enumerate(units):
            if caught[u]:
                continue
            if kind == "person":
                ok = _inside(ubox, cx, cy)
            else:
                ok = iou_matrix([box], [ubox])[0, 0] >= HEAD_IOU
            if ok:
                candidates.append((_area(ubox), u))
        if candidates:
            u = min(candidates)[1]
            caught[u] = True
            catch_score[u] = alerts[a][0]
            hits[a] = True
    if return_units:
        return hits, catch_score
    return hits


class ComplianceEval:
    def __init__(self, gts, preds, alert_class=ALERT_CLASS):
        self.images = sorted(gts)
        scores, hits, img_ids, boxes = [], [], [], []
        self.n_units = np.zeros(len(self.images))
        self.img_max_score = np.zeros(len(self.images))
        self.units = []  # (image, kind, box, catch_score) for error analysis
        for i, name in enumerate(self.images):
            units = violation_units(gts[name])
            self.n_units[i] = len(units)
            alerts = sorted(
                ((s, b) for c, s, b in preds.get(name, []) if c == alert_class),
                key=lambda x: -x[0],
            )
            h, catch = match_alerts(units, alerts, return_units=True)
            self.units.extend((name, k, b, c) for (k, b), c in zip(units, catch))
            scores.extend(s for s, _ in alerts)
            boxes.extend(b for _, b in alerts)
            hits.extend(h.tolist())
            img_ids.extend([i] * len(alerts))
            self.img_max_score[i] = alerts[0][0] if alerts else 0.0
        order = np.argsort(-np.asarray(scores, dtype=float), kind="mergesort")
        self.scores = np.asarray(scores, dtype=float)[order]
        self.hits = np.asarray(hits, dtype=bool)[order]
        self.img = np.asarray(img_ids, dtype=int)[order]
        self.alert_boxes = [boxes[j] for j in order]
        self.img_positive = self.n_units > 0

    @property
    def n_images(self):
        return len(self.images)

    def false_alarms(self, thr):
        """[(image, score, box)] of alerts at or above thr that caught nobody."""
        return [(self.images[self.img[j]], float(self.scores[j]), self.alert_boxes[j])
                for j in range(len(self.scores)) if self.scores[j] >= thr and not self.hits[j]]

    def missed_units(self, thr):
        """[(image, kind, box)] of violation units not caught at thr."""
        return [(n, k, b) for n, k, b, c in self.units if c is None or c < thr]

    def person_level(self, thr, weights=None):
        w = np.ones(self.n_images) if weights is None else np.asarray(weights, float)
        keep = self.scores >= thr
        dw = w[self.img[keep]]
        tp = float(np.sum(self.hits[keep] * dw))
        fp = float(np.sum((~self.hits[keep]) * dw))
        n = float(np.dot(self.n_units, w))
        return _prf(tp, fp, n - tp)

    def image_level(self, thr, weights=None):
        w = np.ones(self.n_images) if weights is None else np.asarray(weights, float)
        flagged = self.img_max_score >= thr
        tp = float(np.sum(w[flagged & self.img_positive]))
        fp = float(np.sum(w[flagged & ~self.img_positive]))
        fn = float(np.sum(w[~flagged & self.img_positive]))
        return _prf(tp, fp, fn)

    def curve(self, thresholds=None, level="person"):
        thresholds = np.round(np.linspace(0.01, 0.99, 99), 2) if thresholds is None else thresholds
        fn = self.person_level if level == "person" else self.image_level
        return [dict(threshold=float(t), **fn(t)) for t in thresholds]


def _prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp > 0 else 0.0
    r = tp / (tp + fn) if tp + fn > 0 else 0.0
    f1 = 2 * p * r / (p + r) if p + r > 0 else 0.0
    return {"precision": p, "recall": r, "f1": f1, "tp": tp, "fp": fp, "fn": fn}


def pick_threshold(curve, target_recall=0.90):
    """Highest threshold whose recall still reaches the target (fewest false alarms
    at that recall). If no threshold reaches it, the threshold with the best recall
    (ties: higher precision) is returned and ``reached`` is False."""
    ok = [c for c in curve if c["recall"] >= target_recall]
    if ok:
        best = max(ok, key=lambda c: c["threshold"])
        return {"threshold": best["threshold"], "reached": True}
    best = max(curve, key=lambda c: (c["recall"], c["precision"]))
    return {"threshold": best["threshold"], "reached": False}


def best_f1_threshold(curve):
    return max(curve, key=lambda c: (c["f1"], c["threshold"]))["threshold"]
