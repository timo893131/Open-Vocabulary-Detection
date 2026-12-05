"""
The evaluator used for every Phase 1 number and for Phase 2 Round 1, kept verbatim
(``iou`` / ``average_precision`` / ``mean_average_precision`` below are copied from
the old ``evaluate.py``) so the bias it introduced can be measured.

Its flaw: predictions and ground truth of a class are pooled across all images with
no image id, so a prediction can be matched to a ground-truth box from a different
image. Use ``ovd.eval.detection`` for any new number.
"""
def iou(box_a, box_b):
    xa1, ya1, xa2, ya2 = box_a
    xb1, yb1, xb2, yb2 = box_b
    ix1, iy1 = max(xa1, xb1), max(ya1, yb1)
    ix2, iy2 = min(xa2, xb2), min(ya2, yb2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    area_a = max(0, xa2 - xa1) * max(0, ya2 - ya1)
    area_b = max(0, xb2 - xb1) * max(0, yb2 - yb1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def _cumsum(xs):
    out, s = [], 0
    for x in xs:
        s += x
        out.append(s)
    return out


def average_precision(preds, gts, iou_thresh=0.5):
    """
    preds: [(confidence, box), ...]  單一類別、單一桶內所有預測
    gts:   [box, ...]                同一類別、同一桶內所有標註框
    回傳 all-point interpolation 的 AP（COCO 風格）。
    """
    if not gts:
        return None  # 這個桶裡沒有這個類別的標註，不列入平均

    preds = sorted(preds, key=lambda p: -p[0])
    matched = [False] * len(gts)
    tp = [0] * len(preds)
    fp = [0] * len(preds)

    for i, (_, pbox) in enumerate(preds):
        best_iou, best_j = 0.0, -1
        for j, gbox in enumerate(gts):
            if matched[j]:
                continue
            v = iou(pbox, gbox)
            if v > best_iou:
                best_iou, best_j = v, j
        if best_iou >= iou_thresh and best_j >= 0:
            tp[i] = 1
            matched[best_j] = True
        else:
            fp[i] = 1

    tp_cum = _cumsum(tp)
    fp_cum = _cumsum(fp)
    n_gt = len(gts)
    recalls = [t / n_gt for t in tp_cum]
    precisions = [t / (t + f) if (t + f) else 0.0 for t, f in zip(tp_cum, fp_cum)]

    mrec = [0.0] + recalls + [1.0]
    mpre = [0.0] + precisions + [0.0]
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])

    ap = 0.0
    for i in range(1, len(mrec)):
        if mrec[i] != mrec[i - 1]:
            ap += (mrec[i] - mrec[i - 1]) * mpre[i]
    return ap


def mean_average_precision(all_preds, all_gts, classes):
    """
    all_preds: dict[class] -> [(confidence, box), ...]  （單一桶內彙總）
    all_gts:   dict[class] -> [box, ...]                 （單一桶內彙總）
    回傳 (mAP, 各類別 AP dict)。沒有標註的類別不計入平均。
    """
    aps = {}
    for c in classes:
        aps[c] = average_precision(all_preds.get(c, []), all_gts.get(c, []))
    valid = [v for v in aps.values() if v is not None]
    m_ap = sum(valid) / len(valid) if valid else 0.0
    return m_ap, aps


def format_ap(value):
    """AP 值格式化：沒有 GT 時 average_precision() 回傳 None，統一顯示成 "–"。"""
    return f"{value:.3f}" if value is not None else "–"


def pooled_map50(gts, preds, classes):
    """Old metric on the new JSON formats: pool boxes per class across images."""
    all_preds = {c: [] for c in classes}
    all_gts = {c: [] for c in classes}
    for name, g in gts.items():
        for cls, box in g["boxes"]:
            if cls in all_gts:
                all_gts[cls].append(box)
        for cls, score, box in preds.get(name, []):
            if cls in all_preds:
                all_preds[cls].append((score, box))
    return mean_average_precision(all_preds, all_gts, classes)
