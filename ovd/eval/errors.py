"""
Error-analysis attributes for missed violations and false alarms.

Geometry-only attributes (head size, crowding) need just the labels. Appearance
attributes (brightness, dominant hat colour) take an RGB pixel array, so they run
wherever the images are (Colab) and are unit-tested here on synthetic arrays.
"""
import numpy as np

from ovd.eval.detection import iou_matrix

SIZE_BUCKETS = [(0, 16, "<16px"), (16, 32, "16–32px"), (32, 1e9, "≥32px")]


def short_side(box):
    return float(min(box[2] - box[0], box[3] - box[1]))


def size_bucket(px):
    for lo, hi, name in SIZE_BUCKETS:
        if lo <= px < hi:
            return name
    return SIZE_BUCKETS[-1][2]


def head_of_unit(kind, box, gt):
    """The bare-head box that represents a violation unit (for size statistics)."""
    if kind == "head":
        return box
    heads = [b for c, b in gt["boxes"] if c == "no-hardhat"
             and box[0] <= (b[0] + b[2]) / 2 <= box[2] and box[1] <= (b[1] + b[3]) / 2 <= box[3]]
    if not heads:
        return None
    return min(heads, key=lambda b: (b[1], b[0]))  # topmost head inside the person box


def crowded(box, gt, thr=0.1):
    """True if this person/head overlaps another labelled person (occlusion proxy)."""
    others = [b for b, _ in gt.get("persons", []) if b != box]
    if not others:
        return False
    return bool(iou_matrix([box], others).max() > thr)


def recall_by_attribute(units, gts, thr):
    """units: ComplianceEval.units -> {"size": {bucket: {...}}, "crowded": {...}}."""
    out = {"size": {}, "crowded": {}}
    for name, kind, box, catch in units:
        gt = gts[name]
        caught = catch is not None and catch >= thr
        head = head_of_unit(kind, box, gt)
        sb = size_bucket(short_side(head)) if head is not None else "no head box"
        for group, key in (("size", sb), ("crowded", "crowded" if crowded(box, gt) else "isolated")):
            d = out[group].setdefault(key, {"n": 0, "caught": 0})
            d["n"] += 1
            d["caught"] += int(caught)
    for group in out.values():
        for d in group.values():
            d["recall"] = d["caught"] / d["n"] if d["n"] else None
    return out


def brightness(rgb):
    """Mean luma (0-255) of an RGB uint8 array."""
    rgb = np.asarray(rgb, dtype=float)
    return float(np.mean(0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]))


def dominant_colour(rgb):
    """Coarse colour name of the most common saturated hue, or white/grey/black.

    Hard hats are mostly yellow, white, orange, red or blue; a coarse name is enough
    to ask "are white hats mistaken for bare heads more often?".
    """
    rgb = np.asarray(rgb, dtype=float).reshape(-1, 3) / 255.0
    mx, mn = rgb.max(1), rgb.min(1)
    sat = np.where(mx > 0, (mx - mn) / np.where(mx > 0, mx, 1), 0)
    val = mx
    if len(rgb) == 0:
        return "unknown"
    colourful = (sat > 0.35) & (val > 0.25)
    if colourful.mean() < 0.25:
        v = float(np.median(val))
        return "white" if v > 0.75 else ("black" if v < 0.25 else "grey")
    r, g, b = rgb[colourful].T
    d = (mx - mn)[colourful]
    h = np.where(mx[colourful] == r, ((g - b) / d) % 6,
                 np.where(mx[colourful] == g, (b - r) / d + 2, (r - g) / d + 4)) * 60
    hist, edges = np.histogram(h, bins=12, range=(0, 360))
    hue = (edges[np.argmax(hist)] + 15) % 360
    for lo, hi, name in ((0, 20, "red"), (20, 45, "orange"), (45, 70, "yellow"), (70, 170, "green"),
                         (170, 260, "blue"), (260, 330, "purple"), (330, 361, "red")):
        if lo <= hue < hi:
            return name
    return "unknown"
