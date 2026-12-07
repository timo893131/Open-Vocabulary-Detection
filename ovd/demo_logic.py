"""
Pure logic behind the demo (unit-tested): turn detections into a per-person verdict
and an annotated image.

A person is flagged when a ``no-hardhat`` head at or above the threshold has its centre
inside that person's box (the same association rule as the person-level metric in
``ovd.eval.compliance``). A bare head with no detected person around it is still
reported, as its own row.

A person with no head detected at all is "unknown", not "compliant": showing a missed
head as a green box would turn a detector miss into a pass.
"""

STATUS_TEXT = {"violation": "沒戴安全帽", "ok": "有戴安全帽", "unknown": "未偵測到頭部（無法判定）"}
COLOURS = {"ok": (0, 170, 90), "violation": (220, 40, 40), "unknown": (230, 160, 0), "head_ok": (0, 170, 90),
           "head_violation": (220, 40, 40), "other": (37, 125, 224)}


def _centre_in(box, outer):
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    return outer[0] <= cx <= outer[2] and outer[1] <= cy <= outer[3]


def _area(b):
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def _owner(box, persons):
    owners = [p for p in persons if _centre_in(box, p["box"])]
    return min(owners, key=lambda p: _area(p["box"])) if owners else None


def verdicts(dets, threshold, person_threshold=0.3):
    """dets: [[class, score, box]] -> (persons, loose_heads).

    persons: [{"box", "score", "status", "violation", "head_score"}] with status
    "violation" | "ok" | "unknown"; head_score is the highest no-hardhat score inside the
    person (None if none). loose_heads: no-hardhat alerts whose centre lies in no person.
    Heads below ``threshold`` are ignored for both classes.
    """
    persons = [{"box": b, "score": s, "status": "unknown", "violation": False, "head_score": None}
               for c, s, b in dets if c == "person" and s >= person_threshold]
    for c, s, b in dets:
        if c == "hardhat" and s >= threshold and (p := _owner(b, persons)) is not None:
            p["status"] = "ok"
    alerts = sorted(((s, b) for c, s, b in dets if c == "no-hardhat" and s >= threshold), key=lambda x: -x[0])
    loose = []
    for s, b in alerts:
        p = _owner(b, persons)
        if p is None:
            loose.append({"box": b, "score": s})
            continue
        p["violation"], p["status"] = True, "violation"
        p["head_score"] = max(s, p["head_score"] or 0.0)
    return persons, loose


def draw(image, persons, loose, heads=(), extra=()):
    """PIL image -> annotated copy. heads: [[class, score, box]] (hardhat/no-hardhat) to outline;
    extra: [[label, score, box]] drawn in the neutral colour (open-vocabulary tab)."""
    from PIL import ImageDraw

    img = image.convert("RGB").copy()
    d = ImageDraw.Draw(img)
    w = max(2, round(min(img.size) / 250))
    for p in persons:
        col = COLOURS[p["status"]]
        d.rectangle(p["box"], outline=col, width=w)
        tag = {"violation": f"NO HARD HAT {p['head_score'] or 0:.2f}", "ok": "hard hat", "unknown": "head not found"}[p["status"]]
        d.text((p["box"][0] + 3, p["box"][1] + 3), tag, fill=col)
    for c, s, b in heads:
        d.rectangle(b, outline=COLOURS["head_violation" if c == "no-hardhat" else "head_ok"], width=max(1, w - 1))
    for h in loose:
        d.rectangle(h["box"], outline=COLOURS["violation"], width=w)
        d.text((h["box"][0], max(0, h["box"][1] - 12)), f"no hard hat {h['score']:.2f}", fill=COLOURS["violation"])
    for label, s, b in extra:
        d.rectangle(b, outline=COLOURS["other"], width=w)
        d.text((b[0] + 3, b[1] + 3), f"{label} {s:.2f}", fill=COLOURS["other"])
    return img


def summary_rows(persons, loose):
    rows = [[i + 1, STATUS_TEXT[p["status"]], round(p["score"], 2),
             round(p["head_score"], 2) if p["head_score"] is not None else ""] for i, p in enumerate(persons)]
    rows += [[f"頭部 {i + 1}", "沒戴安全帽（未偵測到人體框）", "", round(h["score"], 2)] for i, h in enumerate(loose)]
    return rows
