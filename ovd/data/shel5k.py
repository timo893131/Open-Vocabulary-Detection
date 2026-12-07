"""
SHEL5K loader (Pascal VOC XML).

SHEL5K has six native classes. Detection uses three of them, remapped:

    head_with_helmet   -> hardhat      (a head wearing a hard hat)
    head               -> no-hardhat   (a bare head)
    person_with_helmet -> person
    person_no_helmet   -> person

``helmet`` (the hat object alone), ``face`` and an undocumented native ``person``
class (8 instances) are dropped.

The person-level split (with / without helmet) is kept separately in
``record["persons"]``: it is the ground truth for the compliance metric
(was every person without a hard hat flagged?), which mAP alone does not answer.
"""
import xml.etree.ElementTree as ET
from pathlib import Path

from ovd import TARGET_CLASSES  # noqa: F401  (re-exported for callers)

CLASS_REMAP = {
    "head_with_helmet": "hardhat",
    "head": "no-hardhat",
    "person_with_helmet": "person",
    "person_no_helmet": "person",
}

PERSON_VIOLATION = {"person_with_helmet": False, "person_no_helmet": True}


def parse_voc(xml_path):
    """One VOC XML -> record dict.

    {"name", "width", "height",
     "boxes":   [(class, [x1, y1, x2, y2]), ...]      # remapped detection classes
     "persons": [([x1, y1, x2, y2], violation), ...]}  # person-level compliance GT
    """
    root = ET.parse(xml_path).getroot()
    size = root.find("size")
    rec = {
        "name": root.findtext("filename"),
        "width": int(size.findtext("width")),
        "height": int(size.findtext("height")),
        "boxes": [],
        "persons": [],
    }
    for obj in root.findall("object"):
        native = obj.findtext("name")
        bnd = obj.find("bndbox")
        box = [float(bnd.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax")]
        mapped = CLASS_REMAP.get(native)
        if mapped is not None:
            rec["boxes"].append((mapped, box))
        if native in PERSON_VIOLATION:
            rec["persons"].append((box, PERSON_VIOLATION[native]))
    return rec


def load_labels(labels_dir):
    """Parse every ``*.xml`` under ``labels_dir`` (sorted by file name)."""
    return [parse_voc(p) for p in sorted(Path(labels_dir).glob("*.xml"))]


def to_gt_json(records):
    """Compact, JSON-serialisable ground truth used by the offline metrics."""
    return {
        r["name"]: {
            "width": r["width"],
            "height": r["height"],
            "boxes": [[c, b] for c, b in r["boxes"]],
            "persons": [[b, v] for b, v in r["persons"]],
        }
        for r in records
    }
