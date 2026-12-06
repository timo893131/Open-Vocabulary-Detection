"""SHEL5K records -> Ultralytics YOLO training layout (pure logic + file writing)."""
from pathlib import Path

from ovd import TARGET_CLASSES


def to_yolo_lines(record, classes=TARGET_CLASSES):
    """Record -> ["cls cx cy w h", ...], normalised by that image's own size
    (SHEL5K images are not one fixed resolution), clipped to the image."""
    w, h = record["width"], record["height"]
    lines = []
    for cls, (x1, y1, x2, y2) in record["boxes"]:
        if cls not in classes:
            continue
        x1, x2 = sorted((min(max(x1, 0.0), w), min(max(x2, 0.0), w)))
        y1, y2 = sorted((min(max(y1, 0.0), h), min(max(y2, 0.0), h)))
        if x2 - x1 <= 0 or y2 - y1 <= 0:
            continue
        lines.append(
            f"{classes.index(cls)} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} "
            f"{(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}"
        )
    return lines


def data_yaml_text(root, classes=TARGET_CLASSES):
    names = "\n".join(f"  {i}: {c}" for i, c in enumerate(classes))
    return f"path: {root}\ntrain: train/images\nval: val/images\nnames:\n{names}\n"


def export(records_by_name, splits, image_dir, out_root, classes=TARGET_CLASSES):
    """Write ``out_root/{train,val}/{images,labels}`` + ``data.yaml``.

    splits: {"train": [names], "val": [names]}. Images are symlinked, not copied.
    """
    out_root = Path(out_root)
    for split, names in splits.items():
        img_out = out_root / split / "images"
        lbl_out = out_root / split / "labels"
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)
        for name in names:
            dst = img_out / name
            if not dst.exists():
                dst.symlink_to((Path(image_dir) / name).resolve())
            lines = to_yolo_lines(records_by_name[name], classes)
            (lbl_out / f"{Path(name).stem}.txt").write_text("\n".join(lines), encoding="utf-8")
    yaml_path = out_root / "data.yaml"
    yaml_path.write_text(data_yaml_text(out_root.resolve(), classes), encoding="utf-8")
    return yaml_path
