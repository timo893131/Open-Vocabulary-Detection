"""
把 BDD100K 訓練集裡指定天候桶的圖片轉成 YOLO 訓練格式，寫到 yolo_data/<bucket>/。
用法：
    python prepare_yolo_dataset.py --images data/bdd100k/images/100k/train \
                                    --labels data/bdd100k/labels/bdd100k_labels_images_train.json \
                                    --buckets night rain dusk
"""
import argparse
import os
from pathlib import Path

from data import load_labels, bucket_images, TARGET_CLASSES
from yolo_format import to_yolo_label_lines, split_train_val, write_data_yaml

VAL_FRACTION = 0.15


def prepare_bucket(bucket_name, records, img_dir, out_root, seed):
    on_disk = set(os.listdir(img_dir))
    recs = [r for r in records if r["name"] in on_disk]
    train_recs, val_recs = split_train_val(recs, VAL_FRACTION, seed, bucket_name)

    bucket_root = out_root / bucket_name
    for split, split_recs in [("train", train_recs), ("val", val_recs)]:
        img_out = bucket_root / split / "images"
        lbl_out = bucket_root / split / "labels"
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)
        for rec in split_recs:
            src = (img_dir / rec["name"]).resolve()
            dst = img_out / rec["name"]
            if not dst.exists():
                dst.symlink_to(src)
            lines = to_yolo_label_lines(rec, TARGET_CLASSES)
            (lbl_out / (Path(rec["name"]).stem + ".txt")).write_text("\n".join(lines), encoding="utf-8")

    write_data_yaml(bucket_root / "data.yaml", str(bucket_root.resolve()), TARGET_CLASSES)
    return len(train_recs), len(val_recs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True, help="BDD100K 訓練圖片資料夾，例如 100k/train")
    ap.add_argument("--labels", required=True, help="BDD100K det_20 訓練集 label json")
    ap.add_argument("--buckets", nargs="+", default=["night", "rain", "dusk"], help="要準備的天候桶，fog 資料量太少不支援")
    ap.add_argument("--out", default="yolo_data")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    records = load_labels(args.labels)
    buckets = bucket_images(records)
    img_dir = Path(args.images)
    out_root = Path(args.out)

    for bucket_name in args.buckets:
        recs = buckets.get(bucket_name, [])
        n_train, n_val = prepare_bucket(bucket_name, recs, img_dir, out_root, args.seed)
        print(f"[{bucket_name}] train={n_train} val={n_val} -> {out_root / bucket_name / 'data.yaml'}")


if __name__ == "__main__":
    main()
