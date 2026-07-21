"""
端到端 demo：用 YOLO-World 做零樣本開放詞彙偵測，在 BDD100K 的
惡劣天氣子集上依天候/時段分桶評估「訓練域（晴天日間）vs 未見天候域
（夜間/雨天/濃霧/黃昏）」的域泛化表現。

用法：
    python run_demo.py --images /path/to/bdd100k/images/10k/val \
                        --labels /path/to/bdd100k_labels_val.json \
                        --n-per-bucket 30
"""
import argparse
from pathlib import Path

from data import load_labels, bucket_images, ground_truth_boxes, TARGET_CLASSES, summarize, sample_bucket
from model import OpenVocabDetector
from evaluate import mean_average_precision
from visualize import draw_and_save, filter_detections_by_conf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True, help="BDD100K 圖片資料夾")
    ap.add_argument("--labels", required=True, help="BDD100K det_20 label json")
    ap.add_argument("--n-per-bucket", type=int, default=30, help="每個天候桶取樣幾張（快速demo建議30~50）")
    ap.add_argument("--out", default="results", help="輸出資料夾（範例圖 + 報告）")
    ap.add_argument("--weights", default="yolov8s-worldv2.pt")
    ap.add_argument("--conf", type=float, default=0.001, help="評估用門檻（COCO/YOLO-val 慣例的極低值），不是展示用門檻")
    ap.add_argument("--display-conf", type=float, default=0.15, help="範例圖只畫信心分數 >= 這個值的框，不影響 mAP 計算")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    records = load_labels(args.labels)
    buckets = bucket_images(records)

    print("各桶圖片數／標註框數：")
    for name, n_img, n_box in summarize(buckets):
        print(f"  {name:20s}  images={n_img:5d}  boxes={n_box:6d}")

    detector = OpenVocabDetector(weights=args.weights, classes=TARGET_CLASSES, conf=args.conf)
    img_dir = Path(args.images)

    report_rows = []
    for bucket_name, recs in buckets.items():
        sample = sample_bucket(recs, args.n_per_bucket, args.seed, bucket_name)
        preds_by_class = {c: [] for c in TARGET_CLASSES}
        gts_by_class = {c: [] for c in TARGET_CLASSES}

        for i, rec in enumerate(sample):
            img_path = img_dir / rec["name"]
            if not img_path.exists():
                continue
            dets = detector.predict(str(img_path))
            for cls_name, conf, box in dets:
                if cls_name in preds_by_class:
                    preds_by_class[cls_name].append((conf, box))
            for cls_name, box in ground_truth_boxes(rec):
                gts_by_class[cls_name].append(box)

            if i < 3:  # 每桶存幾張範例圖，寫報告時直接用
                dets_for_display = filter_detections_by_conf(dets, args.display_conf)
                draw_and_save(img_path, dets_for_display, out_dir / f"{bucket_name}_{rec['name']}")

        m_ap, per_class = mean_average_precision(preds_by_class, gts_by_class, TARGET_CLASSES)
        report_rows.append((bucket_name, len(sample), m_ap))
        print(f"[{bucket_name}] n={len(sample)}  mAP@0.5={m_ap:.3f}")

    with open(out_dir / "report.md", "w", encoding="utf-8") as f:
        f.write("| Bucket | #Images | mAP@0.5 |\n|---|---|---|\n")
        for name, n, m in report_rows:
            f.write(f"| {name} | {n} | {m:.3f} |\n")

    print(f"\n已將範例圖與 report.md 寫入 {out_dir}/")


if __name__ == "__main__":
    main()
