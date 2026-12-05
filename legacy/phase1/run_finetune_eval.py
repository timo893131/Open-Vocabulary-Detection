"""
比較零樣本基準跟微調後模型在各天候桶（夜間/雨天/濃霧/黃昏）驗證集上的 mAP@0.5。
濃霧桶沒有微調過的權重（訓練圖片只有 3 張，不足以訓練），維持零樣本基準，
報告裡明確顯示 "–"。
用法：
    python run_finetune_eval.py --images data/bdd100k/images/100k/val \
                                 --labels data/bdd100k/labels/bdd100k_labels_images_val.json \
                                 --n-per-bucket 80
"""
import argparse
from pathlib import Path

from data import load_labels, bucket_images, ground_truth_boxes, TARGET_CLASSES, sample_bucket
from model import OpenVocabDetector
from evaluate import mean_average_precision, format_ap
from visualize import draw_and_save, filter_detections_by_conf

EVAL_BUCKET_NAMES = ["night", "rain", "fog", "dusk"]


def _detect_over_sample(detector, sample, img_dir):
    preds_by_class = {c: [] for c in TARGET_CLASSES}
    per_image_dets = []
    for rec in sample:
        img_path = img_dir / rec["name"]
        if not img_path.exists():
            continue
        dets = detector.predict(str(img_path))
        for cls_name, conf, box in dets:
            if cls_name in preds_by_class:
                preds_by_class[cls_name].append((conf, box))
        per_image_dets.append((rec, dets))
    return preds_by_class, per_image_dets


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True, help="BDD100K 圖片資料夾（跟前幾輪用同一份，100k/val）")
    ap.add_argument("--labels", required=True, help="BDD100K det_20 驗證集 label json")
    ap.add_argument("--n-per-bucket", type=int, default=80, help="每個天候桶取樣幾張，預設跟前幾輪一致才能做頭對頭比較")
    ap.add_argument("--out", default="results_finetune")
    ap.add_argument("--weights", default="yolov8s-worldv2.pt", help="零樣本基準用的權重")
    ap.add_argument("--finetuned-dir", default="runs/finetune", help="run_finetune.py 的輸出目錄")
    ap.add_argument("--conf", type=float, default=0.001, help="評估用門檻（COCO/YOLO-val 慣例的極低值），不是展示用門檻")
    ap.add_argument("--display-conf", type=float, default=0.15, help="範例圖只畫信心分數 >= 這個值的框，不影響 mAP 計算")
    ap.add_argument("--seed", type=int, default=0, help="要跟前幾輪一致，才能保證抽到同一批圖")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    img_dir = Path(args.images)
    finetuned_dir = Path(args.finetuned_dir)

    records = load_labels(args.labels)
    buckets = bucket_images(records)

    baseline_detector = OpenVocabDetector(weights=args.weights, classes=TARGET_CLASSES, conf=args.conf)

    report_rows = []       # (bucket_name, n, mAP_baseline, mAP_finetuned_or_None)
    per_class_rows = []    # (bucket_name, class_name, {baseline: AP, finetuned: AP_or_None})

    for bucket_name in EVAL_BUCKET_NAMES:
        recs = buckets.get(bucket_name, [])
        sample = sample_bucket(recs, args.n_per_bucket, args.seed, bucket_name)

        gts_by_class = {c: [] for c in TARGET_CLASSES}
        for rec in sample:
            if not (img_dir / rec["name"]).exists():
                continue
            for cls_name, box in ground_truth_boxes(rec):
                gts_by_class[cls_name].append(box)

        preds_baseline, results_baseline = _detect_over_sample(baseline_detector, sample, img_dir)
        map_baseline, per_class_baseline = mean_average_precision(preds_baseline, gts_by_class, TARGET_CLASSES)

        checkpoint = finetuned_dir / bucket_name / "weights" / "best.pt"
        results_finetuned = []
        if checkpoint.exists():
            finetuned_detector = OpenVocabDetector(weights=str(checkpoint), classes=TARGET_CLASSES, conf=args.conf)
            preds_finetuned, results_finetuned = _detect_over_sample(finetuned_detector, sample, img_dir)
            map_finetuned, per_class_finetuned = mean_average_precision(preds_finetuned, gts_by_class, TARGET_CLASSES)
        else:
            map_finetuned, per_class_finetuned = None, {c: None for c in TARGET_CLASSES}

        report_rows.append((bucket_name, len(sample), map_baseline, map_finetuned))
        delta_str = f"{map_finetuned - map_baseline:+.3f}" if map_finetuned is not None else "–"
        print(f"[{bucket_name}] n={len(sample)}  baseline={map_baseline:.3f}  finetuned={format_ap(map_finetuned)}  delta={delta_str}")

        for cls_name in TARGET_CLASSES:
            per_class_rows.append((
                bucket_name,
                cls_name,
                {"baseline": per_class_baseline[cls_name], "finetuned": per_class_finetuned[cls_name]},
            ))

        for rec, dets in results_baseline[:2]:
            dets_for_display = filter_detections_by_conf(dets, args.display_conf)
            draw_and_save(img_dir / rec["name"], dets_for_display, out_dir / f"{bucket_name}_baseline_{rec['name']}")
        for rec, dets in results_finetuned[:2]:
            dets_for_display = filter_detections_by_conf(dets, args.display_conf)
            draw_and_save(img_dir / rec["name"], dets_for_display, out_dir / f"{bucket_name}_finetuned_{rec['name']}")

    with open(out_dir / "report.md", "w", encoding="utf-8") as f:
        f.write("| Bucket | #Images | mAP@0.5 (zero-shot) | mAP@0.5 (fine-tuned) | Delta |\n")
        f.write("|---|---|---|---|---|\n")
        for name, n, m_base, m_ft in report_rows:
            delta_str = f"{m_ft - m_base:+.3f}" if m_ft is not None else "–"
            f.write(f"| {name} | {n} | {format_ap(m_base)} | {format_ap(m_ft)} | {delta_str} |\n")
        f.write("\n*fog：訓練圖片僅 3 張，不足以微調，維持零樣本基準（– 表示無微調結果）。*\n")

    with open(out_dir / "report_per_class.md", "w", encoding="utf-8") as f:
        f.write("| Bucket | Class | AP (zero-shot) | AP (fine-tuned) |\n")
        f.write("|---|---|---|---|\n")
        for bucket_name, cls_name, aps in per_class_rows:
            f.write(f"| {bucket_name} | {cls_name} | {format_ap(aps['baseline'])} | {format_ap(aps['finetuned'])} |\n")

    print(f"\n已將對照範例圖與 report.md / report_per_class.md 寫入 {out_dir}/")


if __name__ == "__main__":
    main()
