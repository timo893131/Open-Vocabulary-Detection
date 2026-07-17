"""
影像前處理消融實驗：比較「原圖」跟「依天候桶配對修復手法後的圖」在夜間/雨天/
濃霧/黃昏四個未見天候桶上的 mAP@0.5 差異。固定用 prompt engineering 實驗裡
表現最好的 plain 類別名稱 prompt（不重測 prompt 變體），只換餵給偵測器的
影像本身，藉此驗證影像層級的前處理修復能不能縮小天候域的表現落差。

PREPROCESS_RECIPES 這個桶名 -> 修復函式的對照表，是未來要接 LLM/VLM 動態
判斷影像退化類型、生成或選擇修復配方的插槽——現在先用寫死的查表，之後
只要替換這個查表邏輯本身，呼叫端完全不用改。

用法：
    python run_preprocess_ablation.py --images data/bdd100k/images/100k/val \
                                       --labels data/bdd100k/labels/bdd100k_labels_images_val.json \
                                       --n-per-bucket 80
"""
import argparse
from pathlib import Path

import cv2

from data import load_labels, bucket_images, ground_truth_boxes, TARGET_CLASSES, sample_bucket
from model import OpenVocabDetector
from evaluate import mean_average_precision, format_ap
from preprocess import identity, PREPROCESS_RECIPES
from visualize import draw_and_save, filter_detections_by_conf


def _detect_over_sample(detector, sample, img_dir, recipe):
    """對一批圖片套用 recipe 前處理後跑偵測。回傳 (preds_by_class, per_image_results)，
    per_image_results 是 [(rec, processed_img, dets), ...]，順序跟 sample 一致，
    供後續視覺化重複使用、避免重複讀圖或重複推論。"""
    preds_by_class = {c: [] for c in TARGET_CLASSES}
    per_image_results = []
    for rec in sample:
        img_path = img_dir / rec["name"]
        if not img_path.exists():
            continue
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        processed = recipe(img)
        dets = detector.predict(processed)
        for cls_name, conf, box in dets:
            if cls_name in preds_by_class:
                preds_by_class[cls_name].append((conf, box))
        per_image_results.append((rec, processed, dets))
    return preds_by_class, per_image_results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True, help="BDD100K 圖片資料夾（跟前幾輪用同一份，例如 100k/val）")
    ap.add_argument("--labels", required=True, help="BDD100K det_20 label json")
    ap.add_argument("--n-per-bucket", type=int, default=80, help="每個天候桶取樣幾張，預設跟前幾輪一致才能做 head-to-head 比較")
    ap.add_argument("--out", default="results_preprocess_ablation", help="輸出資料夾（對照範例圖 + 報告）")
    ap.add_argument("--weights", default="yolov8s-worldv2.pt")
    ap.add_argument("--conf", type=float, default=0.001, help="評估用門檻（COCO/YOLO-val 慣例的極低值），不是展示用門檻")
    ap.add_argument("--display-conf", type=float, default=0.15, help="範例圖只畫信心分數 >= 這個值的框，不影響 mAP 計算")
    ap.add_argument("--seed", type=int, default=0, help="要跟前幾輪一致，才能保證抽到同一批圖")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    img_dir = Path(args.images)

    records = load_labels(args.labels)
    buckets = bucket_images(records)

    # 固定用 plain 類別名稱 prompt（上一輪 prompt 消融實驗裡表現最好的條件），
    # 這裡只比較影像前處理，不重測 prompt 變體。
    detector = OpenVocabDetector(weights=args.weights, classes=TARGET_CLASSES, conf=args.conf)

    report_rows = []  # (bucket_name, n, mAP_raw, mAP_enhanced)
    per_class_rows = []  # (bucket_name, class_name, {raw: AP, enhanced: AP})

    for bucket_name, recipe in PREPROCESS_RECIPES.items():
        recs = buckets.get(bucket_name, [])
        sample = sample_bucket(recs, args.n_per_bucket, args.seed, bucket_name)

        gts_by_class = {c: [] for c in TARGET_CLASSES}
        for rec in sample:
            if not (img_dir / rec["name"]).exists():
                continue
            for cls_name, box in ground_truth_boxes(rec):
                gts_by_class[cls_name].append(box)

        preds_raw, results_raw = _detect_over_sample(detector, sample, img_dir, identity)
        map_raw, per_class_raw = mean_average_precision(preds_raw, gts_by_class, TARGET_CLASSES)

        preds_enhanced, results_enhanced = _detect_over_sample(detector, sample, img_dir, recipe)
        map_enhanced, per_class_enhanced = mean_average_precision(preds_enhanced, gts_by_class, TARGET_CLASSES)

        report_rows.append((bucket_name, len(sample), map_raw, map_enhanced))
        delta = map_enhanced - map_raw
        print(f"[{bucket_name}] n={len(sample)}  raw={map_raw:.3f}  enhanced={map_enhanced:.3f}  delta={delta:+.3f}")

        for cls_name in TARGET_CLASSES:
            per_class_rows.append((
                bucket_name,
                cls_name,
                {"raw": per_class_raw[cls_name], "enhanced": per_class_enhanced[cls_name]},
            ))

        for rec, processed_img, dets in results_raw[:2]:
            dets_for_display = filter_detections_by_conf(dets, args.display_conf)
            draw_and_save(processed_img, dets_for_display, out_dir / f"{bucket_name}_raw_{rec['name']}")
        for rec, processed_img, dets in results_enhanced[:2]:
            dets_for_display = filter_detections_by_conf(dets, args.display_conf)
            draw_and_save(processed_img, dets_for_display, out_dir / f"{bucket_name}_enhanced_{rec['name']}")

    with open(out_dir / "report.md", "w", encoding="utf-8") as f:
        f.write("| Bucket | #Images | mAP@0.5 (raw) | mAP@0.5 (enhanced) | Delta |\n")
        f.write("|---|---|---|---|---|\n")
        for name, n, m_raw, m_enhanced in report_rows:
            delta = m_enhanced - m_raw
            f.write(f"| {name} | {n} | {m_raw:.3f} | {m_enhanced:.3f} | {delta:+.3f} |\n")

    with open(out_dir / "report_per_class.md", "w", encoding="utf-8") as f:
        f.write("| Bucket | Class | AP (raw) | AP (enhanced) |\n")
        f.write("|---|---|---|---|\n")
        for bucket_name, cls_name, aps in per_class_rows:
            f.write(f"| {bucket_name} | {cls_name} | {format_ap(aps['raw'])} | {format_ap(aps['enhanced'])} |\n")

    print(f"\n已將對照範例圖與 report.md / report_per_class.md 寫入 {out_dir}/")


if __name__ == "__main__":
    main()
