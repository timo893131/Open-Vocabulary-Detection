"""
VLM 動態 prompt 消融實驗：比較「固定用 plain 類別名稱」跟「VLM 逐張圖片生成
場景描述、套進偵測 prompt」這兩種條件在四個天候桶（夜間/雨天/濃霧/黃昏）上的
mAP@0.5 差異。跟前幾輪的天候樣板消融不同，VLM 描述是每張圖片各自生成，真正
做到影像內容層級的細粒度，而不是每個桶共用同一句固定樣板。

用法：
    python run_vlm_prompt_ablation.py --images data/bdd100k/images/100k/val \
                                       --labels data/bdd100k/labels/bdd100k_labels_images_val.json \
                                       --n-per-bucket 80
"""
import argparse
from pathlib import Path

from data import load_labels, bucket_images, ground_truth_boxes, TARGET_CLASSES, sample_bucket
from model import OpenVocabDetector
from evaluate import mean_average_precision, format_ap
from visualize import draw_and_save, filter_detections_by_conf
from vlm_prompt import VLMPromptGenerator, build_vlm_prompts

EVAL_BUCKET_NAMES = ["night", "rain", "fog", "dusk"]


def _detect_plain(detector, sample, img_dir):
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


def _detect_vlm_dynamic(detector, vlm, sample, img_dir):
    preds_by_class = {c: [] for c in TARGET_CLASSES}
    per_image_dets = []
    descriptions = {}
    for rec in sample:
        img_path = img_dir / rec["name"]
        if not img_path.exists():
            continue
        description = vlm.describe(str(img_path))
        classes, prompt_map = build_vlm_prompts(description, TARGET_CLASSES)
        detector.set_classes(classes, prompt_map=prompt_map)
        dets = detector.predict(str(img_path))
        for cls_name, conf, box in dets:
            if cls_name in preds_by_class:
                preds_by_class[cls_name].append((conf, box))
        per_image_dets.append((rec, dets))
        descriptions[rec["name"]] = description
    return preds_by_class, per_image_dets, descriptions


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True, help="BDD100K 圖片資料夾（跟前幾輪用同一份，100k/val）")
    ap.add_argument("--labels", required=True, help="BDD100K det_20 驗證集 label json")
    ap.add_argument("--n-per-bucket", type=int, default=80, help="每個天候桶取樣幾張，預設跟前幾輪一致才能做頭對頭比較")
    ap.add_argument("--out", default="results_vlm_prompt_ablation")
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

    detector = OpenVocabDetector(weights=args.weights, classes=TARGET_CLASSES, conf=args.conf)
    vlm = VLMPromptGenerator()

    report_rows = []       # (bucket_name, n, mAP_plain, mAP_vlm)
    per_class_rows = []    # (bucket_name, class_name, {plain: AP, vlm: AP})

    for bucket_name in EVAL_BUCKET_NAMES:
        recs = buckets.get(bucket_name, [])
        sample = sample_bucket(recs, args.n_per_bucket, args.seed, bucket_name)

        gts_by_class = {c: [] for c in TARGET_CLASSES}
        for rec in sample:
            if not (img_dir / rec["name"]).exists():
                continue
            for cls_name, box in ground_truth_boxes(rec):
                gts_by_class[cls_name].append(box)

        # 每個桶開始跑 plain 條件前，明確重設回 TARGET_CLASSES——上一個桶的
        # vlm-dynamic 條件跑到最後，偵測器會停在「最後一張圖片專屬」的動態
        # prompt 上，不重設的話這個桶的 plain 條件會悄悄用到上一桶最後一張圖
        # 的殘留 prompt，而不是真正的 plain 基準。
        detector.set_classes(TARGET_CLASSES)
        preds_plain, results_plain = _detect_plain(detector, sample, img_dir)
        map_plain, per_class_plain = mean_average_precision(preds_plain, gts_by_class, TARGET_CLASSES)

        preds_vlm, results_vlm, descriptions = _detect_vlm_dynamic(detector, vlm, sample, img_dir)
        map_vlm, per_class_vlm = mean_average_precision(preds_vlm, gts_by_class, TARGET_CLASSES)

        report_rows.append((bucket_name, len(sample), map_plain, map_vlm))
        delta = map_vlm - map_plain
        print(f"[{bucket_name}] n={len(sample)}  plain={map_plain:.3f}  vlm={map_vlm:.3f}  delta={delta:+.3f}")

        for cls_name in TARGET_CLASSES:
            per_class_rows.append((
                bucket_name,
                cls_name,
                {"plain": per_class_plain[cls_name], "vlm": per_class_vlm[cls_name]},
            ))

        for rec, dets in results_plain[:2]:
            dets_for_display = filter_detections_by_conf(dets, args.display_conf)
            draw_and_save(img_dir / rec["name"], dets_for_display, out_dir / f"{bucket_name}_plain_{rec['name']}")
        for rec, dets in results_vlm[:2]:
            dets_for_display = filter_detections_by_conf(dets, args.display_conf)
            draw_and_save(img_dir / rec["name"], dets_for_display, out_dir / f"{bucket_name}_vlm_{rec['name']}")
            desc = descriptions.get(rec["name"], "")
            (out_dir / f"{bucket_name}_vlm_{rec['name']}.txt").write_text(desc, encoding="utf-8")

    with open(out_dir / "report.md", "w", encoding="utf-8") as f:
        f.write("| Bucket | #Images | mAP@0.5 (plain) | mAP@0.5 (vlm-dynamic) | Delta |\n")
        f.write("|---|---|---|---|---|\n")
        for name, n, m_plain, m_vlm in report_rows:
            delta = m_vlm - m_plain
            f.write(f"| {name} | {n} | {m_plain:.3f} | {m_vlm:.3f} | {delta:+.3f} |\n")
        f.write(
            "\n*註：plain 條件每個桶只呼叫一次 `set_classes()`，"
            "vlm-dynamic 條件則是每張圖片各呼叫一次（重新編碼該圖片專屬的 prompt）——"
            "這是本實驗刻意的設計，比較的是 mAP，不是耗時。*\n"
        )

    with open(out_dir / "report_per_class.md", "w", encoding="utf-8") as f:
        f.write("| Bucket | Class | AP (plain) | AP (vlm-dynamic) |\n")
        f.write("|---|---|---|---|\n")
        for bucket_name, cls_name, aps in per_class_rows:
            f.write(f"| {bucket_name} | {cls_name} | {format_ap(aps['plain'])} | {format_ap(aps['vlm'])} |\n")

    print(f"\n已將對照範例圖與 report.md / report_per_class.md 寫入 {out_dir}/")


if __name__ == "__main__":
    main()
