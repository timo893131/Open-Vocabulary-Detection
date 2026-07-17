"""
Prompt engineering 對照實驗：比較「純類別名稱」跟「天候描述 prompt」在夜間/
雨天/濃霧/黃昏四個未見天候桶上的 mAP@0.5 差異。同一批抽樣圖片、同一份
ground truth，只換偵測時給模型的文字提示，藉此驗證開放詞彙偵測器對 prompt
措辭的敏感度——這正是 YOLO-World 用 CLIP 文字編碼器把提示詞轉成零樣本分類器
這個機制的直接體現。

用法：
    python run_prompt_ablation.py --images data/bdd100k/images/100k/val \
                                   --labels data/bdd100k/labels/bdd100k_labels_images_val.json \
                                   --n-per-bucket 80
"""
import argparse
from pathlib import Path

import torch

from data import load_labels, bucket_images, ground_truth_boxes, TARGET_CLASSES, sample_bucket
from model import OpenVocabDetector
from evaluate import mean_average_precision
from visualize import draw_and_save

WEATHER_PROMPT_TEMPLATES = {
    "night": "{cls} at night",
    "rain": "{cls} in the rain",
    "fog": "{cls} in fog",
    "dusk": "{cls} at dusk",
}


def _detect_over_sample(detector, sample, img_dir):
    """對一批圖片跑目前 detector 設定的類別。回傳 (preds_by_class, per_image_dets)，
    per_image_dets 是 [(rec, dets), ...]，順序跟 sample 一致，供後續視覺化重複
    使用、避免對同一張圖重複推論兩次。"""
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
    ap.add_argument("--images", required=True, help="BDD100K 圖片資料夾（跟 Phase 4 用同一份，例如 100k/val）")
    ap.add_argument("--labels", required=True, help="BDD100K det_20 label json")
    ap.add_argument("--n-per-bucket", type=int, default=80, help="每個天候桶取樣幾張，預設跟 Phase 4 一致才能做 head-to-head 比較")
    ap.add_argument("--out", default="results_prompt_ablation", help="輸出資料夾（對照範例圖 + 報告）")
    ap.add_argument("--weights", default="yolov8s-worldv2.pt")
    ap.add_argument("--conf", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=0, help="要跟 Phase 4 一致，才能保證抽到同一批圖")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    img_dir = Path(args.images)

    records = load_labels(args.labels)
    buckets = bucket_images(records)

    detector = OpenVocabDetector(weights=args.weights, conf=args.conf)
    # 這支腳本會在同一個 detector 上反覆呼叫 set_classes()（plain/weather 交替）。
    # ultralytics YOLO-World 在第一次 predict() 時才會把主模型搬到 GPU，但
    # set_classes() 內部快取的 CLIP 文字編碼器如果是在那之前建立的，會留在
    # CPU 上，導致之後再次呼叫 set_classes() 時 CPU/GPU tensor 不一致而噴錯。
    # 在第一次呼叫 set_classes()／predict() 之前就把整個模型搬到目標裝置，
    # 兩者才會從一開始就同裝置，avoid this device-mismatch crash across
    # repeated set_classes() calls.
    detector.model.to("cuda" if torch.cuda.is_available() else "cpu")

    report_rows = []
    for bucket_name, template in WEATHER_PROMPT_TEMPLATES.items():
        recs = buckets.get(bucket_name, [])
        sample = sample_bucket(recs, args.n_per_bucket, args.seed, bucket_name)

        gts_by_class = {c: [] for c in TARGET_CLASSES}
        for rec in sample:
            for cls_name, box in ground_truth_boxes(rec):
                gts_by_class[cls_name].append(box)

        # --- plain prompt（跟 Phase 4 baseline 相同的類別字串） ---
        detector.set_classes(TARGET_CLASSES)
        preds_plain, dets_plain_by_img = _detect_over_sample(detector, sample, img_dir)
        map_plain, _ = mean_average_precision(preds_plain, gts_by_class, TARGET_CLASSES)

        # --- weather prompt ---
        weather_classes = [template.format(cls=c) for c in TARGET_CLASSES]
        prompt_map = {template.format(cls=c): c for c in TARGET_CLASSES}
        detector.set_classes(weather_classes, prompt_map=prompt_map)
        preds_weather, dets_weather_by_img = _detect_over_sample(detector, sample, img_dir)
        map_weather, _ = mean_average_precision(preds_weather, gts_by_class, TARGET_CLASSES)

        report_rows.append((bucket_name, len(sample), map_plain, map_weather))
        print(
            f"[{bucket_name}] n={len(sample)}  mAP plain={map_plain:.3f}  "
            f"weather={map_weather:.3f}  delta={map_weather - map_plain:+.3f}"
        )

        for rec, dets in dets_plain_by_img[:2]:
            draw_and_save(img_dir / rec["name"], dets, out_dir / f"{bucket_name}_plain_{rec['name']}")
        for rec, dets in dets_weather_by_img[:2]:
            draw_and_save(img_dir / rec["name"], dets, out_dir / f"{bucket_name}_weather_{rec['name']}")

    with open(out_dir / "report.md", "w", encoding="utf-8") as f:
        f.write("| Bucket | #Images | mAP@0.5 (plain) | mAP@0.5 (weather prompt) | Delta |\n")
        f.write("|---|---|---|---|---|\n")
        for name, n, m_plain, m_weather in report_rows:
            f.write(f"| {name} | {n} | {m_plain:.3f} | {m_weather:.3f} | {m_weather - m_plain:+.3f} |\n")

    print(f"\n已將對照範例圖與 report.md 寫入 {out_dir}/")


if __name__ == "__main__":
    main()
