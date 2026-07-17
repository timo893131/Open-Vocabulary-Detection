"""
Prompt engineering 對照實驗：比較「純類別名稱」、「天候描述 prompt」、「CLIP
標準前綴 + 天候描述」三種條件，在夜間/雨天/濃霧/黃昏四個未見天候桶上的
mAP@0.5 差異。同一批抽樣圖片、同一份 ground truth，只換偵測時給模型的文字
提示，藉此驗證開放詞彙偵測器對 prompt 措辭的敏感度——這正是 YOLO-World 用
CLIP 文字編碼器把提示詞轉成零樣本分類器這個機制的直接體現。

評估用的信心門檻（--conf）刻意設得極低（COCO/YOLO-val 慣例），避免 prompt
造成的信心分數位移在到達 mAP 計算之前就悄悄濾掉真陽性；範例圖另外用
--display-conf 篩選，不影響分數。

用法：
    python run_prompt_ablation.py --images data/bdd100k/images/100k/val \
                                   --labels data/bdd100k/labels/bdd100k_labels_images_val.json \
                                   --n-per-bucket 80
"""
import argparse
from pathlib import Path

from data import load_labels, bucket_images, ground_truth_boxes, TARGET_CLASSES, sample_bucket
from model import OpenVocabDetector
from evaluate import mean_average_precision, format_ap
from visualize import draw_and_save, filter_detections_by_conf

WEATHER_PROMPT_TEMPLATES = {
    "night": "{cls} at night",
    "rain": "{cls} in the rain",
    "fog": "{cls} in fog",
    "dusk": "{cls} at dusk",
}

CLIP_STYLE_PROMPT_TEMPLATES = {
    "night": "a photo of a {cls} at night",
    "rain": "a photo of a {cls} in the rain",
    "fog": "a photo of a {cls} in fog",
    "dusk": "a photo of a {cls} at dusk",
}

# (label, templates)：templates 是 None 代表純類別名稱（不帶 prompt_map），
# 否則是 {bucket_name: 模板字串} 的 dict，用 TARGET_CLASSES 展開成完整提示詞。
PROMPT_CONDITIONS = [
    ("plain", None),
    ("weather", WEATHER_PROMPT_TEMPLATES),
    ("clip_style", CLIP_STYLE_PROMPT_TEMPLATES),
]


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


def _apply_condition(detector, bucket_name, templates):
    """依 (label, templates) 設定 detector 的類別/prompt_map。
    templates 為 None 時用純類別名稱（不做翻譯）；否則展開該桶的天候模板。"""
    if templates is None:
        detector.set_classes(TARGET_CLASSES)
        return
    template = templates[bucket_name]
    classes = [template.format(cls=c) for c in TARGET_CLASSES]
    prompt_map = {template.format(cls=c): c for c in TARGET_CLASSES}
    detector.set_classes(classes, prompt_map=prompt_map)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True, help="BDD100K 圖片資料夾（跟 Phase 4 用同一份，例如 100k/val）")
    ap.add_argument("--labels", required=True, help="BDD100K det_20 label json")
    ap.add_argument("--n-per-bucket", type=int, default=80, help="每個天候桶取樣幾張，預設跟 Phase 4 一致才能做 head-to-head 比較")
    ap.add_argument("--out", default="results_prompt_ablation", help="輸出資料夾（對照範例圖 + 報告）")
    ap.add_argument("--weights", default="yolov8s-worldv2.pt")
    ap.add_argument("--conf", type=float, default=0.001, help="評估用門檻（COCO/YOLO-val 慣例的極低值），不是展示用門檻")
    ap.add_argument("--display-conf", type=float, default=0.15, help="範例圖只畫信心分數 >= 這個值的框，不影響 mAP 計算")
    ap.add_argument("--seed", type=int, default=0, help="要跟 Phase 4 一致，才能保證抽到同一批圖")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    img_dir = Path(args.images)

    records = load_labels(args.labels)
    buckets = bucket_images(records)

    detector = OpenVocabDetector(weights=args.weights, conf=args.conf)
    # 這支腳本會在同一個 detector 上反覆呼叫 set_classes()（三種條件交替）。
    # 裝置搬移（避免 CLIP 文字編碼器與主模型 CPU/GPU 不一致）已內建在
    # OpenVocabDetector 建構子裡，這裡不用再額外處理。

    report_rows = []  # (bucket_name, n, {label: mAP})
    per_class_rows = []  # (bucket_name, class_name, {label: AP})

    for bucket_name in WEATHER_PROMPT_TEMPLATES:
        recs = buckets.get(bucket_name, [])
        sample = sample_bucket(recs, args.n_per_bucket, args.seed, bucket_name)

        gts_by_class = {c: [] for c in TARGET_CLASSES}
        for rec in sample:
            if not (img_dir / rec["name"]).exists():
                continue  # 跟 _detect_over_sample 一致：圖片缺失就不計入 GT，避免跟其他條件 mAP 不可比
            for cls_name, box in ground_truth_boxes(rec):
                gts_by_class[cls_name].append(box)

        m_aps = {}
        per_class_aps = {}
        for label, templates in PROMPT_CONDITIONS:
            _apply_condition(detector, bucket_name, templates)
            preds, per_image_dets = _detect_over_sample(detector, sample, img_dir)
            m_ap, per_class = mean_average_precision(preds, gts_by_class, TARGET_CLASSES)
            m_aps[label] = m_ap
            per_class_aps[label] = per_class

            for rec, dets in per_image_dets[:2]:
                dets_for_display = filter_detections_by_conf(dets, args.display_conf)
                draw_and_save(img_dir / rec["name"], dets_for_display, out_dir / f"{bucket_name}_{label}_{rec['name']}")

        report_rows.append((bucket_name, len(sample), m_aps))
        delta_weather = m_aps["weather"] - m_aps["plain"]
        delta_clip = m_aps["clip_style"] - m_aps["plain"]
        print(
            f"[{bucket_name}] n={len(sample)}  plain={m_aps['plain']:.3f}  "
            f"weather={m_aps['weather']:.3f} ({delta_weather:+.3f})  "
            f"clip_style={m_aps['clip_style']:.3f} ({delta_clip:+.3f})"
        )

        for cls_name in TARGET_CLASSES:
            per_class_rows.append((
                bucket_name,
                cls_name,
                {label: per_class_aps[label][cls_name] for label, _ in PROMPT_CONDITIONS},
            ))

    with open(out_dir / "report.md", "w", encoding="utf-8") as f:
        f.write("| Bucket | #Images | mAP@0.5 (plain) | mAP@0.5 (weather) | Delta weather | mAP@0.5 (clip-style) | Delta clip-style |\n")
        f.write("|---|---|---|---|---|---|---|\n")
        for name, n, m_aps in report_rows:
            d_weather = m_aps["weather"] - m_aps["plain"]
            d_clip = m_aps["clip_style"] - m_aps["plain"]
            f.write(
                f"| {name} | {n} | {m_aps['plain']:.3f} | {m_aps['weather']:.3f} | {d_weather:+.3f} "
                f"| {m_aps['clip_style']:.3f} | {d_clip:+.3f} |\n"
            )

    with open(out_dir / "report_per_class.md", "w", encoding="utf-8") as f:
        f.write("| Bucket | Class | AP (plain) | AP (weather) | AP (clip-style) |\n")
        f.write("|---|---|---|---|---|\n")
        for bucket_name, cls_name, aps in per_class_rows:
            f.write(
                f"| {bucket_name} | {cls_name} | {format_ap(aps['plain'])} | "
                f"{format_ap(aps['weather'])} | {format_ap(aps['clip_style'])} |\n"
            )

    print(f"\n已將對照範例圖與 report.md / report_per_class.md 寫入 {out_dir}/")


if __name__ == "__main__":
    main()
