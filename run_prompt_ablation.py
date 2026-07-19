"""
PPE 安全帽合規偵測 Round 1：zero-shot 基準 vs 靜態 prompt 工程。比較「純類別
名稱」跟「詳細類別描述」兩種條件下 person/hardhat/no-hardhat 三類的 mAP@0.5
差異。不分桶——整個資料集當一個池子評估一次，這是這個專案第一次明確拋棄
「環境天候域泛化」評估框架後的新設計，取代原本逐桶比較的版本。

評估用的信心門檻（--conf）刻意設得極低（COCO/YOLO-val 慣例），避免 prompt
造成的信心分數位移在到達 mAP 計算之前就悄悄濾掉真陽性；範例圖另外用
--display-conf 篩選，不影響分數。

用法：
    python run_prompt_ablation.py --images data/shel5k/JPEGImages \
                                   --labels data/shel5k/Annotations \
                                   --n-samples 300
"""
import argparse
from pathlib import Path

from data import load_labels, sample_pool, ground_truth_boxes, TARGET_CLASSES
from model import OpenVocabDetector
from evaluate import mean_average_precision, format_ap
from visualize import draw_and_save, filter_detections_by_conf

PLAIN_PROMPTS = {"person": "person", "hardhat": "hardhat", "no-hardhat": "no-hardhat"}

ELABORATED_PROMPTS = {
    "person": "person, construction worker",
    "hardhat": "hardhat, safety helmet worn correctly on head",
    "no-hardhat": "bare head, no safety helmet, hard hat violation",
}

PROMPT_CONDITIONS = [("plain", PLAIN_PROMPTS), ("elaborated", ELABORATED_PROMPTS)]


def _build_classes_and_map(prompts):
    classes = [prompts[c] for c in TARGET_CLASSES]
    prompt_map = {prompts[c]: c for c in TARGET_CLASSES}
    return classes, prompt_map


def _detect_over_sample(detector, sample, img_dir):
    """對一批圖片跑目前 detector 設定的類別。回傳 (preds_by_class, per_image_dets)，
    per_image_dets 順序跟 sample 一致，供後續視覺化重複使用，避免同一張圖重複推論。"""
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
    ap.add_argument("--images", required=True, help="SHEL5K 圖片資料夾")
    ap.add_argument("--labels", required=True, help="SHEL5K VOC XML 標註資料夾")
    ap.add_argument("--n-samples", type=int, default=300, help="從整個池子抽樣幾張，不分桶")
    ap.add_argument("--out", default="results_ppe_prompt_ablation")
    ap.add_argument("--weights", default="yolov8s-worldv2.pt")
    ap.add_argument("--conf", type=float, default=0.001, help="評估用門檻（COCO/YOLO-val 慣例的極低值），不是展示用門檻")
    ap.add_argument("--display-conf", type=float, default=0.15, help="範例圖只畫信心分數 >= 這個值的框，不影響 mAP 計算")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    img_dir = Path(args.images)

    records = load_labels(args.labels)
    sample = sample_pool(records, args.n_samples, args.seed)

    gts_by_class = {c: [] for c in TARGET_CLASSES}
    for rec in sample:
        if not (img_dir / rec["name"]).exists():
            continue
        for cls_name, box in ground_truth_boxes(rec):
            gts_by_class[cls_name].append(box)

    detector = OpenVocabDetector(weights=args.weights, conf=args.conf)

    m_aps = {}
    per_class_aps = {}
    condition_results = {}
    for label, prompts in PROMPT_CONDITIONS:
        classes, prompt_map = _build_classes_and_map(prompts)
        detector.set_classes(classes, prompt_map=prompt_map)
        preds, per_image_dets = _detect_over_sample(detector, sample, img_dir)
        m_ap, per_class = mean_average_precision(preds, gts_by_class, TARGET_CLASSES)
        m_aps[label] = m_ap
        per_class_aps[label] = per_class
        condition_results[label] = per_image_dets
        print(f"{label}: mAP={m_ap:.3f}")

    delta = m_aps["elaborated"] - m_aps["plain"]
    print(f"\nn={len(sample)}  plain={m_aps['plain']:.3f}  elaborated={m_aps['elaborated']:.3f}  delta={delta:+.3f}")

    for label, _ in PROMPT_CONDITIONS:
        for rec, dets in condition_results[label][:4]:
            dets_for_display = filter_detections_by_conf(dets, args.display_conf)
            draw_and_save(img_dir / rec["name"], dets_for_display, out_dir / f"{label}_{rec['name']}")

    with open(out_dir / "report.md", "w", encoding="utf-8") as f:
        f.write("| #Images | mAP@0.5 (plain) | mAP@0.5 (elaborated) | Delta |\n")
        f.write("|---|---|---|---|\n")
        f.write(f"| {len(sample)} | {m_aps['plain']:.3f} | {m_aps['elaborated']:.3f} | {delta:+.3f} |\n")

    with open(out_dir / "report_per_class.md", "w", encoding="utf-8") as f:
        f.write("| Class | AP (plain) | AP (elaborated) |\n")
        f.write("|---|---|---|\n")
        for cls_name in TARGET_CLASSES:
            f.write(
                f"| {cls_name} | {format_ap(per_class_aps['plain'][cls_name])} | "
                f"{format_ap(per_class_aps['elaborated'][cls_name])} |\n"
            )

    print(f"\n已將對照範例圖與 report.md / report_per_class.md 寫入 {out_dir}/")


if __name__ == "__main__":
    main()
