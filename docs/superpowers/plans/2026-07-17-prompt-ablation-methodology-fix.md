# Prompt Ablation Methodology Fix Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Fix three methodology flaws in the prompt-ablation experiment (a hard conf pre-filter that confounds the comparison, discarded per-class AP, and a single untuned prompt template) so the plain-vs-weather-prompt comparison is trustworthy, and apply the same conf-threshold fix to `run_demo.py` for project-wide evaluation consistency.

**Architecture:** `OpenVocabDetector`'s `conf` becomes an evaluation floor (near-zero, COCO/YOLO-val convention) instead of a display filter; a new `visualize.filter_detections_by_conf()` handles display-only filtering separately, so `evaluate.py` always sees the full unfiltered detection set. `run_prompt_ablation.py` is restructured around a data-driven `PROMPT_CONDITIONS` list (plain / weather-suffix / CLIP-style-prefixed) so a third condition is a data addition, not copy-pasted code, and captures the per-class AP breakdown `mean_average_precision()` already computes but the previous version discarded.

**Tech Stack:** Same as the rest of the project — Python 3.9 (`clipenv` conda env), ultralytics YOLO-World, opencv-python. Tests remain plain `assert` statements in `test_offline.py`, no pytest.

## Global Constraints

- `OpenVocabDetector`'s `conf` constructor default changes from `0.15` to `0.001`. Both `run_demo.py` and `run_prompt_ablation.py`'s `--conf` CLI argument defaults must also change to `0.001` — they always pass `conf=args.conf` explicitly, so the class default alone does not propagate to script behavior.
- New `--display-conf` CLI argument on both scripts, default `0.15` — used only when filtering detections before `draw_and_save()`, never affects `preds_by_class`/mAP accumulation.
- `filter_detections_by_conf(dets, min_conf)` lives in `visualize.py`; `format_ap(value)` lives in `evaluate.py`. Both are pure functions, no GPU/network required, unit-tested in `test_offline.py`.
- `run_prompt_ablation.py`'s three prompt conditions are `("plain", None)`, `("weather", WEATHER_PROMPT_TEMPLATES)`, `("clip_style", CLIP_STYLE_PROMPT_TEMPLATES)` — labels used verbatim in report columns and example-image filenames (`{bucket_name}_{label}_{name}`).
- Report deltas: `Delta weather = mAP(weather) - mAP(plain)`, `Delta clip-style = mAP(clip_style) - mAP(plain)`, formatted with explicit `+`/`-` sign (`f"{delta:+.3f}"`).
- All commands run inside the `clipenv` conda environment: prefix shell commands with `source /usr/local/anaconda3/etc/profile.d/conda.sh && conda activate clipenv`.
- Working directory for all commands: `/media/SSD2/m11102129/ovd-demo` (this work happens directly on `main` — no worktree needed unless the executing skill's own process requires one).

---

## Task 1: Conf-threshold and AP-formatting utilities

**Files:**
- Modify: `model.py`
- Modify: `visualize.py`
- Modify: `evaluate.py`
- Modify: `test_offline.py`

**Interfaces:**
- Produces: `visualize.filter_detections_by_conf(dets: list[tuple], min_conf: float) -> list[tuple]` — keeps detections with `confidence >= min_conf` (inclusive boundary).
- Produces: `evaluate.format_ap(value: float | None) -> str` — `f"{value:.3f}"` if not `None`, else `"–"`.
- Modifies: `OpenVocabDetector.__init__`'s `conf` default: `0.15` → `0.001`.

- [ ] **Step 1: Write the failing tests**

In `test_offline.py`, change the docstring (lines 1-9) from:

```python
"""
不需要 GPU / 網路的離線驗證腳本：
用假造的 BDD100K 格式資料，測試 data.py 的分桶邏輯與 evaluate.py 的 mAP 計算
是否正確，確保這兩個模組本身沒有邏輯錯誤（模型推論的部分需要在有 GPU/網路的
環境，例如 Colab，才能實際跑；這裡完全不做模型載入或推論，也不會下載權重）。
注意：因為下面會從 model.py 匯入純函式 translate_class_name 來測試，而
model.py 在模組層級 import torch / ultralytics，所以執行本腳本仍需要
torch 與 ultralytics 這兩個套件已安裝（即使實際上完全不會用到模型）。
"""
```

to:

```python
"""
不需要 GPU / 網路的離線驗證腳本：
用假造的 BDD100K 格式資料，測試 data.py 的分桶邏輯與 evaluate.py 的 mAP 計算
是否正確，確保這兩個模組本身沒有邏輯錯誤（模型推論的部分需要在有 GPU/網路的
環境，例如 Colab，才能實際跑；這裡完全不做模型載入或推論，也不會下載權重）。
注意：因為下面會從 model.py 匯入純函式 translate_class_name、從 visualize.py
匯入 filter_detections_by_conf 來測試，而 model.py 在模組層級 import torch /
ultralytics、visualize.py import cv2，所以執行本腳本仍需要這些套件已安裝
（即使實際上完全不會用到模型或讀寫真的圖片）。
"""
```

Then insert this new section right after the existing `translate_class_name` test block (after the line `print("  prompt_map 翻譯與無 prompt_map 情況皆符合預期\n")`) and before the final two `print(...)` lines at the bottom of the file:

```python
print("=== filter_detections_by_conf 測試 ===")
from visualize import filter_detections_by_conf

dets = [
    ("car", 0.5, [0, 0, 10, 10]),
    ("car", 0.14, [0, 0, 10, 10]),
    ("car", 0.15, [0, 0, 10, 10]),
]
filtered = filter_detections_by_conf(dets, min_conf=0.15)
assert len(filtered) == 2, "應保留 confidence >= 0.15 的框（邊界值本身要保留）"
assert all(d[1] >= 0.15 for d in filtered)
print("  信心分數門檻篩選（含邊界）符合預期\n")

print("=== format_ap 測試 ===")
from evaluate import format_ap

assert format_ap(0.5) == "0.500"
assert format_ap(None) == "–"
print("  AP 數值格式化（含 None 情況）符合預期\n")
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `source /usr/local/anaconda3/etc/profile.d/conda.sh && conda activate clipenv && python test_offline.py`
Expected: `ImportError: cannot import name 'filter_detections_by_conf' from 'visualize'`

- [ ] **Step 3: Implement `filter_detections_by_conf()` in `visualize.py`**

Change `visualize.py` from:

```python
"""將偵測結果畫到圖片上並存檔，用於專案報告的質化範例。"""
import cv2


def draw_and_save(image_path, detections, out_path):
```

to:

```python
"""將偵測結果畫到圖片上並存檔，用於專案報告的質化範例。"""
import cv2


def filter_detections_by_conf(dets, min_conf):
    """篩出信心分數 >= min_conf 的偵測框，只用於畫範例圖，不影響 mAP 計算
    （mAP 計算應該用未篩選過的完整偵測列表，門檻交給 evaluate.py 的排序機制處理）。"""
    return [d for d in dets if d[1] >= min_conf]


def draw_and_save(image_path, detections, out_path):
```

(The rest of `draw_and_save`'s body is unchanged.)

- [ ] **Step 4: Implement `format_ap()` in `evaluate.py`**

Append to the end of `evaluate.py` (after the existing `mean_average_precision()` function):

```python


def format_ap(value):
    """AP 值格式化：沒有 GT 時 average_precision() 回傳 None，統一顯示成 "–"。"""
    return f"{value:.3f}" if value is not None else "–"
```

- [ ] **Step 5: Change `OpenVocabDetector`'s `conf` default in `model.py`**

Change:

```python
class OpenVocabDetector:
    def __init__(self, weights="yolov8s-worldv2.pt", classes=None, conf=0.15):
        self.model = YOLOWorld(weights)
```

to:

```python
class OpenVocabDetector:
    def __init__(self, weights="yolov8s-worldv2.pt", classes=None, conf=0.001):
        # conf 是「評估用」的極低門檻（COCO/YOLO-val 慣例），不是展示用門檻：
        # 讓 predict() 幾乎不過濾，交給 evaluate.py 的信心分數排序機制決定 mAP，
        # 避免 prompt 造成的信心分數位移在到達評估之前就悄悄濾掉真陽性。
        # 範例圖要篩選到好看，請在呼叫端用 visualize.filter_detections_by_conf()。
        self.model = YOLOWorld(weights)
```

- [ ] **Step 6: Run tests to verify they pass**

Run: `source /usr/local/anaconda3/etc/profile.d/conda.sh && conda activate clipenv && python test_offline.py`
Expected: exits 0, prints `信心分數門檻篩選（含邊界）符合預期` and `AP 數值格式化（含 None 情況）符合預期`, still ends with `全部通過：data.py 與 evaluate.py 的邏輯正確無誤。`

- [ ] **Step 7: Commit**

```bash
git add model.py visualize.py evaluate.py test_offline.py
git commit -m "Separate eval conf floor from display conf; add format_ap() for None-safe AP display"
```

---

## Task 2: Wire conf/display-conf split into `run_demo.py`

**Files:**
- Modify: `run_demo.py`

**Interfaces:**
- Consumes: `visualize.filter_detections_by_conf(dets, min_conf)` from Task 1.

**Note:** This is the third time `results/report.md`'s numbers will change in this project's history (sampling fix, then this conf-floor fix). Expected — the evaluation methodology is now more sound (COCO-style near-zero eval floor instead of an arbitrary hard pre-filter), not a regression.

- [ ] **Step 1: Update the `visualize` import**

Change:

```python
from visualize import draw_and_save
```

to:

```python
from visualize import draw_and_save, filter_detections_by_conf
```

- [ ] **Step 2: Update `--conf` default and add `--display-conf`**

Change:

```python
    ap.add_argument("--weights", default="yolov8s-worldv2.pt")
    ap.add_argument("--conf", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=0)
```

to:

```python
    ap.add_argument("--weights", default="yolov8s-worldv2.pt")
    ap.add_argument("--conf", type=float, default=0.001, help="評估用門檻（COCO/YOLO-val 慣例的極低值），不是展示用門檻")
    ap.add_argument("--display-conf", type=float, default=0.15, help="範例圖只畫信心分數 >= 這個值的框，不影響 mAP 計算")
    ap.add_argument("--seed", type=int, default=0)
```

- [ ] **Step 3: Filter detections before drawing**

Change:

```python
            if i < 3:  # 每桶存幾張範例圖，寫報告時直接用
                draw_and_save(img_path, dets, out_dir / f"{bucket_name}_{rec['name']}")
```

to:

```python
            if i < 3:  # 每桶存幾張範例圖，寫報告時直接用
                dets_for_display = filter_detections_by_conf(dets, args.display_conf)
                draw_and_save(img_path, dets_for_display, out_dir / f"{bucket_name}_{rec['name']}")
```

- [ ] **Step 4: Smoke-verify with real data**

Run:
```bash
source /usr/local/anaconda3/etc/profile.d/conda.sh && conda activate clipenv
python run_demo.py \
  --images data/bdd100k/images/100k/val \
  --labels data/bdd100k/labels/bdd100k_labels_images_val.json \
  --n-per-bucket 5 \
  --out results_smoke_test_conf_fix
```
Expected: no traceback, 5 bucket lines printed, `results_smoke_test_conf_fix/report.md` written. mAP numbers will likely differ from the last committed `results/report.md` (expected — the conf floor changed from 0.15 to 0.001). Read one saved example image and confirm it still shows a reasonable, uncluttered set of boxes (not flooded with low-confidence noise) — this confirms `--display-conf` filtering is actually being applied before drawing, not just computed and discarded.

- [ ] **Step 5: Clean up and commit**

```bash
rm -rf results_smoke_test_conf_fix
git add run_demo.py
git commit -m "Split conf into eval floor vs display filter in run_demo.py"
```

---

## Task 3: Restructure `run_prompt_ablation.py` around three prompt conditions

**Files:**
- Modify: `run_prompt_ablation.py`

**Interfaces:**
- Consumes: `visualize.filter_detections_by_conf`, `evaluate.format_ap` from Task 1.

- [ ] **Step 1: Replace the full file content**

Replace all of `run_prompt_ablation.py` with:

```python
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
```

- [ ] **Step 2: Smoke-verify with real data**

Run:
```bash
source /usr/local/anaconda3/etc/profile.d/conda.sh && conda activate clipenv
python run_prompt_ablation.py \
  --images data/bdd100k/images/100k/val \
  --labels data/bdd100k/labels/bdd100k_labels_images_val.json \
  --n-per-bucket 5 \
  --out results_prompt_ablation_smoke_v2
```
Expected: no traceback, 4 bucket lines printed (night/rain/fog/dusk), each showing `plain=... weather=...(...)  clip_style=...(...)`. `results_prompt_ablation_smoke_v2/report.md` has a 7-column table with 4 data rows. `results_prompt_ablation_smoke_v2/report_per_class.md` has a 5-column table with `4 buckets × 9 classes = 36` data rows. The output directory contains up to `4 buckets × 3 conditions × 2 images = 24` example images, named `{bucket}_{plain|weather|clip_style}_{name}.jpg`.

- [ ] **Step 3: Spot-check the per-class report for `None`-handling**

Read `results_prompt_ablation_smoke_v2/report_per_class.md` and confirm every AP cell is either a 3-decimal number or `–` (never a Python `None`, never a crash) — this is what confirms `format_ap()` is actually wired in, not just defined and unused. At `n=5` it's likely several classes have no ground truth in a given bucket's tiny sample, so `–` cells should appear.

- [ ] **Step 4: Clean up and commit**

```bash
rm -rf results_prompt_ablation_smoke_v2
git add run_prompt_ablation.py
git commit -m "Restructure run_prompt_ablation.py around 3 prompt conditions with per-class AP report"
```

---

## Task 4: Full run and final report

**Files:** none (execution only)

- [ ] **Step 1: Run `run_prompt_ablation.py` at full scale**

```bash
source /usr/local/anaconda3/etc/profile.d/conda.sh && conda activate clipenv
python run_prompt_ablation.py \
  --images data/bdd100k/images/100k/val \
  --labels data/bdd100k/labels/bdd100k_labels_images_val.json \
  --n-per-bucket 80 \
  --out results_prompt_ablation
```
Expected: completes without error; `results_prompt_ablation/report.md` has 4 data rows (`n=80` for night/rain/dusk, `n=13` for fog); `results_prompt_ablation/report_per_class.md` has 36 data rows.

- [ ] **Step 2: Run `run_demo.py` at full scale to refresh the baseline**

```bash
python run_demo.py \
  --images data/bdd100k/images/100k/val \
  --labels data/bdd100k/labels/bdd100k_labels_images_val.json \
  --n-per-bucket 80 \
  --out results
```
Expected: overwrites `results/report.md` (5 data rows) with numbers reflecting the new near-zero eval conf floor.

- [ ] **Step 3: Read both reports and record the numbers**

Read `results_prompt_ablation/report.md`, `results_prompt_ablation/report_per_class.md`, and `results/report.md`. These are the deliverables — report the full contents back, including anything notable in the per-class breakdown (e.g. classes that consistently improve or regress under weather/clip-style prompts, which the previous aggregate-only report couldn't show).

- [ ] **Step 4: Commit the final reports**

```bash
git add -f results/report.md results_prompt_ablation/report.md results_prompt_ablation/report_per_class.md
git commit -m "Add methodology-fixed prompt-ablation and baseline reports (near-zero eval conf, 3 prompt conditions, per-class breakdown)"
```

(`-f` is required because `results/` and `results_prompt_ablation/` are gitignored as directories — this intentionally force-adds only the three report files, not the large example-image directories.)
