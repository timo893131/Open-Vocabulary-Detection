# Image Preprocessing Ablation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add an image-preprocessing ablation experiment (`run_preprocess_ablation.py`) that compares raw vs. weather-appropriate-recipe-enhanced images' mAP@0.5 on the same sampled images per bucket, fixed to the plain-prompt condition (the winner from the prior prompt-ablation round).

**Architecture:** A new `preprocess.py` holds four pure, CPU-only image functions (`identity`, `enhance_low_light`, `enhance_denoise`, `enhance_dehaze`) and a `PREPROCESS_RECIPES` dict mapping bucket name → recipe function — the same dict-lookup-as-plugin-seam pattern the project already uses for prompt templates, deliberately left as the future integration point for an LLM/VLM-driven recipe selector (not built in this round). `OpenVocabDetector.predict()` needs no change — empirically confirmed this session to already accept a numpy array wherever it accepts a path. `visualize.draw_and_save()` gains array-input support so processed images can be saved for qualitative comparison without a round-trip through disk.

**Tech Stack:** Same as the rest of the project — Python 3.9 (`clipenv` conda env), opencv-python, numpy (already a transitive dependency via opencv/torch). Tests remain plain `assert` statements in `test_offline.py`, no pytest. `preprocess.py`'s functions need no GPU, network, torch, or ultralytics — pure `cv2`/`numpy`.

## Global Constraints

- `PREPROCESS_RECIPES` keys/order must be `night, rain, fog, dusk` (matching `WEATHER_PROMPT_TEMPLATES`'s existing key order in `run_prompt_ablation.py`, for presentation consistency across all three experiment reports).
- `run_preprocess_ablation.py`'s CLI defaults must match the prompt-ablation script: `--n-per-bucket 80`, `--conf 0.001`, `--display-conf 0.15`, `--seed 0`.
- The detector in `run_preprocess_ablation.py` is constructed with `classes=TARGET_CLASSES` (plain prompts) and never has `set_classes()` called again — this round does not re-test prompt variants.
- `model.py` is not modified in this plan — `OpenVocabDetector.predict()` already accepts a numpy array (verified empirically this session: identical detection count/format for path vs. array input on a real BDD100K image with the real model).
- `draw_and_save(image, detections, out_path)` must accept either a path-like value or a `numpy.ndarray`; existing path-based call sites (`run_demo.py`, `run_prompt_ablation.py`) must be unaffected.
- All commands run inside the `clipenv` conda environment: prefix shell commands with `source /usr/local/anaconda3/etc/profile.d/conda.sh && conda activate clipenv`.
- Working directory for all commands: `/media/SSD2/m11102129/ovd-demo`.

---

## Task 1: `preprocess.py` — recipe functions and tests

**Files:**
- Create: `preprocess.py`
- Modify: `test_offline.py`

**Interfaces:**
- Produces: `identity(image: np.ndarray) -> np.ndarray`, `enhance_low_light(image) -> np.ndarray`, `enhance_denoise(image) -> np.ndarray`, `enhance_dehaze(image, patch_size=15, omega=0.95, t0=0.1) -> np.ndarray`. All preserve input shape and `dtype` (`uint8`).
- Produces: `PREPROCESS_RECIPES: dict[str, callable]` with keys `"night"`, `"rain"`, `"fog"`, `"dusk"` in that order.

- [ ] **Step 1: Write the failing tests**

In `test_offline.py`, insert this new section right after the existing `format_ap` test block (after the line `print("  AP 數值格式化（含 None 情況）符合預期\n")`) and before the final two `print(...)` lines at the bottom of the file:

```python
print("=== preprocess.py 修復函式測試 ===")
import numpy as np
from preprocess import identity, enhance_low_light, enhance_denoise, enhance_dehaze

# identity：原封不動回傳
sample = np.full((10, 10, 3), 100, dtype=np.uint8)
assert np.array_equal(identity(sample), sample)
print("  identity 原樣回傳符合預期")

# enhance_low_light：合成低對比灰階漸層（模擬低光照片），處理後對比應提升
gradient = np.linspace(40, 60, 50).astype(np.uint8)
dark_img = np.tile(gradient, (50, 1))
dark_img = np.stack([dark_img] * 3, axis=-1)
enhanced = enhance_low_light(dark_img)
assert enhanced.shape == dark_img.shape
assert enhanced.dtype == dark_img.dtype
assert enhanced.std() > dark_img.std(), "CLAHE 應該要提升低對比影像的像素標準差"
print(f"  enhance_low_light 對比提升符合預期（{dark_img.std():.2f} -> {enhanced.std():.2f}）")

# enhance_denoise：固定底色疊加隨機雜訊，處理後局部變異應下降
rng = np.random.default_rng(0)
base = np.full((50, 50, 3), 128, dtype=np.uint8)
noise = rng.integers(-30, 30, size=(50, 50, 3))
noisy_img = np.clip(base.astype(np.int16) + noise, 0, 255).astype(np.uint8)
denoised = enhance_denoise(noisy_img)
assert denoised.shape == noisy_img.shape
assert denoised.dtype == noisy_img.dtype
assert denoised.std() < noisy_img.std(), "雙邊濾波應該要降低雜訊影像的區域變異程度"
print(f"  enhance_denoise 雜訊抑制符合預期（{noisy_img.std():.2f} -> {denoised.std():.2f}）")

# enhance_dehaze：合成偏亮、低對比灰階漸層（模擬霧化影像），處理後對比應提升
gradient2 = np.linspace(150, 180, 50).astype(np.uint8)
hazy_img = np.tile(gradient2, (50, 1))
hazy_img = np.stack([hazy_img] * 3, axis=-1)
dehazed = enhance_dehaze(hazy_img)
assert dehazed.shape == hazy_img.shape
assert dehazed.dtype == hazy_img.dtype
assert dehazed.std() > hazy_img.std(), "去霧處理應該要提升低對比霧化影像的像素標準差"
print(f"  enhance_dehaze 對比提升符合預期（{hazy_img.std():.2f} -> {dehazed.std():.2f}）\n")

print("=== PREPROCESS_RECIPES 對照表測試 ===")
from preprocess import PREPROCESS_RECIPES

assert list(PREPROCESS_RECIPES.keys()) == ["night", "rain", "fog", "dusk"]
assert PREPROCESS_RECIPES["night"] is enhance_low_light
assert PREPROCESS_RECIPES["dusk"] is enhance_low_light
assert PREPROCESS_RECIPES["rain"] is enhance_denoise
assert PREPROCESS_RECIPES["fog"] is enhance_dehaze
print("  PREPROCESS_RECIPES 桶名對照與順序符合預期\n")
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `source /usr/local/anaconda3/etc/profile.d/conda.sh && conda activate clipenv && python test_offline.py`
Expected: `ModuleNotFoundError: No module named 'preprocess'`

- [ ] **Step 3: Implement `preprocess.py`**

```python
"""
影像前處理修復手法，依天候桶配對對應的修復配方。這裡先用寫死的桶名 -> 函式
對照表；之後如果要接 LLM/VLM 動態判斷影像退化類型、選擇或生成修復配方，只要
換掉 PREPROCESS_RECIPES 這個查表邏輯，呼叫端（run_preprocess_ablation.py）
完全不用動。
"""
import cv2
import numpy as np


def identity(image):
    """不做任何處理，原圖直接回傳（"raw" 對照組用）。"""
    return image


def enhance_low_light(image):
    """CLAHE 只在 LAB 色彩空間的 L（亮度）通道做，避免直接對 BGR 三通道
    分別處理導致色偏。適合夜間/黃昏。"""
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l = clahe.apply(l)
    lab = cv2.merge((l, a, b))
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def enhance_denoise(image):
    """雙邊濾波，保留邊緣的前提下抑制雨紋這類高頻雜訊。適合雨天。"""
    return cv2.bilateralFilter(image, d=9, sigmaColor=75, sigmaSpace=75)


def enhance_dehaze(image, patch_size=15, omega=0.95, t0=0.1):
    """簡化版 dark channel prior 去霧（He et al. 2009 核心概念，省略 guided
    filter 透射率精修，改用 box filter 平滑，實作風險較低，不追求還原論文
    品質，只求比不處理更清楚）。適合濃霧。"""
    img = image.astype(np.float64) / 255.0

    min_channel = np.min(img, axis=2)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (patch_size, patch_size))
    dark_channel = cv2.erode(min_channel, kernel)

    num_pixels = dark_channel.size
    num_top = max(int(num_pixels * 0.001), 1)
    flat_dark = dark_channel.flatten()
    top_indices = np.argpartition(flat_dark, -num_top)[-num_top:]
    flat_img = img.reshape(-1, 3)
    atmospheric_light = flat_img[top_indices].max(axis=0)

    normed = img / np.maximum(atmospheric_light, 1e-6)
    transmission = 1 - omega * cv2.erode(np.min(normed, axis=2), kernel)
    transmission = cv2.boxFilter(transmission, -1, (patch_size, patch_size))

    t = np.maximum(transmission, t0)[:, :, np.newaxis]
    recovered = (img - atmospheric_light) / t + atmospheric_light
    recovered = np.clip(recovered, 0, 1)
    return (recovered * 255).astype(np.uint8)


PREPROCESS_RECIPES = {
    "night": enhance_low_light,
    "rain": enhance_denoise,
    "fog": enhance_dehaze,
    "dusk": enhance_low_light,
}
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `source /usr/local/anaconda3/etc/profile.d/conda.sh && conda activate clipenv && python test_offline.py`
Expected: exits 0, prints all six new assertions' confirmation lines (including the printed before/after std values), still ends with `全部通過：data.py 與 evaluate.py 的邏輯正確無誤。`

- [ ] **Step 5: Commit**

```bash
git add preprocess.py test_offline.py
git commit -m "Add preprocess.py: per-bucket image enhancement recipes with offline tests"
```

---

## Task 2: Array-input support in `visualize.py`

**Files:**
- Modify: `visualize.py`
- Modify: `test_offline.py`

**Interfaces:**
- Modifies: `draw_and_save(image, detections, out_path)` — `image` may now be a path-like value (existing behavior, unchanged) or a `numpy.ndarray` (new).

- [ ] **Step 1: Write the failing test**

Insert this new section into `test_offline.py`, right after the `PREPROCESS_RECIPES` test block added in Task 1 (after `print("  PREPROCESS_RECIPES 桶名對照與順序符合預期\n")`) and before the final two `print(...)` lines:

```python
print("=== draw_and_save 陣列輸入測試 ===")
import os
from visualize import draw_and_save

fake_img = np.zeros((20, 20, 3), dtype=np.uint8)
fake_dets = [("car", 0.9, [2, 2, 10, 10])]
tmp_out_path = "test_offline_tmp_draw.jpg"
draw_and_save(fake_img, fake_dets, tmp_out_path)
assert os.path.exists(tmp_out_path), "draw_and_save 應該要能直接吃 numpy array 並存檔"
os.remove(tmp_out_path)
print("  draw_and_save 吃 numpy array 輸入符合預期\n")
```

- [ ] **Step 2: Run test to verify it fails**

Run: `source /usr/local/anaconda3/etc/profile.d/conda.sh && conda activate clipenv && python test_offline.py`
Expected: fails — either an assertion error (`tmp_out_path` doesn't exist, because `cv2.imread(str(numpy_array))` fails silently and `draw_and_save` returns early via its `if img is None: return` guard) or a stringification/type error, since `draw_and_save` currently always calls `cv2.imread(str(image_path))` regardless of input type.

- [ ] **Step 3: Implement array support in `visualize.py`**

Change:

```python
"""將偵測結果畫到圖片上並存檔，用於專案報告的質化範例。"""
import cv2


def filter_detections_by_conf(dets, min_conf):
```

to:

```python
"""將偵測結果畫到圖片上並存檔，用於專案報告的質化範例。"""
import cv2
import numpy as np


def filter_detections_by_conf(dets, min_conf):
```

Then change:

```python
def draw_and_save(image_path, detections, out_path):
    img = cv2.imread(str(image_path))
    if img is None:
        return
```

to:

```python
def draw_and_save(image, detections, out_path):
    if isinstance(image, np.ndarray):
        img = image.copy()
    else:
        img = cv2.imread(str(image))
    if img is None:
        return
```

(The rest of the function body — the `for cls_name, conf, (x1, y1, x2, y2) in detections:` loop and `cv2.imwrite(...)` call — is unchanged.)

- [ ] **Step 4: Run test to verify it passes**

Run: `source /usr/local/anaconda3/etc/profile.d/conda.sh && conda activate clipenv && python test_offline.py`
Expected: exits 0, prints `draw_and_save 吃 numpy array 輸入符合預期`, still ends with `全部通過：data.py 與 evaluate.py 的邏輯正確無誤。`

- [ ] **Step 5: Commit**

```bash
git add visualize.py test_offline.py
git commit -m "Add numpy array support to draw_and_save() for preprocessed-image visualization"
```

---

## Task 3: Create `run_preprocess_ablation.py`

**Files:**
- Create: `run_preprocess_ablation.py`

**Interfaces:**
- Consumes: `load_labels`, `bucket_images`, `ground_truth_boxes`, `TARGET_CLASSES`, `sample_bucket` from `data.py`; `OpenVocabDetector` from `model.py`; `mean_average_precision`, `format_ap` from `evaluate.py`; `draw_and_save`, `filter_detections_by_conf` from `visualize.py` (Task 2); `identity`, `PREPROCESS_RECIPES` from `preprocess.py` (Task 1).

- [ ] **Step 1: Write `run_preprocess_ablation.py`**

```python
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
```

- [ ] **Step 2: Smoke-verify with real data**

Run:
```bash
source /usr/local/anaconda3/etc/profile.d/conda.sh && conda activate clipenv
python run_preprocess_ablation.py \
  --images data/bdd100k/images/100k/val \
  --labels data/bdd100k/labels/bdd100k_labels_images_val.json \
  --n-per-bucket 5 \
  --out results_preprocess_ablation_smoke
```
Expected: no traceback, 4 bucket lines printed (night/rain/fog/dusk), each showing `raw=... enhanced=...(delta)`. `results_preprocess_ablation_smoke/report.md` has a 5-column table with 4 data rows. `results_preprocess_ablation_smoke/report_per_class.md` has a 4-column table with 36 data rows (4 buckets × 9 classes). The output directory contains up to `4 buckets × 2 conditions × 2 images = 16` example images, named `{bucket}_{raw|enhanced}_{name}.jpg`.

- [ ] **Step 3: Visually sanity-check one raw/enhanced pair**

Read one `*_raw_*.jpg` and its matching `*_enhanced_*.jpg` from `results_preprocess_ablation_smoke/` (pick the `night` or `fog` bucket, where the visual effect of the recipe should be most obvious) and confirm: (a) the enhanced image visibly differs from the raw one in the expected direction (brighter/higher-contrast for night, visibly less hazy for fog), (b) both images show plausible, correctly-placed bounding boxes, not corrupted or empty.

- [ ] **Step 4: Clean up and commit**

```bash
rm -rf results_preprocess_ablation_smoke
git add run_preprocess_ablation.py
git commit -m "Add run_preprocess_ablation.py: raw vs weather-recipe-enhanced image mAP comparison"
```

---

## Task 4: Full run and final report

**Files:**
- Modify: `.gitignore`

- [ ] **Step 1: Add `results_preprocess_ablation/` to `.gitignore`**

`.gitignore` currently lists `results_prompt_ablation/` but not this new directory. Add it in the same place:

```
.venv/
data/
results/
results_smoke_test/
results_prompt_ablation/
results_preprocess_ablation/
__pycache__/
*.pt
weights/
ovd_demo/
ovd_openvocab_project.zip
.worktrees/
```

Commit this on its own before running anything:
```bash
git add .gitignore
git commit -m "Add results_preprocess_ablation/ to .gitignore"
```

- [ ] **Step 2: Run `run_preprocess_ablation.py` at full scale**

```bash
source /usr/local/anaconda3/etc/profile.d/conda.sh && conda activate clipenv
python run_preprocess_ablation.py \
  --images data/bdd100k/images/100k/val \
  --labels data/bdd100k/labels/bdd100k_labels_images_val.json \
  --n-per-bucket 80 \
  --out results_preprocess_ablation
```
Expected: completes without error; `results_preprocess_ablation/report.md` has 4 data rows (`n=80` for night/rain/dusk, `n=13` for fog); `results_preprocess_ablation/report_per_class.md` has 36 data rows.

- [ ] **Step 3: Read the reports and record the numbers**

Read `results_preprocess_ablation/report.md` and `results_preprocess_ablation/report_per_class.md` in full. These are the deliverables — report the complete contents back, including anything notable in the per-class breakdown (e.g. whether the enhancement helps some classes and hurts others, and whether the direction is consistent with what the recipe was designed to fix — e.g. does `enhance_low_light` actually help small/dim objects more than large ones in the night bucket).

- [ ] **Step 4: Commit the final reports**

```bash
git add -f results_preprocess_ablation/report.md results_preprocess_ablation/report_per_class.md
git commit -m "Add image-preprocessing ablation report (raw vs weather-recipe-enhanced, per-class breakdown)"
```

(`-f` is required because `results_preprocess_ablation/` is gitignored as a directory, per Step 1 — this intentionally force-adds only the two report files, not the large example-image directory.)
