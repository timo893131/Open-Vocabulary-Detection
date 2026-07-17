# Image Preprocessing Ablation — Design

Date: 2026-07-17
Status: Approved, not yet implemented

## Purpose

Two prior rounds of experiments established that this project's zero-shot open-vocabulary
detector (YOLO-World) shows a real domain gap across weather buckets, and that intervening
on the *text* side (prompt engineering) does not help — plain class-name prompts beat both
weather-descriptive and CLIP-style prompts in every adverse-weather bucket, with the effect
broad-based across classes, not driven by one or two outliers.

This round intervenes on the *image* side instead: apply a weather-appropriate classical
image-processing recipe to each input image before detection, and measure whether that
narrows the gap. Unlike the prompt-ablation experiment (which tested one axis uniformly
across buckets), this design deliberately matches a different recipe to each weather
condition — this is also the architectural slot planned for a future LLM/VLM-driven
extension: today a bucket name looks up a fixed function in a dict; later, a
vision-language model could inspect the actual image and dynamically choose or generate
the recipe, without changing any caller code.

## Components

### 1. New `preprocess.py` — per-condition recipes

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

All four functions are pure (input array in, new array out, no shared state), CPU-only
(`cv2`/`numpy`, no model, no GPU), and preserve shape/dtype (`uint8`, same `H×W×3`) —
this makes them fully unit-testable offline.

### 2. `model.py` — no change

Empirically verified (real model, real image, this session): `OpenVocabDetector.predict()`
already accepts a numpy array wherever it currently accepts a path string — Ultralytics'
underlying `.predict()` call handles both transparently, returning the identical detection
format either way. No code change needed; `run_preprocess_ablation.py` will pass processed
arrays directly.

### 3. `visualize.py` — `draw_and_save` accepts a path or an array

```python
def draw_and_save(image, detections, out_path):
    if isinstance(image, np.ndarray):
        img = image.copy()
    else:
        img = cv2.imread(str(image))
    if img is None:
        return
    ...  # rest of the function body unchanged
```

`import numpy as np` added. Existing path-based callers (`run_demo.py`,
`run_prompt_ablation.py`) are unaffected — this is a pure interface extension, not a
behavior change for existing call sites.

### 4. New `run_preprocess_ablation.py`

For each of the four `PREPROCESS_RECIPES` buckets (night/rain/fog/dusk):

1. `sample = sample_bucket(recs, n, seed, bucket_name)` — same deterministic sampling as
   prior rounds.
2. Build `gts_by_class`, skipping records whose image file doesn't exist (same pattern as
   the prompt-ablation script).
3. **Raw condition:** for each sampled image, `cv2.imread`, apply `identity()`, run
   `detector.predict(processed_array)` — detector is constructed once with
   `classes=TARGET_CLASSES` (the plain-prompt condition, the winning condition from the
   prior round; prompt variants are not re-tested here).
4. **Enhanced condition:** identical loop, but apply `PREPROCESS_RECIPES[bucket_name](img)`
   instead of `identity()`.
5. `mean_average_precision()` for both conditions against the same `gts_by_class`, capturing
   the per-class breakdown (not discarding it, per the lesson from the previous round).
6. Save up to 2 example images per condition via the array-accepting `draw_and_save()`
   (after `filter_detections_by_conf(dets, args.display_conf)`), named
   `{bucket_name}_raw_{name}` / `{bucket_name}_enhanced_{name}`.

CLI: `--images`, `--labels`, `--n-per-bucket 80`, `--conf 0.001`, `--display-conf 0.15`,
`--seed 0` — same defaults as the prompt-ablation script, for a consistent comparison
baseline across all three experiment rounds.

## Output

`results_preprocess_ablation/report.md`:

| Bucket | #Images | mAP (raw) | mAP (enhanced) | Delta |
|---|---|---|---|---|

`Delta = mAP(enhanced) - mAP(raw)`, formatted with explicit `+`/`-` sign.

`results_preprocess_ablation/report_per_class.md`:

| Bucket | Class | AP (raw) | AP (enhanced) |
|---|---|---|---|

Using `format_ap()` (already exists from the prior round) for `None`-safety.

## Error handling

Same as prior rounds: missing image files are skipped; anything else propagates.

## Testing (no GPU required — these are pure CPU image-processing functions)

1. Every `preprocess.py` function preserves input shape and `dtype` (`uint8`).
2. `identity(image)` returns the image unchanged.
3. `enhance_low_light()`: on a synthetic dark/low-contrast array, output pixel standard
   deviation (a simple contrast proxy) increases versus input.
4. `enhance_denoise()`: on a synthetic noisy array, output local variance decreases versus
   input.
5. `enhance_dehaze()`: on a synthetic washed-out/low-contrast array, output pixel standard
   deviation increases versus input.
6. `draw_and_save()` accepts a numpy array directly (not just a path) and writes a file.

## Deferred (not in scope for this design)

Actual LLM/VLM integration to dynamically select or generate preprocessing recipes (or
prompts) is a stated future direction, not built here. `PREPROCESS_RECIPES`'s dict-based
lookup is deliberately the seam where that would plug in later — see [[project-ovd-weather-imbalance-followup]]-style deferred-idea tracking if this needs to be picked up in a
future session.
