# Prompt Ablation Methodology Fix — Design

Date: 2026-07-17
Status: Approved, not yet implemented

## Purpose

The first prompt-ablation round (`run_prompt_ablation.py`, already merged) found that
weather-descriptive prompts mostly *hurt* mAP@0.5 relative to plain class names. That
result isn't trustworthy as-is, for three concrete, verifiable reasons found by reading
the code:

1. **`conf=0.15` is a hard pre-filter applied inside `OpenVocabDetector.predict()`**
   (`model.py:41`, `results = self.model.predict(image_path, conf=self.conf, ...)`),
   before any detection is ever seen by `evaluate.py`. If a weather-descriptive prompt's
   CLIP text embedding systematically produces lower cosine-similarity scores than the
   plain class name (plausible — the two embeddings live in different places in text
   space), true positives can silently drop below 0.15 and vanish from the mAP
   calculation — a confidence-calibration artifact having nothing to do with whether the
   model "understood" the weather concept.
2. **Per-class AP is computed and discarded.** `mean_average_precision()` already
   returns a per-class breakdown; `run_prompt_ablation.py:85,92` throws it away with
   `map_plain, _ = ...`. A single aggregate mAP number can hide a story where some
   classes improve and others regress under a given prompt, canceling out in the average.
3. **Only one untuned prompt phrasing was tested per bucket** (`"{cls} at night"`, etc.),
   with no reference to established CLIP prompt-engineering conventions (e.g. the
   `"a photo of a {}"` template family). Concluding "weather prompts don't help" from a
   single arbitrary phrasing overclaims what was actually tested.

This fixes all three, and — since `run_demo.py` has the identical conf-pre-filter issue —
applies the conf-threshold fix to both scripts so the whole project's evaluation
methodology is internally consistent.

## Components

### 1. `model.py` — `conf` becomes an evaluation floor, not a display filter

`OpenVocabDetector`'s `conf` constructor default changes from `0.15` to `0.001`
(near-zero, COCO/YOLO-val convention: let `evaluate.py`'s confidence-sorted AP
calculation do the ranking work instead of pre-filtering). `predict()`'s internals are
otherwise unchanged — it still passes `self.conf` straight through to
`self.model.predict(..., conf=self.conf, ...)`.

### 2. `visualize.py` — new `filter_detections_by_conf(dets, min_conf)`

```python
def filter_detections_by_conf(dets, min_conf):
    """篩出信心分數 >= min_conf 的偵測框，只用於畫範例圖，不影響 mAP 計算。"""
    return [d for d in dets if d[1] >= min_conf]
```

Pure function, no GPU needed, unit-testable offline. Callers apply this to the raw
`dets` list before `draw_and_save()`, keeping the unfiltered `dets` for accumulating
into `preds_by_class`.

### 3. `evaluate.py` — new `format_ap(value)`

```python
def format_ap(value):
    """AP 值格式化：沒有 GT 時 average_precision() 回傳 None，統一顯示成 "–"。"""
    return f"{value:.3f}" if value is not None else "–"
```

Pure function, unit-testable offline.

### 4. `run_demo.py` — CLI + display-filter wiring

- `--conf` default changes to `0.001` (help text updated: this is now the evaluation
  floor, not a display threshold).
- New `--display-conf` argument, default `0.15`.
- Before `draw_and_save(...)`, filter: `dets_for_display =
  filter_detections_by_conf(dets, args.display_conf)`, pass that instead of raw `dets`.
  `preds_by_class` accumulation is unchanged (still uses raw `dets`).
- `report.md` format is unchanged (single `mAP@0.5` column) — only the underlying
  numbers change because the conf floor changed. This is the third refresh of this
  table's numbers in this project's history; expected and not a regression.

### 5. `run_prompt_ablation.py` — three prompt conditions, loop-driven

Replace the current hardcoded plain/weather two-block structure with a data-driven loop:

```python
CLIP_STYLE_PROMPT_TEMPLATES = {
    "night": "a photo of a {cls} at night",
    "rain": "a photo of a {cls} in the rain",
    "fog": "a photo of a {cls} in fog",
    "dusk": "a photo of a {cls} at dusk",
}

PROMPT_CONDITIONS = [
    ("plain", None),
    ("weather", WEATHER_PROMPT_TEMPLATES),
    ("clip_style", CLIP_STYLE_PROMPT_TEMPLATES),
]
```

For each bucket, for each `(label, templates)` in `PROMPT_CONDITIONS`:
- `templates is None` → `detector.set_classes(TARGET_CLASSES)` (no `prompt_map`).
- else → build `classes = [templates[bucket_name].format(cls=c) for c in TARGET_CLASSES]`
  and `prompt_map = {templates[bucket_name].format(cls=c): c for c in TARGET_CLASSES}`,
  then `detector.set_classes(classes, prompt_map=prompt_map)`.
- Run `_detect_over_sample` (unchanged helper), get `preds`, `per_image_dets`.
- `mAP, per_class = mean_average_precision(preds, gts_by_class, TARGET_CLASSES)` — capture
  `per_class` this time instead of discarding it.
- Save up to 2 example images per (bucket, condition), using
  `filter_detections_by_conf(dets, args.display_conf)` before `draw_and_save`, named
  `{bucket_name}_{label}_{rec['name']}` (e.g. `night_clip_style_b54793ac-...jpg`) — the
  same pattern the existing `plain`/`weather` images already use, extended with the
  condition label so all three conditions' images coexist in one output directory
  without collisions.

`--conf` default `0.001`, new `--display-conf` default `0.15`, matching `run_demo.py`.

### 6. Output: two report files

`results_prompt_ablation/report.md` — one row per bucket, one column-pair per condition
relative to plain:

| Bucket | N | mAP (plain) | mAP (weather) | Δ weather | mAP (clip-style) | Δ clip-style |
|---|---|---|---|---|---|---|

`Δ weather = mAP(weather) - mAP(plain)`, `Δ clip-style = mAP(clip_style) - mAP(plain)`
— both always relative to the plain-prompt condition in the same row, formatted with a
leading `+`/`-` sign (matching the existing `f"{delta:+.3f}"` convention already used in
the first ablation round).

`results_prompt_ablation/report_per_class.md` — one row per (bucket, class):

| Bucket | Class | AP (plain) | AP (weather) | AP (clip-style) |
|---|---|---|---|---|

Using `format_ap()` for every AP cell (handles `None` → `"–"`).

## Error handling

Unchanged from the existing scripts: missing image files are skipped (`if not
img_path.exists(): continue`); anything else propagates — these remain offline analysis
scripts, not production services.

## Testing (no GPU required, extends `test_offline.py`)

1. `filter_detections_by_conf`: boundary is inclusive (`>=`) — a detection exactly at
   `min_conf` is kept, one just below is dropped.
2. `format_ap`: `format_ap(0.5) == "0.500"`, `format_ap(None) == "–"`.

## Deferred (not in scope for this design)

Fine-tuning / training the detector (as opposed to zero-shot inference only) was raised
as a possible next direction to make the project more substantial, but the user wants to
see this round's results first before deciding whether to pursue it. Not designed here.
