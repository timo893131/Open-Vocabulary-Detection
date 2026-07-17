# Prompt Engineering Ablation — Design

Date: 2026-07-17
Status: Approved, not yet implemented

## Purpose

`run_demo.py` (Phase 4) evaluates YOLO-World zero-shot with plain class-name
prompts (e.g. `"car"`) across weather buckets, and finds a domain-generalization
gap: `reference_clear_day` (0.235 mAP@0.5) scores highest, `night` (0.159) and
`fog` (0.144) score lowest.

This adds a controlled ablation: for each adverse-weather bucket, does adding a
weather description to the prompt (e.g. `"car at night"` instead of `"car"`)
change detection quality? This exercises the core mechanism of open-vocabulary
detection — class prompts are encoded by a CLIP text encoder into embedding
vectors used as a zero-shot classifier, rather than a fixed softmax head — and
produces a second, resume-worthy result: whether prompt engineering helps
close (or widens) the weather gap.

## Root cause addressed: sampling non-determinism across scripts

`run_demo.py` currently does one global `random.seed(args.seed)` then samples
each bucket in dict-iteration order. The exact sample drawn for a given bucket
depends on what buckets were sampled *before* it in the same run. A second
script that only iterates over `night/rain/fog/dusk` (skipping
`reference_clear_day`) would advance the shared RNG differently and silently
draw a *different* sample than Phase 4 did for the same bucket name and seed —
breaking the paired comparison this ablation depends on.

Fix: give each bucket its own independent RNG, keyed by `(seed, bucket_name)`,
so the sample for a given bucket is reproducible regardless of which other
buckets are processed, or in what order, in the calling script.

## Components

### 1. `data.py` — add `sample_bucket()`

```python
def sample_bucket(records, n, seed, bucket_name):
    rng = random.Random(f"{seed}-{bucket_name}")
    return rng.sample(records, min(n, len(records)))
```

`run_demo.py` is updated to call this instead of its current inline
`random.sample(...)` after a single global `random.seed(args.seed)`. Behavior
for `run_demo.py` alone is unchanged in spirit (still deterministic given a
seed) but now also guarantees cross-script pairing.

### 2. `model.py` — `OpenVocabDetector.set_classes()` gains `prompt_map`

```python
def set_classes(self, classes, prompt_map=None):
    self.model.set_classes(classes)
    self.prompt_map = prompt_map  # {prompt_text: base_class_name} or None

def predict(self, image_path):
    ...
    raw_name = names[cls_id]
    cls_name = self.prompt_map.get(raw_name, raw_name) if self.prompt_map else raw_name
    out.append((cls_name, conf, xyxy))
```

- No `prompt_map`: behavior identical to today (returns raw class string).
- With `prompt_map`: predictions are translated back to the base BDD100K
  category before being returned, so `evaluate.py` can match them against
  ground truth without any changes.
- One model instance is reused across both prompt conditions by calling
  `set_classes()` twice (swapping the CLIP text embedding is cheap — it's a
  text-encoder forward pass, not a full retrain or reload).

### 3. New `run_prompt_ablation.py`

```python
WEATHER_PROMPT_TEMPLATES = {
    "night": "{cls} at night",
    "rain":  "{cls} in the rain",
    "fog":   "{cls} in fog",
    "dusk":  "{cls} at dusk",
}
```

For each of `night/rain/fog/dusk` (², `reference_clear_day` is excluded — it's
the baseline domain, a weather-descriptive prompt doesn't apply):

1. `sample = sample_bucket(records, n, seed, bucket_name)` — same images
   Phase 4 used for that bucket, given matching `--n-per-bucket`/`--seed`.
2. `detector.set_classes(TARGET_CLASSES)`; run `predict()` over `sample` →
   `preds_plain`.
3. Build `prompt_map` and weather-prompt class list from
   `WEATHER_PROMPT_TEMPLATES[bucket_name]` × `TARGET_CLASSES`;
   `detector.set_classes(weather_classes, prompt_map)`; run `predict()` over
   the *same* `sample` → `preds_weather`.
4. `gts = [ground_truth_boxes(rec) for rec in sample]` (same for both).
5. `mean_average_precision` for both `preds_plain` and `preds_weather` against
   `gts`.
6. Save 1–2 side-by-side example images per bucket via `visualize.draw_and_save`,
   named `{bucket}_plain_{name}.jpg` / `{bucket}_weather_{name}.jpg`.

CLI: `--images`, `--labels`, `--n-per-bucket 80`, `--conf 0.15`, `--seed 0`
(defaults match Phase 4 exactly, so results are a true head-to-head unless
overridden), `--out results_prompt_ablation`.

## Output

`results_prompt_ablation/report.md`:

| Bucket | N | mAP@0.5 (plain) | mAP@0.5 (weather prompt) | Δ |
|---|---|---|---|---|
| night | 80 | … | … | … |
| rain  | 80 | … | … | … |
| fog   | 13 | … | … | … |
| dusk  | 80 | … | … | … |

Plus paired example images per bucket for the README.

## Error handling

Same as `run_demo.py`: missing image files on disk are skipped; any other
failure (model error, malformed record) propagates — this is an offline
analysis script, not a production service, so failing loud is preferred over
silently degrading results.

## Testing (no GPU required, extends `test_offline.py`'s approach)

1. `sample_bucket()`: same `(seed, bucket_name)` returns the same sample
   regardless of what else was sampled first — verifies the ordering bug is
   fixed.
2. `OpenVocabDetector` prompt translation: with a fake `predict()` returning a
   raw name of `"car at night"` and `prompt_map={"car at night": "car"}"`,
   confirm the returned class name is `"car"`. Without a `prompt_map`, confirm
   the raw name passes through unchanged (backward compatibility).

## Deferred (not in scope for this design)

Addressing the BDD100K weather/timeofday distribution imbalance (e.g.
`clear+night` at 3274 images outnumbering the `reference_clear_day` bucket at
1764) is a separate future direction, explicitly deferred by the user until
after this ablation ships. See project memory
`project_ovd_weather_imbalance_followup` for context if picked up later.
