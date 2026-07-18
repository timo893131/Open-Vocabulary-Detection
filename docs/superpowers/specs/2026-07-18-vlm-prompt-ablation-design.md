# VLM Dynamic Prompt Ablation — Design

Date: 2026-07-18
Status: Approved, not yet implemented

## Purpose

Round 1 found that hand-designed weather-descriptive prompts hurt mAP@0.5 relative to plain
class-name prompts, in every adverse-weather bucket — but those prompts were static per-bucket
templates (e.g. `"{cls} at night"`) that never looked at the actual image content. This round
tests a genuinely different hypothesis: a vision-language model (VLM) that looks at each
individual image and describes its specific visible conditions, then folds that description
into the detection prompt, may do better than both the static templates (already falsified)
and the plain baseline (current champion across all three prior rounds).

This is also the first round to actually exercise the "reserved LLM/VLM seam" mentioned since
Round 3 (`PREPROCESS_RECIPES`'s dict-lookup design), and it specifically closes a limitation
that round's final review flagged explicitly: the architecture so far only varies prompts/
recipes at the *bucket* granularity, never per-image. A VLM that inspects each image directly
is the natural way to get real per-image granularity without hand-authoring per-image rules.

**Scope for this round**: compares VLM-dynamic prompting against the *zero-shot* baseline only
(`yolov8s-worldv2.pt`, no fine-tuning) — matching Round 1's apples-to-apples setup. Testing
VLM-dynamic prompting on top of Round 4's fine-tuned checkpoints is an explicit, deliberate
follow-up, not built in this round, so that a positive or negative result here can be
attributed to the prompting axis alone, not conflated with the (already-validated) fine-tuning
axis.

## Feasibility validation (this session, empirical)

- `transformers` (4.56.1, already installed, not yet an explicit `requirements.txt` entry) can
  load `Qwen/Qwen2-VL-2B-Instruct` and run real inference on this machine's RTX 5090 — verified
  directly: model downloads (~4.4GB, one-time, then cached), loads in `float16` onto CUDA, and
  produces genuinely image-grounded descriptions, not generic captions. Concretely, on a real
  BDD100K night image tagged `weather: snowy`, the VLM's unprompted output was "...creating a
  stark contrast against the dark night sky **and wet road surface**..." — it picked up the
  snow/wet-road cue from the pixels, not just guessed "night" from darkness alone.
- Inference latency measured directly: ~0.67s/image (batch of 6, warmed up, `float16`, single
  RTX 5090). A full run (4 buckets x 80 images = 320 VLM calls) costs roughly 4 minutes of VLM
  time — cheap enough to run at full scale without a scaled-down variant.
- No network API keys or external LLM/VLM services are configured anywhere in this environment
  (checked `.env`-style files and common credential env vars — none found). This confirms the
  local-open-VLM choice is not just preferred but the only currently-available option without
  new credentials, consistent with the project's fully-local inference pattern so far
  (`YOLOWorld`, CLIP text encoder — no network calls at inference time in any prior round).

## Components

### 1. `vlm_prompt.py` — VLM wrapper and prompt construction

```python
class VLMPromptGenerator:
    def __init__(self, model_id="Qwen/Qwen2-VL-2B-Instruct"):
        # loads the processor and model once (float16, CUDA if available); analogous in
        # spirit to OpenVocabDetector's one-time model load in model.py
    def describe(self, image_path) -> str:
        # one VLM call: "Describe the lighting and weather conditions visible in this
        # driving scene in one short sentence, focused on what would make objects hard
        # to detect." -> returns the generated sentence, stripped
```

Separately, a pure function (offline-testable, no model needed):

```python
def build_vlm_prompts(description, target_classes):
    """把 VLM 生成的場景描述套進每個類別，組成偵測用的 prompt 清單跟翻譯表。
    刻意用最簡單的樣板（"{cls}, {description}"），不疊加額外修辭——上一輪已經證明
    複雜的天候樣板會讓 mAP 變差，這一輪要單獨測試「有沒有看真實影像內容」這個變因，
    不要混入樣板複雜度這個已知的負面因子。"""
    classes = [f"{cls}, {description}" for cls in target_classes]
    prompt_map = {f"{cls}, {description}": cls for cls in target_classes}
    return classes, prompt_map
```

`requirements.txt` gains an explicit `transformers` entry (currently installed only as a
transitive dependency of `ultralytics`/other packages, not declared).

### 2. `model.py` — no change

`OpenVocabDetector.set_classes(classes, prompt_map=None)` already supports being called
repeatedly with a fresh `prompt_map` (this is exactly the mechanism Round 1's weather-prompt
experiment used). No new capability is needed — this round just calls it once per *image*
instead of once per *bucket* for the dynamic condition.

### 3. `run_vlm_prompt_ablation.py` — new script, new structure

Cannot reuse `run_prompt_ablation.py`'s `PROMPT_CONDITIONS` bucket-level loop, because the VLM
prompt varies per image, not per bucket. New per-bucket structure:

```python
detector = OpenVocabDetector(weights=args.weights, classes=TARGET_CLASSES, conf=args.conf)
vlm = VLMPromptGenerator()

for bucket_name in EVAL_BUCKETS:  # night, rain, fog, dusk — all four, unlike Round 4 (fog is
                                   # fine here since this round needs no training data)
    sample = sample_bucket(recs, args.n_per_bucket, args.seed, bucket_name)
    gts_by_class = ...  # same pattern as every prior round

    # Plain condition: explicitly reset to TARGET_CLASSES before every bucket's plain pass —
    # NOT relying on the constructor's initial state, because the previous bucket's
    # vlm-dynamic pass (below) leaves the detector holding whatever per-image prompt it last
    # set_classes()'d to. Without this reset, every bucket after the first would silently run
    # its "plain" condition against a stale dynamic prompt from the prior bucket's last image.
    detector.set_classes(TARGET_CLASSES)
    preds_plain, results_plain = _detect_plain(detector, sample, img_dir)
    map_plain, per_class_plain = mean_average_precision(preds_plain, gts_by_class, TARGET_CLASSES)

    # VLM-dynamic condition: per image, describe -> build prompts -> set_classes -> predict.
    preds_vlm, results_vlm, descriptions = _detect_vlm_dynamic(detector, vlm, sample, img_dir)
    map_vlm, per_class_vlm = mean_average_precision(preds_vlm, gts_by_class, TARGET_CLASSES)
```

`_detect_vlm_dynamic` additionally returns the per-image description strings it generated, so
a handful can be saved alongside example images (see Output).

CLI defaults unchanged from every prior round: `--n-per-bucket 80 --conf 0.001 --display-conf
0.15 --seed 0`.

## Output

`results_vlm_prompt_ablation/report.md`:

| Bucket | #Images | mAP@0.5 (plain) | mAP@0.5 (vlm-dynamic) | Delta |
|---|---|---|---|---|

`results_vlm_prompt_ablation/report_per_class.md`:

| Bucket | Class | AP (plain) | AP (vlm-dynamic) |
|---|---|---|---|

For up to 2 example images per bucket per condition, save both the annotated image (existing
`draw_and_save`/`filter_detections_by_conf` pattern) and, for the VLM condition, a sidecar
`.txt` file containing the exact description the VLM generated for that image — this lets the
final report show concrete qualitative examples of what the VLM actually said, not just the
aggregate number.

The report's own text will note explicitly that `set_classes()` is called once per bucket for
`plain` but once per *image* for `vlm-dynamic` — this is inherent to what's being tested (a
fair mAP comparison, not a fair wall-clock comparison), not an inconsistency to fix.

## Error handling

- Missing image files: same skip pattern as every prior script.
- Empty/degenerate VLM description: no special handling needed — an empty string yields a
  prompt like `"car, "`, a legitimate (if uninteresting) input to CLIP's text encoder, not an
  error condition.

## Testing (offline logic in `test_offline.py`; real-model smoke test separately)

1. `build_vlm_prompts()`: given a description and a small class list, assert the exact
   `classes` list and `prompt_map` contents (pure string formatting, no model needed).
2. Real-model smoke test (not in `test_offline.py`, GPU required): run `VLMPromptGenerator` on
   2-3 real images from different buckets, confirm descriptions are non-empty and plausibly
   related to each image's visible conditions (manual inspection, mirroring what was already
   validated empirically this session).
3. Full run at `n=80` per bucket (all four buckets, matching every prior round's scale) for
   head-to-head comparability with Rounds 1-4.

## Deferred (not in scope for this design)

- VLM-dynamic prompting on top of Round 4's fine-tuned checkpoints — the user's explicit next
  step after this round, not built now, to keep the prompting-axis result uncontaminated by the
  (already-validated) fine-tuning axis.
- VLM-driven *preprocessing recipe* selection (as opposed to prompt generation) —
  `PREPROCESS_RECIPES`'s seam remains available for this but it is a separate axis from
  prompting, not touched here.
- Any prompt-template variation beyond the single `"{cls}, {description}"` form (e.g. trying
  multiple VLM instruction phrasings, or multiple prompt-combination templates) — this round is
  a first pass isolating one variable (image-grounded vs. static content), not a template sweep.
