# VLM Short-Keyword Prompt Ablation — Design

Date: 2026-07-18
Status: Approved, not yet implemented

## Purpose

Round 5 tested VLM-generated per-image prompts (a full sentence describing each image's
visible conditions, folded into `"{cls}, {description}"`) against the plain baseline, and found
it *worse* than every condition tested so far — worse even than Round 1's static per-bucket
templates. The per-class breakdown pointed to a specific mechanism: `person` and `traffic
light` (small/rare classes) collapsed to near-zero AP while `car` (the dominant, frequent
class) degraded far less severely. This is consistent with prompt *length* diluting the
class-name signal in CLIP's text embedding, not with image-grounding itself being harmful.

This round isolates that one variable: same VLM, same image, same template structure, but the
VLM is instructed to answer in 2-4 words instead of a full sentence. If the short-keyword
condition recovers most of the gap versus the long-sentence condition, that confirms length was
the dominant factor. If it doesn't, image-grounded VLM prompting is a dead end regardless of
brevity, which is itself a useful, sharper negative result than Round 5's alone.

## Feasibility validation (this session, empirical)

- A short-keyword instruction (`"In 2-4 words, name the main condition in this driving scene
  that would make objects hard to detect (e.g. low light, heavy rain, dense fog, glare)."`)
  produces genuinely short (1-2 word), image-grounded output — verified directly against real
  BDD100K images: `"Low light"` for two different night images, `"Rain"` for a rainy-daytime
  image. The model naturally stops after the short answer even with the *same* `max_new_tokens
  =50` ceiling used for the long-sentence condition in Round 5 (verified directly — it does not
  ramble to fill the token budget), so no new generation parameter is needed; only the
  instruction text differs between conditions.
- `Qwen/Qwen2-VL-2B-Instruct`'s default generation config has `do_sample=True` (temperature
  0.01, top_p 0.001) — near-deterministic but not bit-exact guaranteed across separate runs.
  Rather than citing Round 5's already-committed long-sentence numbers for a three-way
  comparison, this round re-runs the long-sentence condition fresh, in the same script
  execution as the new short-keyword condition, so all three conditions (plain / vlm_long /
  vlm_short) come from one run and are directly comparable without cross-session drift.

## Components

### 1. `vlm_prompt.py` — add a configurable instruction and a short-prompt constant

```python
DESCRIBE_PROMPT = (
    "Describe the lighting and weather conditions visible in this driving scene "
    "in one short sentence, focused on what would make objects hard to detect."
)  # unchanged from Round 5

SHORT_DESCRIBE_PROMPT = (
    "In 2-4 words, name the main condition in this driving scene that would "
    "make objects hard to detect (e.g. low light, heavy rain, dense fog, glare)."
)

class VLMPromptGenerator:
    def describe(self, image_path, instruction=DESCRIBE_PROMPT):
        # internals unchanged from Round 5 — the hardcoded DESCRIBE_PROMPT becomes a
        # parameter with the same value as its default, so existing callers are unaffected
        ...
```

Pure interface extension, backward compatible — any caller that doesn't pass `instruction`
gets Round 5's exact original behavior.

### 2. `run_vlm_prompt_ablation.py` — restructured into a three-condition loop

Restructured in place (this is the same experiment lineage, extended — matching how Round 2
restructured `run_prompt_ablation.py` in place rather than forking a new script), following
Round 1's `PROMPT_CONDITIONS` pattern adapted for per-image dynamic conditions:

```python
VLM_CONDITIONS = [
    ("vlm_long", DESCRIBE_PROMPT),
    ("vlm_short", SHORT_DESCRIBE_PROMPT),
]
```

Per bucket: reset `detector.set_classes(TARGET_CLASSES)` and run `plain` (carrying forward
Round 5's reset-fix, still required so a later bucket's `plain` condition never inherits a
leftover per-image prompt from the previous bucket's last VLM condition). Then run
`vlm_long` and `vlm_short` in sequence — no reset needed *between* them, since both are
per-image dynamic conditions that call `set_classes()` fresh for every image regardless of the
detector's prior state.

### 3. Output — three-way comparison

`results_vlm_prompt_ablation/report.md` (overwrites Round 5's two-condition version with a
three-condition one — this is the same experiment lineage, not a new results directory):

| Bucket | #Images | mAP@0.5 (plain) | mAP@0.5 (vlm_long) | Δ long | mAP@0.5 (vlm_short) | Δ short |
|---|---|---|---|---|---|---|

`results_vlm_prompt_ablation/report_per_class.md`:

| Bucket | Class | AP (plain) | AP (vlm_long) | AP (vlm_short) |
|---|---|---|---|---|

Example images and description sidecars follow Round 5's convention, extended to both dynamic
conditions (`{bucket}_vlm_long_{name}.jpg`/`.txt`, `{bucket}_vlm_short_{name}.jpg`/`.txt`) — up
to 2 images per bucket per condition, so the same source image's long vs. short description can
be compared side by side where they overlap.

## Error handling

Unchanged from Round 5: missing image files are skipped; no new exception paths introduced by
the `instruction` parameter (it's just a different string passed into the same VLM call).

## Testing

No new offline-testable logic — `instruction` is a pure interface parameter, not a new logic
branch. Real-model smoke test: run `describe(image, SHORT_DESCRIBE_PROMPT)` on a few real
images from different buckets, manually confirm outputs are genuinely short (2-4 words) and
plausible. Full run at `--n-per-bucket 80`, matching every prior round's scale.

## Deferred (not in scope for this design)

- VLM prompting (long or short) on top of Round 4's fine-tuned checkpoints — not yet scheduled.
- Further keyword-extraction refinement (e.g. constraining to a fixed vocabulary, or using a
  smaller model dedicated to classification) — this round tests only the length variable, not
  vocabulary strategy.
