# Lightweight Per-Bucket Fine-Tuning — Design

Date: 2026-07-18
Status: Approved, not yet implemented

## Purpose

Two prior rounds intervened on this project's zero-shot open-vocabulary detector (YOLO-World)
without touching its weights — prompt engineering (text side) and classical image
preprocessing (image side) — and both produced negative results: plain class-name prompts
beat every prompt variant, and every preprocessing recipe hurt mAP@0.5 relative to raw
images, in every weather bucket. Both rounds point to the same conclusion: the model's
frozen visual representation doesn't understand these weather conditions, and tricks that
leave it frozen can't fix that.

This round tests the one remaining lever that actually touches the model: lightweight
fine-tuning. For each adverse-weather bucket, fine-tune a separate copy of the detector on
that bucket's own training images (freezing the vision backbone and the CLIP text encoder,
training only the neck and detection head), then compare mAP@0.5 against the zero-shot
baseline on the same held-out evaluation images used in every prior round.

## Data constraint (discovered this round, shapes the whole design)

`data/bdd100k/images/100k/train/` is a partial download — only 1,154 of the 69,863 labeled
images in `bdd100k_labels_images_train.json` are actually present on disk. Bucketed:

| Bucket | Train images on disk | GT boxes |
|---|---|---|
| reference_clear_day | 114 | 2,062 |
| night | 639 | 11,540 |
| dusk | 256 | 4,708 |
| rain | 117 | 2,119 |
| fog | 3 | 51 |

`fog` has essentially no trainable data and is excluded from fine-tuning entirely — it stays
zero-shot-only, carried into the final report as an explicit `–` with a documented reason,
not silently dropped. The other three buckets (night/rain/dusk) proceed with per-bucket
fine-tuning: night 639, dusk 256, rain 117 on-disk training images respectively. These counts
are themselves a biased subset (whatever a partial Kaggle download happened to include, not a
random sample of the full BDD100K train split) — this caveat carries into the final report
rather than being glossed over.

## Scope decision: per-bucket, own-bucket-only evaluation

Each bucket gets its own fine-tuned checkpoint, trained and evaluated only on that bucket
(night model → night eval, rain model → rain eval, dusk model → dusk eval). This intentionally
does not test cross-bucket generalization or regression (e.g. whether a night-tuned model gets
worse on rain) — that question is explicitly deferred, not evaluated this round, to keep scope
matched to prior rounds' scale.

## Components

### 1. YOLO-format dataset preparation

New module with a pure, offline-testable conversion function:

```python
def to_yolo_label_lines(record, target_classes, img_w=1280, img_h=720):
    """BDD100K 一筆記錄的 box2d 標註 -> YOLO 格式文字行列表
    （"class_id cx cy w h"，全部正規化到 0-1，class_id 是 target_classes 的索引）。
    只保留 category 在 target_classes 裡的標註框。"""
```

BDD100K images are confirmed fixed at 1280x720 (verified against a random sample of 10 train
images via `cv2.imread` — all returned `(720, 1280)` for `(height, width)`), so this is a
constant, not read per-image.

Box coordinates are clamped to `[0, img_w]` / `[0, img_h]` before normalizing, defensively —
BDD100K's `box2d` values are generally well-formed, but ultralytics' training data loader
errors on out-of-range YOLO labels, and clamping is cheap insurance against a single malformed
box aborting an entire training run.

For each of `night`, `rain`, `dusk` (fog excluded, see above):

1. Take the on-disk `100k/train` records in that bucket, via the existing `bucket_images()`.
2. Split 85/15 into train/val using a deterministic per-`(seed, bucket_name)` RNG (same pattern
   as `sample_bucket` in `data.py`) — this val split is only for monitoring
   training/overfitting during the fine-tune run, and is entirely separate from the
   `100k/val` evaluation images used for the final report (different BDD100K split, zero
   overlap by construction).
3. Symlink the relevant images and write `.txt` label files into a YOLO-format directory tree:
   ```
   yolo_data/<bucket_name>/
     train/images/*.jpg (symlinks)   train/labels/*.txt
     val/images/*.jpg (symlinks)     val/labels/*.txt
     data.yaml
   ```
4. `data.yaml` contains `path`, `train`, `val` (relative paths) and `names` — a dict/list
   matching `TARGET_CLASSES` order and length (`{0: "car", 1: "truck", ..., 8: "traffic
   sign"}`), confirmed against `ultralytics.data.utils.check_det_dataset`'s expected schema
   (`names` with `len(names) == nc`, `train`/`val` keys required).

### 2. Fine-tuning script

New `run_finetune.py`. For each bucket in `{night, rain, dusk}`:

```python
model = YOLOWorld("yolov8s-worldv2.pt")
model.set_classes(TARGET_CLASSES)   # 固定 9 類，跟前幾輪評估用的 plain prompt 條件一致
model.train(
    data=f"yolo_data/{bucket_name}/data.yaml",
    freeze=10,        # 凍結整個 vision backbone（layer 0-9），只微調 neck + WorldDetect head
    epochs=<empirically determined>,
    batch=16,
    imgsz=640,
    project="runs/finetune",
    name=bucket_name,
    patience=<empirically determined>,
)
```

Verified against the installed `ultralytics` (8.4.98) source this session:

- `YOLOWorld.train()` is the generic `Model.train(self, trainer=None, **kwargs)` — `freeze`
  passes through as an ordinary kwarg to the standard `BaseTrainer` freeze logic
  (`engine/trainer.py`), which is not overridden by `WorldTrainer`. `freeze=10` freezes the
  first 10 sequential layers (indices 0-9), which is the entire backbone per
  `cfg/models/v8/yolov8-worldv2.yaml`; the neck (layers 10-21) and `WorldDetect` head (layer
  22) remain trainable.
- The CLIP text encoder is never trained regardless of the `freeze` setting: `WorldTrainer`
  (`models/yolo/world/train.py`) calls `generate_text_embeddings()` once before training,
  caching `.detach()`-ed embeddings that are fed into every batch — the text encoder isn't
  part of `self.model`'s parameter list, so no gradient ever reaches it.
- `.train()` does not structurally lock the checkpoint to closed-set classes — `set_classes()`
  remains fully callable on the saved checkpoint afterward, since `WorldDetect` is a
  contrastive head (dot-products vision features against text embeddings) with no baked-in
  per-class classifier layer. The known real risk is not a structural lock but ordinary
  catastrophic forgetting from updating neck/head weights toward one bucket's narrow
  distribution — mitigated here by freezing the backbone and by each bucket only ever being
  evaluated against its own 9 fixed classes (this project never tests truly novel/unseen
  class names, so narrowing toward `TARGET_CLASSES` costs nothing this project relies on).

Three separate checkpoints result: `runs/finetune/night/weights/best.pt`,
`runs/finetune/rain/weights/best.pt`, `runs/finetune/dusk/weights/best.pt`.

**Epochs and patience are placeholders above, to be pinned down empirically during
implementation** (not guessed): a real short training run on the smallest bucket (rain, 117
images) will be used to observe the train/val loss curve and choose sensible values before
they're committed as exact numbers in the implementation plan — same empirical-verification
discipline used for Round 3's preprocessing std-dev test assertions.

### 3. Evaluation and reporting

New `run_finetune_eval.py`, following the same "two-condition comparison" structure as Round
3's `run_preprocess_ablation.py`:

```python
for bucket_name in ["night", "rain", "fog", "dusk"]:
    sample = sample_bucket(buckets[bucket_name], n=80, seed=0, bucket_name=bucket_name)
    # 跟前兩輪用同一批 100k/val 抽樣圖片，seed=0 保證頭對頭比較

    baseline_detector = OpenVocabDetector(weights="yolov8s-worldv2.pt", classes=TARGET_CLASSES)
    map_baseline, per_class_baseline = ...  # 跑 baseline_detector

    checkpoint = Path(f"runs/finetune/{bucket_name}/weights/best.pt")
    if checkpoint.exists():
        finetuned_detector = OpenVocabDetector(weights=str(checkpoint), classes=TARGET_CLASSES)
        map_finetuned, per_class_finetuned = ...  # 跑 finetuned_detector
    else:
        map_finetuned, per_class_finetuned = None, {c: None for c in TARGET_CLASSES}
        # fog 桶會落在這裡：沒有微調過的權重，維持零樣本基準，報告裡明確顯示「–」
```

`OpenVocabDetector` needs no code changes — `weights` is already a path argument, so pointing
it at a fine-tuned checkpoint instead of the base `.pt` works as-is.

Output, same two-file convention as prior rounds:

- `results_finetune/report.md`: `Bucket | #Images | mAP@0.5 (zero-shot) | mAP@0.5
  (fine-tuned) | Delta` — fog's fine-tuned/delta cells render as `–` via the existing
  `format_ap()`-style None-safety, with a one-line footnote below the table explaining fog was
  excluded from fine-tuning (only 3 on-disk training images).
- `results_finetune/report_per_class.md`: `Bucket | Class | AP (zero-shot) | AP (fine-tuned)`,
  same `format_ap()` None-safety for both missing-GT classes and fog's fine-tuned column.

## Testing (no GPU required for these; pure logic in `test_offline.py`)

1. `to_yolo_label_lines()`: synthetic record with hand-computed known `box2d` pixel
   coordinates -> assert exact normalized `cx cy w h` output; one boundary case (a box
   touching the image edge stays within `[0,1]`); one case where a labeled category is not in
   `target_classes` and is correctly excluded from the output.
2. Train/val split determinism: same `(seed, bucket_name)` -> same split, mirroring
   `sample_bucket`'s existing determinism test.
3. `data.yaml` contents (however it's constructed): `names` matches `TARGET_CLASSES` order and
   length exactly.

Real GPU/model verification (three stages, same discipline as prior rounds):

1. **Data-prep smoke test**: run the conversion on one bucket, manually inspect a couple of
   generated `.txt` files against the source JSON's boxes.
2. **Training smoke test**: short real training run on the smallest bucket (rain, 117 images)
   — this is also where the epoch/patience values in Part 2 get empirically pinned down, and
   where `set_classes()` on the saved checkpoint is confirmed to still return sane detections
   afterward (i.e. the open-vocab mechanism survives training, per the source-code finding
   above).
3. **Eval smoke test**: small-`n` run of `run_finetune_eval.py` against the smoke checkpoint,
   before committing to the full `n=80` run.

## Error handling

- Missing image files: same skip pattern as every prior script (`if not path.exists():
  continue`).
- fog: explicitly not fine-tuned (documented reason, `–` in report), not silently dropped from
  any output.

## Deferred (not in scope for this design)

- Cross-bucket regression checking (does a night-tuned model get worse on rain/dusk/reference)
  — declined this round to keep scope matched to prior rounds' scale; a real question, left
  for a future round if wanted.
- LLM/VLM dynamic prompt generation — the stated next round after this one.
- Hyperparameter sweeps beyond the one empirically-chosen epoch/patience setting — this is a
  lightweight first pass, not an exhaustively tuned training run.
