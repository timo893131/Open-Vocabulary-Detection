# VLM Dynamic Prompt Ablation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Compare zero-shot mAP@0.5 between plain class-name prompts and prompts that a
vision-language model (VLM) dynamically generates per-image (by looking at that image's actual
visible conditions), across all four weather buckets (night/rain/fog/dusk), against the same
zero-shot baseline used in every prior round.

**Architecture:** Two new files. `vlm_prompt.py` wraps a local VLM (`Qwen/Qwen2-VL-2B-Instruct`
via `transformers`) with a one-call-per-image `describe()` method, plus a pure function that
folds the resulting description into a per-class prompt list (mirroring the existing
`prompt_map` translation mechanism from Round 1). `run_vlm_prompt_ablation.py` is a new CLI
script — it cannot reuse Round 1's bucket-level `PROMPT_CONDITIONS` loop, because the VLM
prompt varies per *image*, not per bucket. `model.py`, `data.py`, `evaluate.py`, `visualize.py`
are **not modified** — `OpenVocabDetector.set_classes(classes, prompt_map=...)` already
supports being called repeatedly with a fresh `prompt_map`, which is exactly the mechanism this
round needs, just invoked once per image instead of once per bucket.

**Tech Stack:** `transformers` (already installed, gaining an explicit `requirements.txt`
entry), `Qwen/Qwen2-VL-2B-Instruct` (local inference, no network calls at eval time beyond the
one-time model download — already cached in this environment from this session's feasibility
check).

## Global Constraints

- VLM model id is fixed: `Qwen/Qwen2-VL-2B-Instruct`, loaded via `transformers`'
  `Qwen2VLForConditionalGeneration` + `AutoProcessor`, `dtype=torch.float16`, device
  `"cuda" if torch.cuda.is_available() else "cpu"` — this exact combination was empirically
  validated this session (loads, runs, produces image-grounded descriptions, ~0.67s/image).
- The VLM instruction text is fixed verbatim: `"Describe the lighting and weather conditions
  visible in this driving scene in one short sentence, focused on what would make objects hard
  to detect."` — do not rephrase it; it was validated empirically this session against real
  BDD100K images across multiple buckets.
- Prompt template is fixed verbatim: `f"{cls}, {description}"` — deliberately simple (not a
  multi-clause template), so this round isolates one variable (image-grounded vs. static
  content) without reintroducing the template-complexity confound Round 1 already found to hurt
  mAP.
- **Critical correctness requirement**: `OpenVocabDetector.set_classes(TARGET_CLASSES)` (no
  `prompt_map`) must be called explicitly at the start of every bucket's *plain* condition —
  not relied upon from the constructor's initial state. The prior bucket's *vlm-dynamic*
  condition leaves the detector holding whatever per-image prompt it last set via
  `set_classes()`; without an explicit reset, every bucket after the first would silently
  compute its "plain" mAP against a leftover dynamic prompt from the previous bucket's last
  image instead of the true plain baseline. This is a real bug caught during this plan's
  design — Task 2's smoke test includes a specific cross-check for it (see Task 2, Step 3).
- `EVAL_BUCKET_NAMES = ["night", "rain", "fog", "dusk"]` — all four buckets, unlike Round 4
  (this round needs no training data, so fog is not excluded).
- CLI defaults match every prior round exactly: `--n-per-bucket 80 --conf 0.001 --display-conf
  0.15 --seed 0`.
- `requirements.txt` gains one new line: `transformers` (currently installed only as a
  transitive dependency, not declared).
- `.gitignore` gains one new line: `results_vlm_prompt_ablation/`.
- `model.py`, `data.py`, `evaluate.py`, `visualize.py` are not modified. Every consuming task
  treats their existing public functions as fixed interfaces.
- Scope for this round is the zero-shot baseline (`yolov8s-worldv2.pt`) only — comparing
  VLM-dynamic prompting against Round 4's fine-tuned checkpoints is an explicit, deliberate
  follow-up, not built here.

---

### Task 1: `vlm_prompt.py` — VLM wrapper and prompt construction

**Files:**
- Create: `vlm_prompt.py`
- Modify: `requirements.txt`, `.gitignore`
- Test: `test_offline.py`

**Interfaces:**
- Produces: `VLMPromptGenerator` class with `describe(image_path) -> str`;
  `build_vlm_prompts(description, target_classes) -> (list[str], dict[str, str])` (returns
  `(classes, prompt_map)`).
- Consumes: nothing from other tasks — this is the first task.

- [ ] **Step 1: Add `transformers` to `requirements.txt` and `results_vlm_prompt_ablation/` to `.gitignore`**

`requirements.txt` (add as a new line, anywhere — e.g. after `opencv-python`):
```
transformers
```

`.gitignore` (add as a new line, grouped with the other `results_*` entries):
```
results_vlm_prompt_ablation/
```

- [ ] **Step 2: Write the failing test for `build_vlm_prompts`**

Add this block to `test_offline.py` (after the existing `write_data_yaml` test section — the
last block before the summary prints, added in the fine-tuning round — before the final two
summary `print()` calls):

```python
print("\n=== vlm_prompt.py build_vlm_prompts 測試 ===")
from vlm_prompt import build_vlm_prompts

classes, prompt_map = build_vlm_prompts("a dark rainy night scene", ["car", "person"])
assert classes == ["car, a dark rainy night scene", "person, a dark rainy night scene"], classes
assert prompt_map == {
    "car, a dark rainy night scene": "car",
    "person, a dark rainy night scene": "person",
}, prompt_map
print("  build_vlm_prompts 組合符合預期")
```

- [ ] **Step 3: Run test to verify it fails**

Run: `python test_offline.py`
Expected: `ModuleNotFoundError: No module named 'vlm_prompt'`

- [ ] **Step 4: Write `vlm_prompt.py`**

```python
"""
VLM 動態 prompt 生成：讓視覺語言模型直接看每張圖片的內容，生成該圖片專屬的
場景描述，再套進偵測 prompt 裡。跟前幾輪的天候樣板不同——樣板是每個桶固定
一句話，這裡是每張圖片各自生成，真正做到跟影像內容綁定的細粒度。
"""
import torch
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
from PIL import Image

DESCRIBE_PROMPT = (
    "Describe the lighting and weather conditions visible in this driving scene "
    "in one short sentence, focused on what would make objects hard to detect."
)


class VLMPromptGenerator:
    def __init__(self, model_id="Qwen/Qwen2-VL-2B-Instruct"):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = Qwen2VLForConditionalGeneration.from_pretrained(
            model_id, dtype=torch.float16, device_map=self.device
        )

    def describe(self, image_path):
        """對單張圖片跑一次 VLM 推論，回傳生成的場景描述（去除頭尾空白）。"""
        image = Image.open(image_path)
        messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": DESCRIBE_PROMPT}]}]
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[text], images=[image], return_tensors="pt").to(self.device)
        out = self.model.generate(**inputs, max_new_tokens=50)
        result = self.processor.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        return result[0].strip()


def build_vlm_prompts(description, target_classes):
    """把 VLM 生成的場景描述套進每個類別，組成偵測用的 prompt 清單跟翻譯表。
    刻意用最簡單的樣板（"{cls}, {description}"），不疊加額外修辭——上一輪已經證明
    複雜的天候樣板會讓 mAP 變差，這一輪要單獨測試「有沒有看真實影像內容」這個變因，
    不要混入樣板複雜度這個已知的負面因子。"""
    classes = [f"{cls}, {description}" for cls in target_classes]
    prompt_map = {f"{cls}, {description}": cls for cls in target_classes}
    return classes, prompt_map
```

- [ ] **Step 5: Run test to verify it passes**

Run: `python test_offline.py`
Expected: all assertions pass, ends with the existing final summary line.

- [ ] **Step 6: Smoke-verify `VLMPromptGenerator` against real images**

```bash
source /usr/local/anaconda3/etc/profile.d/conda.sh && conda activate clipenv
python -c "
from vlm_prompt import VLMPromptGenerator
from data import load_labels, bucket_images, sample_bucket

vlm = VLMPromptGenerator()
records = load_labels('data/bdd100k/labels/bdd100k_labels_images_val.json')
buckets = bucket_images(records)

for bucket_name in ['night', 'fog']:
    sample = sample_bucket(buckets[bucket_name], 2, 0, bucket_name)
    for rec in sample:
        desc = vlm.describe(f'data/bdd100k/images/100k/val/{rec[\"name\"]}')
        print(f'[{bucket_name}] {rec[\"name\"]}: {desc}')
"
```
Expected: no traceback (first run downloads ~4.4GB of model weights if not already cached from
earlier work in this environment — this is a one-time cost). Prints 4 lines (2 per bucket),
each a non-empty, plausible English sentence about lighting/weather conditions. Read each one
and confirm it's actually related to that bucket's condition (e.g. night images should mention
darkness/lights, not daylight) — this is a manual plausibility check, not an exact-match
assertion, since VLM output isn't deterministic phrasing-for-phrasing across runs.

- [ ] **Step 7: Commit**

```bash
git add requirements.txt .gitignore vlm_prompt.py test_offline.py
git commit -m "Add vlm_prompt.py: local VLM per-image scene description and prompt construction"
```

---

### Task 2: `run_vlm_prompt_ablation.py` — plain vs. VLM-dynamic comparison

**Files:**
- Create: `run_vlm_prompt_ablation.py`

**Interfaces:**
- Consumes: `load_labels`, `bucket_images`, `ground_truth_boxes`, `TARGET_CLASSES`,
  `sample_bucket` from `data.py`; `OpenVocabDetector` from `model.py`;
  `mean_average_precision`, `format_ap` from `evaluate.py`; `draw_and_save`,
  `filter_detections_by_conf` from `visualize.py`; `VLMPromptGenerator`, `build_vlm_prompts`
  from `vlm_prompt.py` (Task 1).

- [ ] **Step 1: Write `run_vlm_prompt_ablation.py`**

```python
"""
VLM 動態 prompt 消融實驗：比較「固定用 plain 類別名稱」跟「VLM 逐張圖片生成
場景描述、套進偵測 prompt」這兩種條件在四個天候桶（夜間/雨天/濃霧/黃昏）上的
mAP@0.5 差異。跟前幾輪的天候樣板消融不同，VLM 描述是每張圖片各自生成，真正
做到影像內容層級的細粒度，而不是每個桶共用同一句固定樣板。

用法：
    python run_vlm_prompt_ablation.py --images data/bdd100k/images/100k/val \
                                       --labels data/bdd100k/labels/bdd100k_labels_images_val.json \
                                       --n-per-bucket 80
"""
import argparse
from pathlib import Path

from data import load_labels, bucket_images, ground_truth_boxes, TARGET_CLASSES, sample_bucket
from model import OpenVocabDetector
from evaluate import mean_average_precision, format_ap
from visualize import draw_and_save, filter_detections_by_conf
from vlm_prompt import VLMPromptGenerator, build_vlm_prompts

EVAL_BUCKET_NAMES = ["night", "rain", "fog", "dusk"]


def _detect_plain(detector, sample, img_dir):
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


def _detect_vlm_dynamic(detector, vlm, sample, img_dir):
    preds_by_class = {c: [] for c in TARGET_CLASSES}
    per_image_dets = []
    descriptions = {}
    for rec in sample:
        img_path = img_dir / rec["name"]
        if not img_path.exists():
            continue
        description = vlm.describe(str(img_path))
        classes, prompt_map = build_vlm_prompts(description, TARGET_CLASSES)
        detector.set_classes(classes, prompt_map=prompt_map)
        dets = detector.predict(str(img_path))
        for cls_name, conf, box in dets:
            if cls_name in preds_by_class:
                preds_by_class[cls_name].append((conf, box))
        per_image_dets.append((rec, dets))
        descriptions[rec["name"]] = description
    return preds_by_class, per_image_dets, descriptions


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True, help="BDD100K 圖片資料夾（跟前幾輪用同一份，100k/val）")
    ap.add_argument("--labels", required=True, help="BDD100K det_20 驗證集 label json")
    ap.add_argument("--n-per-bucket", type=int, default=80, help="每個天候桶取樣幾張，預設跟前幾輪一致才能做頭對頭比較")
    ap.add_argument("--out", default="results_vlm_prompt_ablation")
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

    detector = OpenVocabDetector(weights=args.weights, classes=TARGET_CLASSES, conf=args.conf)
    vlm = VLMPromptGenerator()

    report_rows = []       # (bucket_name, n, mAP_plain, mAP_vlm)
    per_class_rows = []    # (bucket_name, class_name, {plain: AP, vlm: AP})

    for bucket_name in EVAL_BUCKET_NAMES:
        recs = buckets.get(bucket_name, [])
        sample = sample_bucket(recs, args.n_per_bucket, args.seed, bucket_name)

        gts_by_class = {c: [] for c in TARGET_CLASSES}
        for rec in sample:
            if not (img_dir / rec["name"]).exists():
                continue
            for cls_name, box in ground_truth_boxes(rec):
                gts_by_class[cls_name].append(box)

        # 每個桶開始跑 plain 條件前，明確重設回 TARGET_CLASSES——上一個桶的
        # vlm-dynamic 條件跑到最後，偵測器會停在「最後一張圖片專屬」的動態
        # prompt 上，不重設的話這個桶的 plain 條件會悄悄用到上一桶最後一張圖
        # 的殘留 prompt，而不是真正的 plain 基準。
        detector.set_classes(TARGET_CLASSES)
        preds_plain, results_plain = _detect_plain(detector, sample, img_dir)
        map_plain, per_class_plain = mean_average_precision(preds_plain, gts_by_class, TARGET_CLASSES)

        preds_vlm, results_vlm, descriptions = _detect_vlm_dynamic(detector, vlm, sample, img_dir)
        map_vlm, per_class_vlm = mean_average_precision(preds_vlm, gts_by_class, TARGET_CLASSES)

        report_rows.append((bucket_name, len(sample), map_plain, map_vlm))
        delta = map_vlm - map_plain
        print(f"[{bucket_name}] n={len(sample)}  plain={map_plain:.3f}  vlm={map_vlm:.3f}  delta={delta:+.3f}")

        for cls_name in TARGET_CLASSES:
            per_class_rows.append((
                bucket_name,
                cls_name,
                {"plain": per_class_plain[cls_name], "vlm": per_class_vlm[cls_name]},
            ))

        for rec, dets in results_plain[:2]:
            dets_for_display = filter_detections_by_conf(dets, args.display_conf)
            draw_and_save(img_dir / rec["name"], dets_for_display, out_dir / f"{bucket_name}_plain_{rec['name']}")
        for rec, dets in results_vlm[:2]:
            dets_for_display = filter_detections_by_conf(dets, args.display_conf)
            draw_and_save(img_dir / rec["name"], dets_for_display, out_dir / f"{bucket_name}_vlm_{rec['name']}")
            desc = descriptions.get(rec["name"], "")
            (out_dir / f"{bucket_name}_vlm_{rec['name']}.txt").write_text(desc, encoding="utf-8")

    with open(out_dir / "report.md", "w", encoding="utf-8") as f:
        f.write("| Bucket | #Images | mAP@0.5 (plain) | mAP@0.5 (vlm-dynamic) | Delta |\n")
        f.write("|---|---|---|---|---|\n")
        for name, n, m_plain, m_vlm in report_rows:
            delta = m_vlm - m_plain
            f.write(f"| {name} | {n} | {m_plain:.3f} | {m_vlm:.3f} | {delta:+.3f} |\n")
        f.write(
            "\n*註：plain 條件每個桶只呼叫一次 `set_classes()`，"
            "vlm-dynamic 條件則是每張圖片各呼叫一次（重新編碼該圖片專屬的 prompt）——"
            "這是本實驗刻意的設計，比較的是 mAP，不是耗時。*\n"
        )

    with open(out_dir / "report_per_class.md", "w", encoding="utf-8") as f:
        f.write("| Bucket | Class | AP (plain) | AP (vlm-dynamic) |\n")
        f.write("|---|---|---|---|\n")
        for bucket_name, cls_name, aps in per_class_rows:
            f.write(f"| {bucket_name} | {cls_name} | {format_ap(aps['plain'])} | {format_ap(aps['vlm'])} |\n")

    print(f"\n已將對照範例圖與 report.md / report_per_class.md 寫入 {out_dir}/")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Smoke-verify with real data (small n)**

```bash
source /usr/local/anaconda3/etc/profile.d/conda.sh && conda activate clipenv
python run_vlm_prompt_ablation.py \
  --images data/bdd100k/images/100k/val \
  --labels data/bdd100k/labels/bdd100k_labels_images_val.json \
  --n-per-bucket 5 \
  --out results_vlm_prompt_ablation_smoke
```
Expected: no traceback; 4 bucket lines printed (night/rain/fog/dusk), each with
`plain=... vlm=... delta=...`. `results_vlm_prompt_ablation_smoke/report.md` has a 5-column
table with 4 data rows plus the `set_classes()` footnote.
`results_vlm_prompt_ablation_smoke/report_per_class.md` has a 4-column table with 36 data rows.
The output directory contains up to `4 buckets x 2 conditions x 2 images = 16` example images
(named `{bucket}_{plain|vlm}_{name}.jpg`), plus up to 8 `.txt` sidecar files (one per saved
`_vlm_` image) containing the VLM's description for that image.

- [ ] **Step 3: Verify the plain-condition reset fix — cross-check against `run_prompt_ablation.py`**

This step exists specifically to catch the bug described in the Global Constraints section
(bucket 2+'s plain condition silently using a leftover dynamic prompt from bucket 1's last
image) if the fix is missing or wrong.

```bash
source /usr/local/anaconda3/etc/profile.d/conda.sh && conda activate clipenv
python run_prompt_ablation.py \
  --images data/bdd100k/images/100k/val \
  --labels data/bdd100k/labels/bdd100k_labels_images_val.json \
  --n-per-bucket 5 \
  --out results_prompt_ablation_crosscheck
```

Read `results_prompt_ablation_crosscheck/report.md`'s `mAP@0.5 (plain)` column and compare it,
bucket by bucket (night/rain/fog/dusk), against `results_vlm_prompt_ablation_smoke/report.md`'s
`mAP@0.5 (plain)` column from Step 2. Both scripts construct the detector identically
(`classes=TARGET_CLASSES`, same `conf`) and sample identically (`sample_bucket` with the same
`seed=0`, same `--n-per-bucket 5`), so **every bucket's plain mAP must match exactly** between
the two reports — especially `rain`, `fog`, and `dusk` (buckets 2, 3, 4 in iteration order,
the ones vulnerable to contamination from a prior bucket's leftover dynamic prompt). If any
bucket's plain mAP differs between the two reports, the reset fix is missing or misplaced —
do not proceed to commit; fix `run_vlm_prompt_ablation.py` and re-run both commands to confirm
an exact match before continuing.

- [ ] **Step 4: Clean up smoke output and commit**

```bash
rm -rf results_vlm_prompt_ablation_smoke results_prompt_ablation_crosscheck
git add run_vlm_prompt_ablation.py
git commit -m "Add run_vlm_prompt_ablation.py: plain vs VLM-dynamic per-image prompt comparison"
```

---

### Task 3: Full run and final report

**Files:**
- None (execution only — all code already exists from Tasks 1-2)

- [ ] **Step 1: Run the full evaluation**

```bash
source /usr/local/anaconda3/etc/profile.d/conda.sh && conda activate clipenv
python run_vlm_prompt_ablation.py \
  --images data/bdd100k/images/100k/val \
  --labels data/bdd100k/labels/bdd100k_labels_images_val.json \
  --n-per-bucket 80 \
  --out results_vlm_prompt_ablation
```
Expected: no traceback; 4 bucket lines. This will take a few minutes — VLM inference alone
costs roughly 320 images x ~0.67s/image (measured this session) = ~4 minutes, plus detector
inference and CLIP re-encoding overhead. Let it run to completion; a several-minute runtime is
expected, not a hang. `results_vlm_prompt_ablation/report.md` has 4 data rows;
`results_vlm_prompt_ablation/report_per_class.md` has 36 data rows.

- [ ] **Step 2: Read the reports and record the numbers**

Read `results_vlm_prompt_ablation/report.md` and `results_vlm_prompt_ablation/report_per_class.md`
in full. These are the deliverables — report the complete contents back, including: does
VLM-dynamic prompting beat the plain baseline in any bucket (the central question this round
exists to answer)? How does it compare to Round 1's static weather/clip-style prompt
conditions, which both lost to plain (`results_prompt_ablation/report.md`) — does looking at
real image content do better than a static per-bucket template, even if it still doesn't beat
plain? Read a few of the saved `.txt` description sidecar files in `results_vlm_prompt_ablation/`
and quote 2-3 of them in the report as concrete qualitative examples of what the VLM actually
generated. As a sanity check, compare this round's freshly-computed plain-condition baseline
against the same buckets' numbers already on record in `results_prompt_ablation/report.md` and
`results_finetune/report.md` (same sampling protocol/seed — should match exactly, per the
established cross-round reproducibility pattern from Round 4).

- [ ] **Step 3: Commit the final reports**

```bash
git add -f results_vlm_prompt_ablation/report.md results_vlm_prompt_ablation/report_per_class.md
git commit -m "Add VLM dynamic prompt ablation report (plain vs per-image VLM-generated prompts, per-class breakdown)"
```

(`-f` is required because `results_vlm_prompt_ablation/` is gitignored as a directory, per
Task 1 — this intentionally force-adds only the two report files, not the example-image/
description-sidecar directory.)
