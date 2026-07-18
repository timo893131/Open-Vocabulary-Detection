# VLM Short-Keyword Prompt Ablation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Extend Round 5's plain-vs-VLM-dynamic prompt ablation into a three-way comparison
(plain / vlm_long / vlm_short) to isolate whether Round 5's negative result was caused by
prompt *length* (a full 20-35 word sentence diluting the class-name signal in CLIP's text
embedding) rather than by image-grounding itself.

**Architecture:** Two existing files are modified in place (same experiment lineage as Round 5,
extended — matching how Round 2 restructured `run_prompt_ablation.py` in place rather than
forking a new script). `vlm_prompt.py` gains a new `SHORT_DESCRIBE_PROMPT` instruction constant
and an `instruction` parameter on `VLMPromptGenerator.describe()` (defaulting to the existing
`DESCRIBE_PROMPT`, so it's a pure backward-compatible extension). `run_vlm_prompt_ablation.py`
is restructured from a two-condition (plain/vlm) script into a three-condition loop
(plain/vlm_long/vlm_short), reusing Round 5's detector-reset fix unchanged. `model.py`,
`data.py`, `evaluate.py`, `visualize.py` are not touched.

**Tech Stack:** Same as Round 5 — `transformers`, `Qwen/Qwen2-VL-2B-Instruct`, local inference.

## Global Constraints

- `SHORT_DESCRIBE_PROMPT` is fixed verbatim: `"In 2-4 words, name the main condition in this
  driving scene that would make objects hard to detect (e.g. low light, heavy rain, dense fog,
  glare)."` — validated empirically this session against real BDD100K images (produced `"Low
  light"`, `"Rain"` — genuinely short, image-grounded output).
- `max_new_tokens=50` in `describe()` stays unchanged for both instructions — verified
  empirically this session that the short instruction naturally stops well before that ceiling
  (does not ramble to fill the budget), so no new generation parameter is needed. Only the
  instruction text differs between conditions — this keeps the ablation to a single variable.
- `VLM_CONDITIONS = [("vlm_long", DESCRIBE_PROMPT), ("vlm_short", SHORT_DESCRIBE_PROMPT)]` order
  matters for report column order — `vlm_long` before `vlm_short` throughout.
- The detector-reset requirement from Round 5 still applies and is unchanged: every bucket's
  `plain` condition must start with an explicit `detector.set_classes(TARGET_CLASSES)` call, not
  rely on carryover state. No reset is needed *between* `vlm_long` and `vlm_short` — both are
  per-image dynamic conditions that call `set_classes()` fresh for every single image regardless
  of the detector's prior state, so the first image of `vlm_short` already overwrites whatever
  `vlm_long`'s last image left behind before any prediction happens.
- CLI defaults unchanged from every prior round: `--n-per-bucket 80 --conf 0.001 --display-conf
  0.15 --seed 0`.
- `results_vlm_prompt_ablation/report.md` and `report_per_class.md` are **overwritten in place**
  with the new three-condition format — this is the same results directory as Round 5, not a
  new one (matching how Round 2 overwrote `run_prompt_ablation.py`'s report format in place; the
  old two-condition version remains recoverable via `git log` on the prior commit).
- `model.py`, `data.py`, `evaluate.py`, `visualize.py` are not modified.

---

### Task 1: `vlm_prompt.py` — configurable instruction + short-prompt constant

**Files:**
- Modify: `vlm_prompt.py`

**Interfaces:**
- Produces: `SHORT_DESCRIBE_PROMPT` (module-level constant);
  `VLMPromptGenerator.describe(image_path, instruction=DESCRIBE_PROMPT) -> str` (extended
  signature, backward compatible — existing calls with no `instruction` argument behave exactly
  as in Round 5).
- Consumes: nothing new.

- [ ] **Step 1: Modify `vlm_prompt.py`**

Replace the current file content (currently: `DESCRIBE_PROMPT` constant, then the
`VLMPromptGenerator` class with a hardcoded-`DESCRIBE_PROMPT` `describe()` method, then
`build_vlm_prompts()` — unchanged, not shown below) with:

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

SHORT_DESCRIBE_PROMPT = (
    "In 2-4 words, name the main condition in this driving scene that would "
    "make objects hard to detect (e.g. low light, heavy rain, dense fog, glare)."
)


class VLMPromptGenerator:
    def __init__(self, model_id="Qwen/Qwen2-VL-2B-Instruct"):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = Qwen2VLForConditionalGeneration.from_pretrained(
            model_id, dtype=torch.float16, device_map=self.device
        )

    def describe(self, image_path, instruction=DESCRIBE_PROMPT):
        """對單張圖片跑一次 VLM 推論，回傳生成的場景描述（去除頭尾空白）。
        instruction 決定要 VLM 生成長句子還是短詞——預設沿用原本的長句子指令，
        呼叫端可傳入 SHORT_DESCRIBE_PROMPT 改成短詞模式，內部推論邏輯完全不變。"""
        image = Image.open(image_path)
        messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": instruction}]}]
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

(Only `DESCRIBE_PROMPT`'s block gained a sibling `SHORT_DESCRIBE_PROMPT` block, and `describe()`
gained the `instruction=DESCRIBE_PROMPT` parameter plus one doc-comment sentence.
`build_vlm_prompts()` is byte-for-byte unchanged from Round 5.)

- [ ] **Step 2: Run the existing offline test suite to confirm no regression**

Run: `python test_offline.py`
Expected: all assertions pass, including the existing `build_vlm_prompts` test — this file has
no new offline-testable logic (the `instruction` parameter is a pure interface extension, not a
new branch), so this step is a regression check, not a new-test step.

- [ ] **Step 3: Smoke-verify the short instruction against real images**

```bash
source /usr/local/anaconda3/etc/profile.d/conda.sh && conda activate clipenv
python -c "
from vlm_prompt import VLMPromptGenerator, SHORT_DESCRIBE_PROMPT
from data import load_labels, bucket_images, sample_bucket

vlm = VLMPromptGenerator()
records = load_labels('data/bdd100k/labels/bdd100k_labels_images_val.json')
buckets = bucket_images(records)

for bucket_name in ['night', 'rain']:
    sample = sample_bucket(buckets[bucket_name], 2, 0, bucket_name)
    for rec in sample:
        desc = vlm.describe(f'data/bdd100k/images/100k/val/{rec[\"name\"]}', instruction=SHORT_DESCRIBE_PROMPT)
        print(f'[{bucket_name}] {rec[\"name\"]}: {desc!r}')
"
```
Expected: no traceback. Prints 4 lines (2 per bucket), each a short (roughly 1-4 word) phrase
plausibly related to that bucket's condition (night → something like "Low light"; rain →
something like "Rain" or "Wet road") — manual plausibility check, not an exact-match assertion,
since VLM output isn't guaranteed identical phrasing across runs (the model's generation config
uses near-zero-temperature sampling, not strict greedy decoding).

- [ ] **Step 4: Commit**

```bash
git add vlm_prompt.py
git commit -m "Add SHORT_DESCRIBE_PROMPT and configurable instruction to VLMPromptGenerator.describe()"
```

---

### Task 2: `run_vlm_prompt_ablation.py` — three-condition restructure

**Files:**
- Modify: `run_vlm_prompt_ablation.py`

**Interfaces:**
- Consumes: `SHORT_DESCRIBE_PROMPT`, `DESCRIBE_PROMPT` (new import), `VLMPromptGenerator`,
  `build_vlm_prompts` from `vlm_prompt.py` (Task 1). All other imports (`data.py`, `model.py`,
  `evaluate.py`, `visualize.py`) unchanged from Round 5.

- [ ] **Step 1: Replace `run_vlm_prompt_ablation.py`'s content**

Replace the entire file with:

```python
"""
VLM 動態 prompt 消融實驗：比較「固定用 plain 類別名稱」跟兩種 VLM 逐張圖片動態生成
prompt 的條件（長句子描述 vs 2-4 字短詞）在四個天候桶（夜間/雨天/濃霧/黃昏）上的
mAP@0.5 差異。短詞條件是用來驗證：上一輪長句子條件輸給 plain，到底是因為「VLM 看
了真實影像內容」本身有害，還是單純因為句子太長稀釋了 CLIP 文字嵌入裡類別名稱的訊號。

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
from vlm_prompt import VLMPromptGenerator, build_vlm_prompts, DESCRIBE_PROMPT, SHORT_DESCRIBE_PROMPT

EVAL_BUCKET_NAMES = ["night", "rain", "fog", "dusk"]
VLM_CONDITIONS = [
    ("vlm_long", DESCRIBE_PROMPT),
    ("vlm_short", SHORT_DESCRIBE_PROMPT),
]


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


def _detect_vlm_dynamic(detector, vlm, sample, img_dir, instruction):
    preds_by_class = {c: [] for c in TARGET_CLASSES}
    per_image_dets = []
    descriptions = {}
    for rec in sample:
        img_path = img_dir / rec["name"]
        if not img_path.exists():
            continue
        description = vlm.describe(str(img_path), instruction=instruction)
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

    report_rows = []       # (bucket_name, n, mAP_plain, {condition_label: mAP})
    per_class_rows = []    # (bucket_name, class_name, {"plain": AP, "vlm_long": AP, "vlm_short": AP})

    for bucket_name in EVAL_BUCKET_NAMES:
        recs = buckets.get(bucket_name, [])
        sample = sample_bucket(recs, args.n_per_bucket, args.seed, bucket_name)

        gts_by_class = {c: [] for c in TARGET_CLASSES}
        for rec in sample:
            if not (img_dir / rec["name"]).exists():
                continue
            for cls_name, box in ground_truth_boxes(rec):
                gts_by_class[cls_name].append(box)

        # 每個桶開始跑 plain 條件前，明確重設回 TARGET_CLASSES——上一個桶最後一個
        # VLM 動態條件跑到最後，偵測器會停在「最後一張圖片專屬」的動態 prompt 上，
        # 不重設的話這個桶的 plain 條件會悄悄用到上一桶最後一張圖的殘留 prompt，
        # 而不是真正的 plain 基準。VLM 動態條件之間則不需要重設，因為每張圖片都會
        # 重新呼叫一次 set_classes()，本來就會覆蓋掉前一個條件的殘留狀態。
        detector.set_classes(TARGET_CLASSES)
        preds_plain, results_plain = _detect_plain(detector, sample, img_dir)
        map_plain, per_class_plain = mean_average_precision(preds_plain, gts_by_class, TARGET_CLASSES)
        print(f"[{bucket_name}] n={len(sample)}  plain={map_plain:.3f}", end="")

        condition_maps = {}
        condition_per_class = {}
        condition_descriptions = {}
        condition_results = {}
        for label, instruction in VLM_CONDITIONS:
            preds, results, descriptions = _detect_vlm_dynamic(detector, vlm, sample, img_dir, instruction)
            map_val, per_class_val = mean_average_precision(preds, gts_by_class, TARGET_CLASSES)
            condition_maps[label] = map_val
            condition_per_class[label] = per_class_val
            condition_descriptions[label] = descriptions
            condition_results[label] = results
            delta = map_val - map_plain
            print(f"  {label}={map_val:.3f} (delta={delta:+.3f})", end="")
        print()

        report_rows.append((bucket_name, len(sample), map_plain, dict(condition_maps)))

        for cls_name in TARGET_CLASSES:
            row = {"plain": per_class_plain[cls_name]}
            for label, _ in VLM_CONDITIONS:
                row[label] = condition_per_class[label][cls_name]
            per_class_rows.append((bucket_name, cls_name, row))

        for rec, dets in results_plain[:2]:
            dets_for_display = filter_detections_by_conf(dets, args.display_conf)
            draw_and_save(img_dir / rec["name"], dets_for_display, out_dir / f"{bucket_name}_plain_{rec['name']}")
        for label, _ in VLM_CONDITIONS:
            for rec, dets in condition_results[label][:2]:
                dets_for_display = filter_detections_by_conf(dets, args.display_conf)
                draw_and_save(img_dir / rec["name"], dets_for_display, out_dir / f"{bucket_name}_{label}_{rec['name']}")
                desc = condition_descriptions[label].get(rec["name"], "")
                (out_dir / f"{bucket_name}_{label}_{rec['name']}.txt").write_text(desc, encoding="utf-8")

    with open(out_dir / "report.md", "w", encoding="utf-8") as f:
        f.write("| Bucket | #Images | mAP@0.5 (plain) | mAP@0.5 (vlm_long) | Δ long | mAP@0.5 (vlm_short) | Δ short |\n")
        f.write("|---|---|---|---|---|---|---|\n")
        for name, n, m_plain, cond_maps in report_rows:
            m_long = cond_maps["vlm_long"]
            m_short = cond_maps["vlm_short"]
            f.write(
                f"| {name} | {n} | {m_plain:.3f} | {m_long:.3f} | {m_long - m_plain:+.3f} "
                f"| {m_short:.3f} | {m_short - m_plain:+.3f} |\n"
            )
        f.write(
            "\n*註：plain 條件每個桶只呼叫一次 `set_classes()`，"
            "vlm_long/vlm_short 條件則是每張圖片各呼叫一次（重新編碼該圖片專屬的 prompt）——"
            "這是本實驗刻意的設計，比較的是 mAP，不是耗時。*\n"
        )

    with open(out_dir / "report_per_class.md", "w", encoding="utf-8") as f:
        f.write("| Bucket | Class | AP (plain) | AP (vlm_long) | AP (vlm_short) |\n")
        f.write("|---|---|---|---|---|\n")
        for bucket_name, cls_name, aps in per_class_rows:
            f.write(
                f"| {bucket_name} | {cls_name} | {format_ap(aps['plain'])} "
                f"| {format_ap(aps['vlm_long'])} | {format_ap(aps['vlm_short'])} |\n"
            )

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
Expected: no traceback; 4 bucket lines, each showing `plain=... vlm_long=... (delta=...)
vlm_short=... (delta=...)` on one line. `results_vlm_prompt_ablation_smoke/report.md` has a
7-column table with 4 data rows plus the footnote.
`results_vlm_prompt_ablation_smoke/report_per_class.md` has a 5-column table with 36 data rows.
The output directory contains `4 buckets x (1 plain x 2 + 2 vlm-conditions x 2) = 24` example
images and `4 buckets x 2 vlm-conditions x 2 = 16` `.txt` description sidecars.

- [ ] **Step 3: Re-verify the plain-condition reset fix still holds after restructuring**

```bash
python run_prompt_ablation.py \
  --images data/bdd100k/images/100k/val \
  --labels data/bdd100k/labels/bdd100k_labels_images_val.json \
  --n-per-bucket 5 \
  --out results_prompt_ablation_crosscheck
```

Compare `results_prompt_ablation_crosscheck/report.md`'s `mAP@0.5 (plain)` column, bucket by
bucket, against `results_vlm_prompt_ablation_smoke/report.md`'s `mAP@0.5 (plain)` column from
Step 2 — every bucket must match exactly, same reasoning as Round 5's equivalent check (this
restructuring touched the loop that the reset fix lives inside, so it's worth re-confirming the
fix wasn't accidentally broken by the refactor, not just assuming it still applies).

- [ ] **Step 4: Clean up smoke output and commit**

```bash
rm -rf results_vlm_prompt_ablation_smoke results_prompt_ablation_crosscheck
git add run_vlm_prompt_ablation.py
git commit -m "Restructure run_vlm_prompt_ablation.py into a 3-condition loop (plain/vlm_long/vlm_short)"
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
Expected: no traceback; 4 bucket lines. This now runs the VLM twice per image (once per
dynamic condition) instead of once, so expect roughly double Round 5's full-run time — call it
7-8 minutes rather than ~4. Let it run to completion. `results_vlm_prompt_ablation/report.md`
has 4 data rows (7 columns); `results_vlm_prompt_ablation/report_per_class.md` has 36 data rows
(5 columns).

- [ ] **Step 2: Read the reports and record the numbers**

Read `results_vlm_prompt_ablation/report.md` and `results_vlm_prompt_ablation/report_per_class.md`
in full. These overwrite Round 5's two-condition versions — report the complete new contents
back. Central question: does `vlm_short` recover meaningfully versus `vlm_long` (confirming
length was the dominant factor), or does it stay roughly as bad (meaning image-grounded VLM
prompting is a dead end regardless of brevity)? In the per-class table, specifically check
whether `person` and `traffic light` — the classes that collapsed hardest in Round 5's
long-sentence condition — recover under `vlm_short`, since that's the most direct test of the
length-dilution hypothesis. Read a few of the new `.txt` description sidecars (both `_vlm_long_`
and `_vlm_short_` for the same underlying image, where both exist) and quote 2-3 side-by-side
pairs in the report as concrete qualitative examples. As a sanity check, confirm this round's
freshly-computed `plain` column still matches the same buckets' numbers in
`results_prompt_ablation/report.md` and `results_finetune/report.md` exactly, per the
established cross-round reproducibility pattern.

- [ ] **Step 3: Commit the final reports**

```bash
git add -f results_vlm_prompt_ablation/report.md results_vlm_prompt_ablation/report_per_class.md
git commit -m "Add VLM short-keyword prompt ablation report (plain vs vlm_long vs vlm_short, per-class breakdown)"
```
