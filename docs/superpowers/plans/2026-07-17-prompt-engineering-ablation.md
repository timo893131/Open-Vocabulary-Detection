# Prompt Engineering Ablation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a weather-prompt ablation experiment (`run_prompt_ablation.py`) that compares YOLO-World's mAP@0.5 using plain class prompts (`"car"`) vs weather-descriptive prompts (`"car at night"`) on the same sampled images per bucket, fixing a cross-script sampling reproducibility bug along the way.

**Architecture:** `data.py` gains a `sample_bucket()` helper that seeds an independent RNG per `(seed, bucket_name)` pair, replacing the current global-seed-then-sequential-sample pattern in `run_demo.py`. `model.py`'s `OpenVocabDetector` gains a `prompt_map` mechanism so a text prompt like `"car at night"` gets translated back to the base BDD100K category `"car"` before being matched against ground truth — this lets `evaluate.py` stay untouched. A new `run_prompt_ablation.py` orchestrates both prompt conditions over the same sampled images per bucket and writes a comparison report.

**Tech Stack:** Python 3.9 (clipenv conda env), ultralytics YOLO-World, opencv-python. No pytest — this project's tests are plain assert-based scripts run directly (`python test_offline.py`), matching the existing convention; new tests extend that file rather than introducing a new test framework.

## Global Constraints

- `run_prompt_ablation.py` CLI defaults must match `run_demo.py`'s Phase 4 invocation exactly: `--n-per-bucket 80`, `--conf 0.15`, `--seed 0` — otherwise the comparison isn't head-to-head.
- No GPU/network required for `data.py`/`model.py` pure-function tests; only the final integration runs (Task 5, Task 6) need the real model weights, CUDA, and BDD100K data already present in this environment.
- `prompt_map` must default to `None` everywhere, with fully unchanged behavior when omitted (backward compatible with existing `run_demo.py` usage).
- Tests are plain `assert` statements appended to `test_offline.py`, run via `python test_offline.py` (exit code 0 and the final "全部通過" line = pass). Do not introduce pytest.
- All commands run inside the `clipenv` conda environment: prefix shell commands with `source /usr/local/anaconda3/etc/profile.d/conda.sh && conda activate clipenv`.
- Working directory for all commands: `/media/SSD2/m11102129/ovd-demo`.

---

## Task 1: Initialize git repository and commit the existing baseline

This project has no git repository yet. Every later task in this plan ends with a commit, so git needs to exist first. This task also gives the already-completed Phase 0–4 work (source files, design docs) a home, without committing regenerable/large artifacts (downloaded weights, the 15GB `data/` directory, generated `results/`).

**Files:**
- Create: `.gitignore`

- [ ] **Step 1: Create `.gitignore`**

```
.venv/
data/
results/
results_smoke_test/
results_prompt_ablation/
__pycache__/
*.pt
weights/
ovd_demo/
ovd_openvocab_project.zip
```

- [ ] **Step 2: Initialize the repository**

Run: `git init`
Expected: `Initialized empty Git repository in /media/SSD2/m11102129/ovd-demo/.git/`

- [ ] **Step 3: Stage the baseline files**

```bash
git add .gitignore data.py model.py evaluate.py visualize.py run_demo.py \
        test_offline.py README.md requirements.txt \
        open_vocab_detection_demo.ipynb docs/
```

- [ ] **Step 4: Verify nothing large or regenerable is staged**

Run: `git status`
Expected: only the files listed in Step 3 appear under "Changes to be committed"; `data/`, `results/`, `results_smoke_test/`, `weights/`, `*.pt`, `ovd_demo/`, `ovd_openvocab_project.zip` must NOT appear anywhere in the output (confirms `.gitignore` is working).

- [ ] **Step 5: Commit**

```bash
git commit -m "$(cat <<'EOF'
Open-vocabulary adverse-weather object detection demo (YOLO-World + BDD100K)

Phase 0-4 baseline: env setup, offline logic validation, BDD100K bucket
verification, and full n=80 evaluation run across weather buckets.
EOF
)"
```

Expected: commit succeeds, `git log --oneline` shows one commit.

---

## Task 2: Add `sample_bucket()` to `data.py`

**Files:**
- Modify: `data.py`
- Modify: `test_offline.py`

**Interfaces:**
- Produces: `sample_bucket(records: list[dict], n: int, seed: int, bucket_name: str) -> list[dict]` — samples up to `n` records from `records` using an RNG seeded independently by `f"{seed}-{bucket_name}"`, so the result for a given `(seed, bucket_name)` pair is identical no matter what else was sampled before it, in the same run or a different script.

- [ ] **Step 1: Write the failing test**

In `test_offline.py`, change the import line:

```python
from data import bucket_images, ground_truth_boxes, TARGET_CLASSES, summarize, sample_bucket
```

(was: `from data import bucket_images, ground_truth_boxes, TARGET_CLASSES, summarize`)

Then insert this new section right before the final two `print(...)` lines at the bottom of the file (before `print("\n全部通過：...")`):

```python
print("=== sample_bucket 決定性測試 ===")
big_pool = [
    {"name": f"img_{i}.jpg", "attributes": {"weather": "clear", "timeofday": "daytime"}, "labels": []}
    for i in range(20)
]

# 情境一：先抽 "night"，再抽 "rain"（模擬 run_demo.py 依序處理多個桶）
sample_night_first = sample_bucket(big_pool, n=5, seed=0, bucket_name="night")
sample_rain_after_night = sample_bucket(big_pool, n=5, seed=0, bucket_name="rain")

# 情境二：只抽 "rain"（模擬另一支腳本只處理部分桶，不曾先抽過 "night"）
sample_rain_alone = sample_bucket(big_pool, n=5, seed=0, bucket_name="rain")

assert [r["name"] for r in sample_rain_after_night] == [r["name"] for r in sample_rain_alone], \
    "同一個 bucket_name 應該永遠抽到同一批圖，不受其他桶有沒有先被抽樣影響"
print("  同 (seed, bucket_name)，不同呼叫順序 -> 抽樣結果一致，通過")

sample_night_again = sample_bucket(big_pool, n=5, seed=0, bucket_name="night")
assert [r["name"] for r in sample_night_first] == [r["name"] for r in sample_night_again]
print("  同 (seed, bucket_name)，重複呼叫 -> 抽樣結果一致，通過")

different_seed = sample_bucket(big_pool, n=5, seed=1, bucket_name="night")
assert [r["name"] for r in different_seed] != [r["name"] for r in sample_night_first], \
    "不同 seed 應該抽到不同批次"
print("  不同 seed -> 抽樣結果不同，通過\n")
```

- [ ] **Step 2: Run test to verify it fails**

Run: `source /usr/local/anaconda3/etc/profile.d/conda.sh && conda activate clipenv && python test_offline.py`
Expected: `ImportError: cannot import name 'sample_bucket' from 'data'`

- [ ] **Step 3: Implement `sample_bucket()` in `data.py`**

Change line 20-21 from:

```python
import json
from collections import defaultdict
```

to:

```python
import json
import random
from collections import defaultdict
```

Then insert this function immediately after `bucket_images()` ends (after the `return buckets` line, before `def ground_truth_boxes(...)`):

```python
def sample_bucket(records, n, seed, bucket_name):
    """從某個桶抽出最多 n 筆，使用跟 (seed, bucket_name) 綁定的獨立 RNG。
    這保證同一個桶名在同一個 seed 下，不管在哪支腳本、跟哪些其他桶一起被抽樣、
    抽樣呼叫的先後順序為何，結果都完全一樣——避免用單一全域 random.seed() 依序
    抽樣時，某個桶的抽樣結果被「它之前被抽過幾次」這種無關因素影響。"""
    rng = random.Random(f"{seed}-{bucket_name}")
    return rng.sample(records, min(n, len(records)))
```

- [ ] **Step 4: Run test to verify it passes**

Run: `source /usr/local/anaconda3/etc/profile.d/conda.sh && conda activate clipenv && python test_offline.py`
Expected: exits 0, prints `同 (seed, bucket_name)，不同呼叫順序 -> 抽樣結果一致，通過`, `同 (seed, bucket_name)，重複呼叫 -> 抽樣結果一致，通過`, `不同 seed -> 抽樣結果不同，通過`, and ends with `全部通過：data.py 與 evaluate.py 的邏輯正確無誤。`

- [ ] **Step 5: Commit**

```bash
git add data.py test_offline.py
git commit -m "Add sample_bucket() with per-bucket RNG, fixing cross-script sampling drift"
```

---

## Task 3: Refactor `run_demo.py` to use `sample_bucket()`

**Files:**
- Modify: `run_demo.py`

**Interfaces:**
- Consumes: `sample_bucket(records, n, seed, bucket_name)` from Task 2.

**Note:** This changes which specific images `run_demo.py` samples for a given `--seed` (see plan header). A rerun after this task will not reproduce the exact Phase 4 report numbers (0.235/0.226/0.190/0.159/0.144) — it will produce a different but now genuinely reproducible sample. This is expected; rerun Phase 4 afterward if you want final numbers for the README.

- [ ] **Step 1: Update imports — remove `random`, add `sample_bucket`**

Change:

```python
import argparse
import random
from pathlib import Path

from data import load_labels, bucket_images, ground_truth_boxes, TARGET_CLASSES, summarize
```

to:

```python
import argparse
from pathlib import Path

from data import load_labels, bucket_images, ground_truth_boxes, TARGET_CLASSES, summarize, sample_bucket
```

- [ ] **Step 2: Remove the global seed call**

Change:

```python
    random.seed(args.seed)
    out_dir = Path(args.out)
```

to:

```python
    out_dir = Path(args.out)
```

- [ ] **Step 3: Replace the inline sampling call**

Change:

```python
    for bucket_name, recs in buckets.items():
        sample = random.sample(recs, min(args.n_per_bucket, len(recs)))
```

to:

```python
    for bucket_name, recs in buckets.items():
        sample = sample_bucket(recs, args.n_per_bucket, args.seed, bucket_name)
```

- [ ] **Step 4: Smoke-verify the refactor with real data**

Run:
```bash
source /usr/local/anaconda3/etc/profile.d/conda.sh && conda activate clipenv
python run_demo.py \
  --images data/bdd100k/images/100k/val \
  --labels data/bdd100k/labels/bdd100k_labels_images_val.json \
  --n-per-bucket 5 \
  --out results_smoke_test_refactor
```
Expected: completes with no traceback, prints the same 5 bucket image/box counts as before (night=3929, rain=738, dusk=778, reference_clear_day=1764, fog=13 — these come from unchanged `bucket_images()` logic), prints 5 `[bucket] n=... mAP@0.5=...` lines, and writes `results_smoke_test_refactor/report.md`.

- [ ] **Step 5: Clean up the throwaway smoke output and commit**

```bash
rm -rf results_smoke_test_refactor
git add run_demo.py
git commit -m "Refactor run_demo.py to use sample_bucket() instead of inline random.sample"
```

---

## Task 4: Add `translate_class_name()` and `set_classes(prompt_map=...)` to `model.py`

**Files:**
- Modify: `model.py`
- Modify: `test_offline.py`

**Interfaces:**
- Produces: `translate_class_name(raw_name: str, prompt_map: dict[str, str] | None) -> str` — returns `prompt_map[raw_name]` if `raw_name` is a key in `prompt_map`, else returns `raw_name` unchanged. If `prompt_map` is `None`, always returns `raw_name` unchanged.
- Produces: `OpenVocabDetector.set_classes(self, classes: list[str], prompt_map: dict[str, str] | None = None) -> None` — calls the underlying model's `set_classes(classes)` and stores `prompt_map` for use by `predict()`.
- Modifies: `OpenVocabDetector.predict()` now translates each detection's class name through `self.prompt_map` (via `translate_class_name`) before returning it. Return type/shape unchanged: `[(class_name: str, confidence: float, box: list[float]), ...]`.

- [ ] **Step 1: Write the failing test**

Append this section to `test_offline.py`, right after the `sample_bucket` test block added in Task 2 (still before the final "全部通過" prints):

```python
print("=== translate_class_name 測試 ===")
from model import translate_class_name

assert translate_class_name("car", None) == "car"
assert translate_class_name(
    "car at night", {"car at night": "car", "person at night": "person"}
) == "car"
assert translate_class_name("unmapped_label", {"car at night": "car"}) == "unmapped_label"
print("  prompt_map 翻譯與無 prompt_map 情況皆符合預期\n")
```

- [ ] **Step 2: Run test to verify it fails**

Run: `source /usr/local/anaconda3/etc/profile.d/conda.sh && conda activate clipenv && python test_offline.py`
Expected: `ImportError: cannot import name 'translate_class_name' from 'model'`

- [ ] **Step 3: Implement in `model.py`**

Replace the full file content with:

```python
"""
包一層薄薄的介面在 Ultralytics YOLO-World 外面，這樣之後想換成
Grounding DINO 或 OWL-ViT，只要改這個檔案，run_demo.py 完全不用動。
"""
from ultralytics import YOLOWorld


def translate_class_name(raw_name, prompt_map):
    """把偵測器回傳的原始類別字串（可能是天候提示詞，例如 "car at night"）
    透過 prompt_map 翻譯回基礎類別名稱（例如 "car"），讓 evaluate.py 可以直接
    拿去跟 BDD100K 的 ground truth 類別比對。沒有 prompt_map 時原樣回傳。"""
    if prompt_map:
        return prompt_map.get(raw_name, raw_name)
    return raw_name


class OpenVocabDetector:
    def __init__(self, weights="yolov8s-worldv2.pt", classes=None, conf=0.15):
        self.model = YOLOWorld(weights)
        self.prompt_map = None
        if classes:
            self.model.set_classes(classes)  # 這就是「開放詞彙」的關鍵：用文字提示指定要偵測的類別
        self.conf = conf

    def set_classes(self, classes, prompt_map=None):
        """切換偵測類別，可在同一個模型實例上重複呼叫（不用重新載入權重，
        只是重新跑一次 CLIP 文字編碼器把新的提示詞轉成 embedding）。
        prompt_map: {文字提示: 基礎類別名稱}，用於天候提示詞實驗；不給則維持原樣輸出。"""
        self.model.set_classes(classes)
        self.prompt_map = prompt_map

    def predict(self, image_path):
        """回傳 [(class_name, confidence, [x1,y1,x2,y2]), ...]"""
        results = self.model.predict(image_path, conf=self.conf, verbose=False)[0]
        names = results.names
        out = []
        for box in results.boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            xyxy = box.xyxy[0].tolist()
            cls_name = translate_class_name(names[cls_id], self.prompt_map)
            out.append((cls_name, conf, xyxy))
        return out
```

- [ ] **Step 4: Run test to verify it passes**

Run: `source /usr/local/anaconda3/etc/profile.d/conda.sh && conda activate clipenv && python test_offline.py`
Expected: exits 0, prints `prompt_map 翻譯與無 prompt_map 情況皆符合預期`, and still ends with `全部通過：data.py 與 evaluate.py 的邏輯正確無誤。`

- [ ] **Step 5: Commit**

```bash
git add model.py test_offline.py
git commit -m "Add prompt_map translation to OpenVocabDetector for weather-prompt ablation"
```

---

## Task 5: Create `run_prompt_ablation.py`

**Files:**
- Create: `run_prompt_ablation.py`

**Interfaces:**
- Consumes: `load_labels`, `bucket_images`, `ground_truth_boxes`, `TARGET_CLASSES`, `sample_bucket` from `data.py`; `OpenVocabDetector` (with `set_classes(classes, prompt_map=None)`) from `model.py`; `mean_average_precision` from `evaluate.py`; `draw_and_save` from `visualize.py`.

- [ ] **Step 1: Write `run_prompt_ablation.py`**

```python
"""
Prompt engineering 對照實驗：比較「純類別名稱」跟「天候描述 prompt」在夜間/
雨天/濃霧/黃昏四個未見天候桶上的 mAP@0.5 差異。同一批抽樣圖片、同一份
ground truth，只換偵測時給模型的文字提示，藉此驗證開放詞彙偵測器對 prompt
措辭的敏感度——這正是 YOLO-World 用 CLIP 文字編碼器把提示詞轉成零樣本分類器
這個機制的直接體現。

用法：
    python run_prompt_ablation.py --images data/bdd100k/images/100k/val \
                                   --labels data/bdd100k/labels/bdd100k_labels_images_val.json \
                                   --n-per-bucket 80
"""
import argparse
from pathlib import Path

from data import load_labels, bucket_images, ground_truth_boxes, TARGET_CLASSES, sample_bucket
from model import OpenVocabDetector
from evaluate import mean_average_precision
from visualize import draw_and_save

WEATHER_PROMPT_TEMPLATES = {
    "night": "{cls} at night",
    "rain": "{cls} in the rain",
    "fog": "{cls} in fog",
    "dusk": "{cls} at dusk",
}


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True, help="BDD100K 圖片資料夾（跟 Phase 4 用同一份，例如 100k/val）")
    ap.add_argument("--labels", required=True, help="BDD100K det_20 label json")
    ap.add_argument("--n-per-bucket", type=int, default=80, help="每個天候桶取樣幾張，預設跟 Phase 4 一致才能做 head-to-head 比較")
    ap.add_argument("--out", default="results_prompt_ablation", help="輸出資料夾（對照範例圖 + 報告）")
    ap.add_argument("--weights", default="yolov8s-worldv2.pt")
    ap.add_argument("--conf", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=0, help="要跟 Phase 4 一致，才能保證抽到同一批圖")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    img_dir = Path(args.images)

    records = load_labels(args.labels)
    buckets = bucket_images(records)

    detector = OpenVocabDetector(weights=args.weights, conf=args.conf)

    report_rows = []
    for bucket_name, template in WEATHER_PROMPT_TEMPLATES.items():
        recs = buckets.get(bucket_name, [])
        sample = sample_bucket(recs, args.n_per_bucket, args.seed, bucket_name)

        gts_by_class = {c: [] for c in TARGET_CLASSES}
        for rec in sample:
            for cls_name, box in ground_truth_boxes(rec):
                gts_by_class[cls_name].append(box)

        # --- plain prompt（跟 Phase 4 baseline 相同的類別字串） ---
        detector.set_classes(TARGET_CLASSES)
        preds_plain, dets_plain_by_img = _detect_over_sample(detector, sample, img_dir)
        map_plain, _ = mean_average_precision(preds_plain, gts_by_class, TARGET_CLASSES)

        # --- weather prompt ---
        weather_classes = [template.format(cls=c) for c in TARGET_CLASSES]
        prompt_map = {template.format(cls=c): c for c in TARGET_CLASSES}
        detector.set_classes(weather_classes, prompt_map=prompt_map)
        preds_weather, dets_weather_by_img = _detect_over_sample(detector, sample, img_dir)
        map_weather, _ = mean_average_precision(preds_weather, gts_by_class, TARGET_CLASSES)

        report_rows.append((bucket_name, len(sample), map_plain, map_weather))
        print(
            f"[{bucket_name}] n={len(sample)}  mAP plain={map_plain:.3f}  "
            f"weather={map_weather:.3f}  delta={map_weather - map_plain:+.3f}"
        )

        for rec, dets in dets_plain_by_img[:2]:
            draw_and_save(img_dir / rec["name"], dets, out_dir / f"{bucket_name}_plain_{rec['name']}")
        for rec, dets in dets_weather_by_img[:2]:
            draw_and_save(img_dir / rec["name"], dets, out_dir / f"{bucket_name}_weather_{rec['name']}")

    with open(out_dir / "report.md", "w", encoding="utf-8") as f:
        f.write("| Bucket | #Images | mAP@0.5 (plain) | mAP@0.5 (weather prompt) | Delta |\n")
        f.write("|---|---|---|---|---|\n")
        for name, n, m_plain, m_weather in report_rows:
            f.write(f"| {name} | {n} | {m_plain:.3f} | {m_weather:.3f} | {m_weather - m_plain:+.3f} |\n")

    print(f"\n已將對照範例圖與 report.md 寫入 {out_dir}/")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Smoke-verify with a small sample against real data**

Run:
```bash
source /usr/local/anaconda3/etc/profile.d/conda.sh && conda activate clipenv
python run_prompt_ablation.py \
  --images data/bdd100k/images/100k/val \
  --labels data/bdd100k/labels/bdd100k_labels_images_val.json \
  --n-per-bucket 5 \
  --out results_prompt_ablation_smoke
```
Expected: no traceback, exactly 4 `[bucket] n=5 mAP plain=... weather=... delta=...` lines printed for `night`, `rain`, `fog`, `dusk` (note: `fog`'s bucket only has 13 total images, so `n=5` still fits), `results_prompt_ablation_smoke/report.md` exists with a 4-row table, and up to 4 `_plain_`/`_weather_` image pairs per bucket exist in the output directory.

- [ ] **Step 3: Visually sanity-check one plain/weather pair**

Read one `*_plain_*.jpg` and its matching `*_weather_*.jpg` from `results_prompt_ablation_smoke/` (e.g. the `night` bucket pair) and confirm both show plausible bounding boxes (not empty, not wildly wrong) — this is the same kind of visual check already done for Phase 3/4.

- [ ] **Step 4: Clean up the throwaway smoke output and commit**

```bash
rm -rf results_prompt_ablation_smoke
git add run_prompt_ablation.py
git commit -m "Add run_prompt_ablation.py: plain vs weather-prompt mAP comparison"
```

---

## Task 6: Full run and final report

**Files:** none (execution only)

- [ ] **Step 1: Run the full ablation at Phase-4-matching sample size**

```bash
source /usr/local/anaconda3/etc/profile.d/conda.sh && conda activate clipenv
python run_prompt_ablation.py \
  --images data/bdd100k/images/100k/val \
  --labels data/bdd100k/labels/bdd100k_labels_images_val.json \
  --n-per-bucket 80 \
  --conf 0.15 \
  --out results_prompt_ablation
```
Expected: completes without error, `results_prompt_ablation/report.md` has a 4-row table (night, rain, fog, dusk) with `n=80` for night/rain/dusk and `n=13` for fog.

- [ ] **Step 2: Read the report and record the numbers**

Read `results_prompt_ablation/report.md`. This is the deliverable — the plain-vs-weather-prompt mAP@0.5 comparison to discuss with the user and potentially write into the README/résumé alongside the Phase 4 domain-gap numbers.

- [ ] **Step 3: Re-run Phase 4's `run_demo.py` to refresh its numbers under the fixed sampling scheme**

```bash
python run_demo.py \
  --images data/bdd100k/images/100k/val \
  --labels data/bdd100k/labels/bdd100k_labels_images_val.json \
  --n-per-bucket 80 \
  --conf 0.15 \
  --out results
```
Expected: overwrites `results/report.md` and its example images with numbers drawn under the Task 2/3 sampling fix (values will likely differ slightly from the original 0.235/0.226/0.190/0.159/0.144 — see the note on Task 3).

- [ ] **Step 4: Commit the final reports**

```bash
git add -f results/report.md results_prompt_ablation/report.md
git commit -m "Add refreshed Phase 4 report and prompt-ablation comparison report"
```

(`-f` is required because `results/` and `results_prompt_ablation/` are gitignored as directories — this intentionally force-adds only the two `report.md` files, not the large example-image directories, for reference/history purposes.)
