# PPE Round 1: Foundation + Zero-Shot/Prompt-Engineering Ablation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Pivot the project's data pipeline from BDD100K weather-domain buckets to a single-pool
SHEL5K hard-hat-compliance dataset, and run the first method-matrix round (zero-shot baseline vs.
static prompt engineering) on the new `person`/`hardhat`/`no-hardhat` taxonomy.

**Architecture:** `data.py` is rewritten in place (BDD100K bucket-loading logic replaced with
SHEL5K single-pool VOC-XML loading + a 4-key class remap); `run_prompt_ablation.py` is rewritten
in place (bucket loop replaced with a single-pool loop, `PROMPT_CONDITIONS` reduced to
plain/elaborated). `model.py` and `evaluate.py` are untouched — both are already domain-agnostic.
`test_offline.py`'s BDD100K-bucket tests are replaced with SHEL5K-loading tests; every other test
in that file (mAP, `translate_class_name`, `filter_detections_by_conf`, `format_ap`,
`preprocess.py`, `yolo_format.py`, `vlm_prompt.py`) is untouched since none of those modules
change in this round.

**Tech Stack:** Same detector/eval stack as every prior round (`ultralytics` YOLOWorld,
`yolov8s-worldv2.pt`, no fine-tuning in this round). New: Python's built-in
`xml.etree.ElementTree` for VOC-XML parsing (stdlib, no new dependency).

## Global Constraints

- `TARGET_CLASSES = ["person", "hardhat", "no-hardhat"]` — fixed, per the approved design spec.
- `_CLASS_REMAP` is fixed to exactly these 4 keys: `"head with helmet"` → `hardhat`, `"head"` →
  `no-hardhat`, `"person with helmet"` → `person`, `"person without helmet"` → `person`. Native
  SHEL5K classes `"helmet"` and `"face"` are intentionally absent from the map — any `<object>`
  whose `<name>` is not a `_CLASS_REMAP` key is dropped from that image's box list, not raised on.
- No bucketing of any kind. One pool, one sample, one comparison per round — no `Bucket` column
  anywhere in this round's output.
- `--conf 0.001` (eval threshold) / `--display-conf 0.15` (display-only threshold) / `--seed 0`
  are the CLI defaults, matching every prior round's convention.
- `PLAIN_PROMPTS` and `ELABORATED_PROMPTS` (Task 3) are fixed verbatim — see Task 3, Step 1.
- `model.py` (`OpenVocabDetector`) and `evaluate.py` (`mean_average_precision`, `average_precision`,
  `format_ap`) are **not modified** in this round.
- Primary dataset is **SHEL5K**; fall back to **Hard Hat Workers** (Roboflow, CC0) only if Task 1
  cannot get SHEL5K downloaded and verified — do not silently mix the two.
- This plan covers **only** the foundational data pipeline and Round 1 (zero-shot baseline +
  static prompt engineering). VLM two-stage crop classification, preprocessing, and fine-tuning
  are explicitly out of scope — each gets its own future design-spec-and-plan cycle, per the
  approved design spec's "Implementation sequencing" section
  (`docs/superpowers/specs/2026-07-19-ppe-compliance-detection-pivot-design.md`).

---

### Task 1: Acquire and verify the SHEL5K dataset; extract a real fixture sample

**Files:**
- Create (data, not code): `data/shel5k/` (exact internal layout depends on what the real
  archive contains — document the actual layout in this task's report, do not force a rename to
  match some assumed convention)

**Interfaces:**
- Produces: verified, on-disk SHEL5K images + VOC-XML label files; a short findings report
  documenting the exact real annotation format (confirmed tag names, attribute structure, one
  full real `<annotation>` XML block quoted verbatim) for Task 2 to build its fixture from.
- Consumes: nothing from earlier tasks (this is the first task).

- [ ] **Step 1: Locate and download the SHEL5K archive**

Check the GitHub mirror first for direct download instructions or hosted files:
```bash
git clone --depth 1 https://github.com/MoyoG/SHEL5K.git /tmp/shel5k-repo
cat /tmp/shel5k-repo/README.md
```
If the GitHub repo does not itself contain the image/label archive (likely — it may only contain
code/docs pointing at Mendeley Data), fetch the actual dataset from Mendeley Data:
```
https://data.mendeley.com/datasets/9rcv8mm682/4
```
Use WebFetch on that URL to find the actual downloadable archive link (Mendeley typically serves
a direct file link per uploaded file on the dataset's landing page), then download it with
`curl`/`wget` into a scratch location, e.g. `/tmp/shel5k-download/`.

**If this step fails** (dead link, archive won't download, access blocked): stop, do not
improvise a substitute. Fall back to Hard Hat Workers instead:
```bash
curl -L "https://public.roboflow.com/ds/CzXbEXCZZY?key=YOUR_KEY" -o /tmp/hhw.zip
```
(Hard Hat Workers is CC0 and Roboflow-hosted — if the above export link/key format doesn't work
as-is, use WebFetch on `https://public.roboflow.com/object-detection/hard-hat-workers` to find
the current correct export/download mechanism.) If falling back, note this explicitly and clearly
in the report — Task 2 onward will need `helmet`/`head`/`person` as the native class names
instead of SHEL5K's 6-class taxonomy, which changes `_CLASS_REMAP` to a 1:1 identity-style map
(`{"helmet": "hardhat", "head": "no-hardhat", "person": "person"}`) rather than SHEL5K's 4-key
merge-and-drop map. Report this deviation clearly if it happens — do not silently adapt Task 2's
spec without flagging it.

- [ ] **Step 2: Extract and inspect the real directory structure**

```bash
mkdir -p /media/SSD2/m11102129/ovd-demo/data/shel5k
cd /media/SSD2/m11102129/ovd-demo/data/shel5k
unzip -q /tmp/shel5k-download/*.zip   # or appropriate extraction command for the actual archive format
find . -maxdepth 3 -type d
find . -name "*.jpg" | wc -l
find . -name "*.xml" | wc -l
```
Document the actual directory names found (e.g. `JPEGImages/`, `Annotations/`, or whatever the
real archive uses) — do not rename directories to match an assumed convention, just record the
real paths in the report so Task 3's `--images`/`--labels` CLI flags can point at them directly.

- [ ] **Step 3: Inspect real label format and confirm/refute the VOC-XML assumption**

```bash
find data/shel5k -name "*.xml" | head -1 | xargs cat
```
Compare the real output against the design spec's assumption (Pascal VOC: `<annotation>` root,
`<filename>`, `<size><width>/<height></size>`, one `<object>` per box with `<name>` and
`<bndbox><xmin>/<ymin>/<xmax>/<ymax></bndbox>`). Quote the real, complete content of one actual
`<annotation>` block verbatim in the report — Task 2 will build its test fixture directly from
this real quoted content, not from the assumption in the design spec.

Also confirm the native class names actually appearing in `<name>` tags match the expected 6:
```bash
grep -rhoP '(?<=<name>)[^<]+' data/shel5k --include="*.xml" | sort -u
```
Expected: `helmet`, `head`, `head with helmet`, `person with helmet`, `person without helmet`,
`face` (or a close variant — report the exact strings found, since `_CLASS_REMAP`'s keys in
Task 2 must match these exactly, including case and spacing).

- [ ] **Step 4: Verify scale**

```bash
find data/shel5k -name "*.jpg" -o -name "*.jpeg" -o -name "*.png" | wc -l
```
Expected: close to 5,000 (SHEL5K's documented size). If the count is drastically smaller (e.g.
under 500), treat this the same as a failed download — stop and consider the Hard Hat Workers
fallback from Step 1 instead of proceeding on a truncated dataset.

- [ ] **Step 5: Write the findings report and commit**

Write a short report (`docs/superpowers/plans/ppe-round1-task1-dataset-report.md`) containing:
the real directory layout, the one verbatim real `<annotation>` XML block from Step 3, the
distinct native class-name strings found, and the total image count from Step 4. This file is
Task 2's primary input — do not skip or abbreviate it.

```bash
git add docs/superpowers/plans/ppe-round1-task1-dataset-report.md
git commit -m "Verify SHEL5K dataset acquisition and real annotation format"
```
Do **not** commit the dataset itself (images/XML archive) — it stays local under `data/shel5k/`,
matching how `data/bdd100k/` was never committed in this project either (check `.gitignore`
already excludes `data/` broadly; if it does not yet exclude `data/shel5k/` specifically, add it).

---

### Task 2: `data.py` — SHEL5K single-pool loading, `_CLASS_REMAP`, `sample_pool()` (TDD)

**Files:**
- Modify: `data.py` (full rewrite of the module — BDD100K bucket logic removed entirely)
- Modify: `test_offline.py` (replace the `bucket_images`/`sample_bucket` test sections with new
  `load_labels`/`sample_pool` tests; every other test in the file is untouched)

**Interfaces:**
- Consumes: Task 1's report (`docs/superpowers/plans/ppe-round1-task1-dataset-report.md`) for the
  real, confirmed XML format — if Task 1's real findings differ from the VOC-XML structure
  assumed in Step 1 below, adapt `load_labels()`'s parsing to match the *real* format Task 1
  documented, not this plan's assumption. If Task 1 fell back to Hard Hat Workers, use that
  report's `_CLASS_REMAP` (the 3-key identity-style map noted in Task 1 Step 1) instead of the
  4-key SHEL5K map below.
- Produces: `TARGET_CLASSES` (list of 3 strings); `load_labels(labels_dir) -> list[dict]`, each
  dict shaped `{"name": str, "width": int, "height": int, "boxes": [(str, [float,float,float,float]), ...]}`;
  `sample_pool(records, n, seed) -> list[dict]`; `ground_truth_boxes(record) -> list[tuple[str, list]]`.
  Task 3 imports all four of these by exact name.

- [ ] **Step 1: Write the failing tests in `test_offline.py`**

First, remove the now-obsolete BDD100K bucket tests. Delete this entire block (the fake BDD100K
records, the `bucket_images` test, and the `sample_bucket` determinism test — do **not** touch
anything from `translate_class_name` onward):

```python
from data import bucket_images, ground_truth_boxes, TARGET_CLASSES, summarize, sample_bucket
from evaluate import mean_average_precision

fake_records = [
    ... (the 5-entry list)
]

buckets = bucket_images(fake_records)
print("=== bucket_images 測試 ===")
... (through the end of the "=== sample_bucket 決定性測試 ===" section, ending right before
"print("=== translate_class_name 測試 ===")")
```

Replace it with:

```python
from data import load_labels, sample_pool, ground_truth_boxes, TARGET_CLASSES
from evaluate import mean_average_precision

print("=== data.py load_labels/sample_pool 測試（PPE 安全帽合規偵測）===")
import tempfile
from pathlib import Path

# 這個 fixture XML 直接取自 Task 1 report.md 裡驗證過的真實 SHEL5K 標註格式
# （不是憑空假設的格式——如果 Task 1 發現真實格式不同，這裡要照真實格式改，
# 不能反過來逼真實資料套用這裡的假設）。刻意包含一個 _CLASS_REMAP 沒有對應到
# 的原生類別（"face"），驗證「丟掉不用的框、不是整張圖片報錯」這個行為。
FIXTURE_XML = """<annotation>
    <filename>fixture_001.jpg</filename>
    <size>
        <width>640</width>
        <height>480</height>
        <depth>3</depth>
    </size>
    <object>
        <name>head with helmet</name>
        <bndbox><xmin>100</xmin><ymin>50</ymin><xmax>140</xmax><ymax>90</ymax></bndbox>
    </object>
    <object>
        <name>head</name>
        <bndbox><xmin>300</xmin><ymin>60</ymin><xmax>340</xmax><ymax>100</ymax></bndbox>
    </object>
    <object>
        <name>person with helmet</name>
        <bndbox><xmin>80</xmin><ymin>40</ymin><xmax>180</xmax><ymax>300</ymax></bndbox>
    </object>
    <object>
        <name>face</name>
        <bndbox><xmin>105</xmin><ymin>55</ymin><xmax>135</xmax><ymax>85</ymax></bndbox>
    </object>
</annotation>
"""

with tempfile.TemporaryDirectory() as tmp:
    (Path(tmp) / "fixture_001.xml").write_text(FIXTURE_XML, encoding="utf-8")
    records = load_labels(tmp)

assert len(records) == 1, records
rec = records[0]
assert rec["name"] == "fixture_001.jpg", rec
assert rec["width"] == 640 and rec["height"] == 480, rec

boxes = ground_truth_boxes(rec)
assert ("hardhat", [100.0, 50.0, 140.0, 90.0]) in boxes, boxes
assert ("no-hardhat", [300.0, 60.0, 340.0, 100.0]) in boxes, boxes
assert ("person", [80.0, 40.0, 180.0, 300.0]) in boxes, boxes
assert len(boxes) == 3, "「face」不在 _CLASS_REMAP 裡，應該被丟棄，不是報錯：" + str(boxes)
print("  load_labels 解析 + 類別合併符合預期")

print("=== sample_pool 決定性測試 ===")
big_pool = [{"name": f"img_{i}.jpg", "width": 100, "height": 100, "boxes": []} for i in range(20)]

sample_a = sample_pool(big_pool, n=5, seed=0)
sample_b = sample_pool(big_pool, n=5, seed=0)
assert [r["name"] for r in sample_a] == [r["name"] for r in sample_b]
print("  同 seed，重複呼叫 -> 抽樣結果一致，通過")

different_seed = sample_pool(big_pool, n=5, seed=1)
assert [r["name"] for r in different_seed] != [r["name"] for r in sample_a]
print("  不同 seed -> 抽樣結果不同，通過\n")
```

- [ ] **Step 2: Run to verify it fails**

```bash
python test_offline.py
```
Expected: `ImportError` or `AttributeError` — `load_labels`/`sample_pool` don't exist yet in
`data.py` (which still only has the old BDD100K functions).

- [ ] **Step 3: Rewrite `data.py`**

```python
"""
SHEL5K 安全帽合規偵測資料集 loader（PASCAL VOC XML 格式）。

不分桶——這是這個專案第一次明確拋棄「環境天候域泛化」評估框架後的資料層，
整個資料集是單一個池子，用 sample_pool() 做決定性抽樣，取代原本 BDD100K
版本的 bucket_images()/sample_bucket()。
"""
import random
import xml.etree.ElementTree as ET
from pathlib import Path

# 開放詞彙偵測器要找的類別。刻意只留 3 類，避免重蹈 BDD100K bicycle/motorcycle/
# rider 那種類別太稀疏、AP 永遠是 0 或無法計算的覆轍。
TARGET_CLASSES = ["person", "hardhat", "no-hardhat"]

# SHEL5K 原生 6 類 -> 這個專案的 3 類。"helmet"（安全帽物件本身）跟 "face"
# 刻意不在這裡，代表遇到這兩種原生類別的框會被丟棄，不會報錯。
_CLASS_REMAP = {
    "head with helmet": "hardhat",
    "head": "no-hardhat",
    "person with helmet": "person",
    "person without helmet": "person",
}


def load_labels(labels_dir):
    """解析 labels_dir 底下每個 VOC XML，套用 _CLASS_REMAP。回傳每張圖片一筆：
    {"name": 檔名, "width": int, "height": int, "boxes": [(類別, [x1,y1,x2,y2]), ...]}。
    原生類別不在 _CLASS_REMAP 裡的框會被丟棄，不會讓整張圖片的記錄消失。"""
    records = []
    for xml_path in sorted(Path(labels_dir).glob("*.xml")):
        root = ET.parse(xml_path).getroot()
        filename = root.findtext("filename")
        size = root.find("size")
        width = int(size.findtext("width"))
        height = int(size.findtext("height"))
        boxes = []
        for obj in root.findall("object"):
            mapped = _CLASS_REMAP.get(obj.findtext("name"))
            if mapped is None:
                continue
            bnd = obj.find("bndbox")
            box = [
                float(bnd.findtext("xmin")), float(bnd.findtext("ymin")),
                float(bnd.findtext("xmax")), float(bnd.findtext("ymax")),
            ]
            boxes.append((mapped, box))
        records.append({"name": filename, "width": width, "height": height, "boxes": boxes})
    return records


def sample_pool(records, n, seed):
    """從整個池子做決定性抽樣，取代 BDD100K 版本的 sample_bucket()——沒有桶名
    這個軸了，單純用 seed 建一個獨立 RNG，一樣保證同 seed 重複呼叫結果一致。"""
    rng = random.Random(seed)
    return rng.sample(records, min(n, len(records)))


def ground_truth_boxes(record):
    """單張圖片裡屬於 TARGET_CLASSES 的 (class_name, [x1,y1,x2,y2]) 標註框。
    篩選已經在 load_labels() 的 _CLASS_REMAP 階段做完了，這裡直接回傳。"""
    return list(record["boxes"])
```

If Task 1's report shows the real XML structure differs from the above (different tag names,
different nesting, missing `<size>` block, etc.), adapt this implementation to match the *real*
format before writing this code — do not force real files through parsing logic built for a
structure they don't have.

- [ ] **Step 4: Run to verify it passes**

```bash
python test_offline.py
```
Expected: every assertion passes, including all the untouched tests below the replaced section
(mAP, `translate_class_name`, `filter_detections_by_conf`, `format_ap`, `preprocess.py`,
`PREPROCESS_RECIPES`, `draw_and_save`, `yolo_format.py`, `vlm_prompt.py`) — these must still pass
unchanged, since none of their underlying modules were touched.

- [ ] **Step 5: Smoke-test against the real downloaded data (not just the fixture)**

```bash
source /usr/local/anaconda3/etc/profile.d/conda.sh && conda activate clipenv
python -c "
from data import load_labels, sample_pool, ground_truth_boxes, TARGET_CLASSES

records = load_labels('data/shel5k/<real Annotations dir from Task 1>')
print(f'loaded {len(records)} records')
sample = sample_pool(records, 5, 0)
for rec in sample:
    print(rec['name'], rec['width'], rec['height'], ground_truth_boxes(rec))
"
```
(Substitute the real labels directory path from Task 1's report.) Expected: no traceback, a
record count close to Task 1's Step 4 image count, and each sampled record shows plausible boxes
(non-empty for most images, class names limited to `person`/`hardhat`/`no-hardhat`).

- [ ] **Step 6: Commit**

```bash
git add data.py test_offline.py
git commit -m "Rewrite data.py for SHEL5K single-pool loading, replacing BDD100K bucket logic"
```

---

### Task 3: `run_prompt_ablation.py` — Round 1 driver (zero-shot baseline + static prompt engineering)

**Files:**
- Modify: `run_prompt_ablation.py` (full rewrite — bucket loop replaced with single-pool loop,
  `PROMPT_CONDITIONS` reduced from 3 BDD100K weather conditions to 2 PPE conditions)
- Modify: `.gitignore` (add `results_ppe_prompt_ablation/`)

**Interfaces:**
- Consumes: `load_labels`, `sample_pool`, `ground_truth_boxes`, `TARGET_CLASSES` from `data.py`
  (Task 2); `OpenVocabDetector` from `model.py` (unchanged); `mean_average_precision`,
  `format_ap` from `evaluate.py` (unchanged); `draw_and_save`, `filter_detections_by_conf` from
  `visualize.py` (unchanged).

- [ ] **Step 1: Replace `run_prompt_ablation.py`'s content**

```python
"""
PPE 安全帽合規偵測 Round 1：zero-shot 基準 vs 靜態 prompt 工程。比較「純類別
名稱」跟「詳細類別描述」兩種條件下 person/hardhat/no-hardhat 三類的 mAP@0.5
差異。不分桶——整個資料集當一個池子評估一次，這是這個專案第一次明確拋棄
「環境天候域泛化」評估框架後的新設計，取代原本逐桶比較的版本。

評估用的信心門檻（--conf）刻意設得極低（COCO/YOLO-val 慣例），避免 prompt
造成的信心分數位移在到達 mAP 計算之前就悄悄濾掉真陽性；範例圖另外用
--display-conf 篩選，不影響分數。

用法：
    python run_prompt_ablation.py --images data/shel5k/JPEGImages \
                                   --labels data/shel5k/Annotations \
                                   --n-samples 300
"""
import argparse
from pathlib import Path

from data import load_labels, sample_pool, ground_truth_boxes, TARGET_CLASSES
from model import OpenVocabDetector
from evaluate import mean_average_precision, format_ap
from visualize import draw_and_save, filter_detections_by_conf

PLAIN_PROMPTS = {"person": "person", "hardhat": "hardhat", "no-hardhat": "no-hardhat"}

ELABORATED_PROMPTS = {
    "person": "person, construction worker",
    "hardhat": "hardhat, safety helmet worn correctly on head",
    "no-hardhat": "bare head, no safety helmet, hard hat violation",
}

PROMPT_CONDITIONS = [("plain", PLAIN_PROMPTS), ("elaborated", ELABORATED_PROMPTS)]


def _build_classes_and_map(prompts):
    classes = [prompts[c] for c in TARGET_CLASSES]
    prompt_map = {prompts[c]: c for c in TARGET_CLASSES}
    return classes, prompt_map


def _detect_over_sample(detector, sample, img_dir):
    """對一批圖片跑目前 detector 設定的類別。回傳 (preds_by_class, per_image_dets)，
    per_image_dets 順序跟 sample 一致，供後續視覺化重複使用，避免同一張圖重複推論。"""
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
    ap.add_argument("--images", required=True, help="SHEL5K 圖片資料夾")
    ap.add_argument("--labels", required=True, help="SHEL5K VOC XML 標註資料夾")
    ap.add_argument("--n-samples", type=int, default=300, help="從整個池子抽樣幾張，不分桶")
    ap.add_argument("--out", default="results_ppe_prompt_ablation")
    ap.add_argument("--weights", default="yolov8s-worldv2.pt")
    ap.add_argument("--conf", type=float, default=0.001, help="評估用門檻（COCO/YOLO-val 慣例的極低值），不是展示用門檻")
    ap.add_argument("--display-conf", type=float, default=0.15, help="範例圖只畫信心分數 >= 這個值的框，不影響 mAP 計算")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    img_dir = Path(args.images)

    records = load_labels(args.labels)
    sample = sample_pool(records, args.n_samples, args.seed)

    gts_by_class = {c: [] for c in TARGET_CLASSES}
    for rec in sample:
        if not (img_dir / rec["name"]).exists():
            continue
        for cls_name, box in ground_truth_boxes(rec):
            gts_by_class[cls_name].append(box)

    detector = OpenVocabDetector(weights=args.weights, conf=args.conf)

    m_aps = {}
    per_class_aps = {}
    condition_results = {}
    for label, prompts in PROMPT_CONDITIONS:
        classes, prompt_map = _build_classes_and_map(prompts)
        detector.set_classes(classes, prompt_map=prompt_map)
        preds, per_image_dets = _detect_over_sample(detector, sample, img_dir)
        m_ap, per_class = mean_average_precision(preds, gts_by_class, TARGET_CLASSES)
        m_aps[label] = m_ap
        per_class_aps[label] = per_class
        condition_results[label] = per_image_dets
        print(f"{label}: mAP={m_ap:.3f}")

    delta = m_aps["elaborated"] - m_aps["plain"]
    print(f"\nn={len(sample)}  plain={m_aps['plain']:.3f}  elaborated={m_aps['elaborated']:.3f}  delta={delta:+.3f}")

    for label, _ in PROMPT_CONDITIONS:
        for rec, dets in condition_results[label][:4]:
            dets_for_display = filter_detections_by_conf(dets, args.display_conf)
            draw_and_save(img_dir / rec["name"], dets_for_display, out_dir / f"{label}_{rec['name']}")

    with open(out_dir / "report.md", "w", encoding="utf-8") as f:
        f.write("| #Images | mAP@0.5 (plain) | mAP@0.5 (elaborated) | Delta |\n")
        f.write("|---|---|---|---|\n")
        f.write(f"| {len(sample)} | {m_aps['plain']:.3f} | {m_aps['elaborated']:.3f} | {delta:+.3f} |\n")

    with open(out_dir / "report_per_class.md", "w", encoding="utf-8") as f:
        f.write("| Class | AP (plain) | AP (elaborated) |\n")
        f.write("|---|---|---|\n")
        for cls_name in TARGET_CLASSES:
            f.write(
                f"| {cls_name} | {format_ap(per_class_aps['plain'][cls_name])} | "
                f"{format_ap(per_class_aps['elaborated'][cls_name])} |\n"
            )

    print(f"\n已將對照範例圖與 report.md / report_per_class.md 寫入 {out_dir}/")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Smoke-verify with real data (small n)**

```bash
source /usr/local/anaconda3/etc/profile.d/conda.sh && conda activate clipenv
python run_prompt_ablation.py \
  --images data/shel5k/<real images dir from Task 1> \
  --labels data/shel5k/<real labels dir from Task 1> \
  --n-samples 20 \
  --out results_ppe_prompt_ablation_smoke
```
Expected: no traceback; two printed `plain: mAP=...` / `elaborated: mAP=...` lines followed by
the summary `n=... plain=... elaborated=... delta=...` line.
`results_ppe_prompt_ablation_smoke/report.md` has a 4-column table with exactly 1 data row.
`results_ppe_prompt_ablation_smoke/report_per_class.md` has a 3-column table with exactly 3 data
rows (`person`, `hardhat`, `no-hardhat`). The output directory contains up to 8 example images
(4 per condition × 2 conditions, fewer if the sample has fewer than 4 images with detections).

- [ ] **Step 3: Add the new results directory to `.gitignore`, clean up smoke output, commit**

Every prior round added its own `results_*/` output directory to `.gitignore` (check the current
file — it lists `results_prompt_ablation/`, `results_vlm_prompt_ablation/`, etc. individually,
not a wildcard), so this round's `results_ppe_prompt_ablation/` needs the same treatment before
the full run in Step 4, otherwise every example image in it shows up as untracked clutter in
`git status` forever (only `report.md`/`report_per_class.md` get force-added later, per the
established `git add -f` pattern in Step 5).

Add `results_ppe_prompt_ablation/` as a new line in `.gitignore` (anywhere among the existing
`results_*/` entries).

```bash
rm -rf results_ppe_prompt_ablation_smoke
git add run_prompt_ablation.py .gitignore
git commit -m "Rewrite run_prompt_ablation.py for PPE Round 1 (plain vs elaborated, single pool)"
```

- [ ] **Step 4: Run the full evaluation**

```bash
source /usr/local/anaconda3/etc/profile.d/conda.sh && conda activate clipenv
python run_prompt_ablation.py \
  --images data/shel5k/<real images dir from Task 1> \
  --labels data/shel5k/<real labels dir from Task 1> \
  --n-samples 300 \
  --out results_ppe_prompt_ablation
```
Expected: no traceback; completes in a few minutes (300 images × 2 conditions × 1 detector call
each = 600 detector inferences, no VLM involved in this round). Report the final printed
`plain`/`elaborated`/`delta` numbers back in full, plus the complete contents of
`results_ppe_prompt_ablation/report.md` and `report_per_class.md`.

- [ ] **Step 5: Commit the final reports**

```bash
git add -f results_ppe_prompt_ablation/report.md results_ppe_prompt_ablation/report_per_class.md
git commit -m "Add PPE Round 1 report: zero-shot baseline vs static prompt engineering"
```
