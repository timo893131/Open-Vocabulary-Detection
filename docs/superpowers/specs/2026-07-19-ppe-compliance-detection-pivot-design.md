# PPE (Hard Hat) Compliance Detection — Domain Pivot Design

Date: 2026-07-19
Status: Approved, not yet implemented

## Purpose

Six rounds of experiments on BDD100K (driving-scene weather-domain generalization) established a
consistent pattern: any intervention that does not touch model weights (static prompt templates,
VLM-generated long/short dynamic prompts, classical image preprocessing) never beat the zero-shot
baseline — 4 of 6 rounds were negative, 1 was a genuine positive (per-bucket fine-tuning), 1 was
mixed. Fine-tuning's gains tracked almost linearly with training-image count, but BDD100K's local
copy is only 1.66% downloaded (1,160 of 69,863 labeled train images on disk), and its `fog`
condition is structurally tiny even at 100% completeness (130 labeled train images total, not a
download gap). The user decided to stop working around dataset scarcity and instead pivot the
project to a different task domain entirely, explicitly dropping the "domain generalization"
framing (no more clean-vs-adverse-condition bucketed comparison) in favor of whatever lets this
codebase's existing method matrix — zero-shot open-vocabulary detection, prompt engineering,
VLM-assisted dynamic prompting, classical preprocessing, lightweight fine-tuning, all evaluated via
a custom mAP@0.5 — produce the clearest, most data-abundant, most convincing results.

**Chosen domain: construction-site hard-hat compliance detection.** Three classes only —
`person`, `hardhat` (a person's head with a hard hat worn correctly), `no-hardhat` (a bare head,
no hard hat) — a deliberately narrow taxonomy to avoid repeating BDD100K's rare-class trap
(`bicycle`/`motorcycle` had zero ground truth in every sampled bucket across all six rounds;
`rider` had near-zero AP almost everywhere despite having ground truth).

This round also revisits VLM-assisted prompting with a materially different design (see
"VLM two-stage crop classification" below) rather than reusing Round 5/6's per-image
whole-scene-description mechanism, because that mechanism does not transfer to this domain (see
rationale below).

## Implementation sequencing

This document specifies the full target picture (foundational data pipeline plus all four
method-matrix rounds) so the rationale is written down once, in context, rather than
re-litigated per round. But matching every prior round of this project (each of the six
BDD100K rounds got its own design spec + implementation plan, built only after the previous
round's results were in), **only the foundational data pipeline and Round 1 (zero-shot baseline
+ static prompt engineering) are in scope for the implementation plan that follows this spec.**
Rounds 2-4 (VLM two-stage classification, preprocessing, fine-tuning) remain documented here as
target design intent, but each gets its own follow-up design-spec-and-plan cycle, written after
the prior round's actual results are known — exactly like the BDD100K lineage. One concrete
consequence: `classify_crop()`'s exact VLM instruction wording (Round 2) is deliberately left
unpinned in this document; it will be finalized in that round's own design spec, the same way
every prior round pinned its exact prompt text only in its own spec, not upfront in a shared
document.

## Non-goals

- No environmental/condition bucketing of any kind. Evaluation is a single overall pool: one
  `report.md` table (class × condition), not a bucket × condition table.
- No broader PPE taxonomy (vests, gloves, masks, goggles) — scope is capped at the 3 classes
  above, by explicit user decision, specifically to keep per-class instance counts healthy.
- No reuse of BDD100K, `data/bdd100k/`, or any weather/timeofday concept. This is a clean
  domain swap, not a supplement to the driving-detection lineage.
- No architectural changes to `model.py` (`OpenVocabDetector`) or `evaluate.py` (mAP@0.5
  computation) — both are already domain-agnostic and require zero changes.

## Dataset

**Primary: SHEL5K** (extension of the Safety Helmet Wearing Dataset). 5,000 real-world images,
75,578 total labels across 6 native classes (`helmet`, `head`, `head with helmet`,
`person with helmet`, `person without helmet`, `face`). CC BY license. Published via a
peer-reviewed paper (PMC) and mirrored on Mendeley Data and GitHub (`MoyoG/SHEL5K`).

**Label remapping** (native SHEL5K class → this project's `TARGET_CLASSES`):

| SHEL5K native class | Instance count | Maps to |
|---|---|---|
| `head with helmet` | 16,048 | `hardhat` |
| `head` (bare) | 6,120 | `no-hardhat` |
| `person with helmet` | 14,767 | `person` |
| `person without helmet` | 5,248 | `person` |
| `helmet` | 19,252 | *unused* |
| `face` | 14,135 | *unused* |

**Note on this table**: The class name strings listed above use spaces (e.g. `"head with helmet"`) and document the original design reasoning. These exact strings were superseded by Round 1's dataset verification — the real SHEL5K strings use underscores (e.g. `head_with_helmet`, `person_with_helmet`, `person_no_helmet`). See `data.py` and `docs/superpowers/plans/ppe-round1-task1-dataset-report.md` for the authoritative, verified mapping.

After remapping: `hardhat`=16,048, `no-hardhat`=6,120, `person`=20,015 — every target class has a
healthy five-figure instance count; `no-hardhat` (the class most analogous to BDD100K's
perennially-starved rare classes) is smallest but still ~47x larger than BDD100K's fog training
set ever was even at full download.

**Fallback: Hard Hat Workers** (Roboflow public dataset, CC0). 7,041 images, native classes
`helmet`(19,747)/`head`(6,677)/`person`(615) map 1:1 to `hardhat`/`no-hardhat`/`person`. CC0 is
the more permissive license and Roboflow-hosted datasets are typically the most reliable to
download programmatically (versus a Mendeley Data / GitHub raw-file mirror). Its `person` class
is comparatively thin (615 vs. SHEL5K's 20,015) — acceptable since `person` is not the compliance
signal this project cares about, but noted as the reason SHEL5K is primary, not this dataset.

**Mandatory first implementation step — verify before building anything else**: confirm SHEL5K's
Mendeley Data / GitHub download actually completes and the label format matches what's assumed
below (Pascal VOC XML, one file per image, each `<object>` with a `<name>` in the 6-class native
taxonomy and a `<bndbox>` in absolute pixel `xmin/ymin/xmax/ymax`, plus an `<size>` block with the
image's actual width/height — this is inferred from the dataset's SHWD lineage, which uses VOC
format, but has not been independently opened and inspected in this session). If this assumption
is wrong, or the download does not fully complete, fall back to Hard Hat Workers before writing
any parsing code against unverified assumptions — this project has been burned once already
(BDD100K) by treating "the dataset page exists" as equivalent to "the dataset is actually usable
locally."

## Components

### 1. `data.py` — replaces bucket-based loading with single-pool loading

Removed entirely: `bucket_images()`, `REFERENCE_BUCKET`, `EVAL_BUCKETS`, all weather/timeofday
concepts, `sample_bucket()`.

```python
TARGET_CLASSES = ["person", "hardhat", "no-hardhat"]

_CLASS_REMAP = {
    "head with helmet": "hardhat",
    "head": "no-hardhat",
    "person with helmet": "person",
    "person without helmet": "person",
    # "helmet" and "face" (native SHEL5K classes) are intentionally absent — dropped, not
    # renamed, so a record containing only these produces zero remapped boxes for that image
    # rather than a silent KeyError.
}

def load_labels(labels_dir) -> list[dict]:
    """Parse every VOC XML in labels_dir, remap classes via _CLASS_REMAP, return one record
    per image: {"name": ..., "width": ..., "height": ..., "boxes": [(class_name, box), ...]}.
    Boxes whose native class has no _CLASS_REMAP entry are dropped, not raised on."""

def sample_pool(records, n, seed) -> list[dict]:
    """Deterministic seeded sample from the single pool — the no-bucket equivalent of
    sample_bucket(). Same determinism guarantee (independent of call order, repeatable)."""

def ground_truth_boxes(rec) -> list[tuple[str, tuple]]:
    """Same shape/contract as before: returns (class_name, box) pairs for one record."""
```

**Note on this code block**: The `_CLASS_REMAP` keys shown above use spaces (e.g. `"head with helmet"`) and document the original design intent. These exact strings were superseded by Round 1's dataset verification — the real SHEL5K strings use underscores (e.g. `head_with_helmet`, `person_with_helmet`, `person_no_helmet`). See `data.py` and `docs/superpowers/plans/ppe-round1-task1-dataset-report.md` for the authoritative, verified implementation.

### 2. `yolo_format.py` — per-image dimensions instead of a hardcoded constant

BDD100K's converter hardcoded `IMG_W, IMG_H = 1280, 720` because every BDD100K image shared that
resolution. SHEL5K images do not have a single fixed resolution, so `to_yolo_label_lines()` must
read width/height from each record (`data.py`'s `load_labels()` already captures this per-image
from the VOC XML's `<size>` block) rather than a module-level constant. `split_train_val()`'s
sort-then-seeded-shuffle determinism logic is unchanged, just called once on the whole pool
instead of once per bucket.

### 3. `prepare_yolo_dataset.py` — same shape, single pool

Same responsibility (filter to images present on disk, symlink rather than copy, build the
YOLO-format directory tree), but iterates the single pool instead of per-bucket. Given SHEL5K's
5,000-image scale, a full download is expected to be feasible in one pass — no partial-download
contingency is designed in, but the mandatory verification step above exists precisely to catch
it early if that assumption is wrong.

### 4. `model.py`, `evaluate.py` — unchanged

`OpenVocabDetector` and the mAP@0.5 implementation are already domain-agnostic (`TARGET_CLASSES`
is just a list of strings passed in at call time). Zero changes.

### 5. `preprocess.py` — one recipe, no bucket table

`PREPROCESS_RECIPES`'s bucket-name-keyed dict has no meaning without buckets. Replaced with a
single enhancement function applied uniformly to the whole pool: a CLAHE-based contrast/sharpness
enhancement (rationale: hardhat-vs-bare-head discrimination depends on fine head/brim-region
detail, so local contrast enhancement is the most directly relevant of the three existing recipes
— `enhance_low_light`'s CLAHE mechanism is reused as-is, `enhance_denoise` and `enhance_dehaze`
are dropped since there is no fog/rain analog in this domain). The ablation becomes a single
raw-vs-enhanced comparison over the whole pool, structurally like Round 3 but with one condition
pair instead of four bucket-specific recipes.

### 6. `vlm_prompt.py` — two-stage crop classification (new mechanism, not an extension)

**Why the Round 5/6 mechanism does not transfer**: that design generated one description per
*image* and applied it to every class's prompt uniformly (`"{cls}, {description}"`), which is
coherent when the varying condition is global (weather affects the whole frame equally). PPE
compliance is not global — a single construction-site photo routinely contains both compliant and
non-compliant workers simultaneously, so one whole-image description cannot disambiguate which
detected region is which. A per-image description would blur exactly the signal this round exists
to test.

**New design**: detect first, classify second.

```python
def classify_crop(image_crop, instruction=HELMET_CLASSIFY_PROMPT) -> str:
    """One VLM call on a single cropped region (not a full image). Returns "hardhat" or
    "no-hardhat" (forced two-way choice — the crop is already known to be a head region from
    Stage 1, so the only open question is helmet-worn vs. not)."""
```

Pipeline: (1) run the base detector with a neutral, class-agnostic `"head"` prompt to get
candidate head-region boxes — this stage does not attempt to distinguish hardhat from
no-hardhat, it only proposes "here is a head"; (2) crop each candidate region from the source
image at its detected box; (3) call `classify_crop()` on each crop independently; (4) the VLM's
per-crop answer becomes that detection's final class label (`hardhat` or `no-hardhat`),
overriding whatever the neutral Stage-1 prompt would have produced. `person` detection runs
separately via ordinary zero-shot detection with a plain `"person"` prompt — it is a full-body
box, a different region than the head crops, and is not passed through the VLM stage.

This is the most direct test of "does describing an individual object's state help" available
without conflating it with the whole-image-context confound that sank Round 5/6.

### 7. Method-matrix rounds (four rounds, matching the prior project's cadence — Round 1 folds
   the zero-shot baseline and static prompt engineering together, exactly like the original
   BDD100K Round 1 did — one overall comparison per round instead of one per bucket)

1. **Round 1 — zero-shot baseline + static prompt engineering** (in scope for the immediate
   implementation plan). Three fixed prompt conditions, tested in one pass over the whole pool:
   - `plain`: `PLAIN_PROMPTS = {"person": "person", "hardhat": "hardhat", "no-hardhat": "no-hardhat"}`
   - `elaborated`: `ELABORATED_PROMPTS = {"person": "person, construction worker", "hardhat":
     "hardhat, safety helmet worn correctly on head", "no-hardhat": "bare head, no safety
     helmet, hard hat violation"}`
   These exact strings are fixed verbatim — this round tests whether *class-defining* detail
   (describing what the class itself looks like) helps CLIP separate hardhat/no-hardhat, as
   distinct from the original Round 1's *scene-context* detail (weather words unrelated to the
   class itself), which never helped across three independent replications on BDD100K.
2. **Round 2 — VLM two-stage crop classification** (future spec) — the mechanism described
   above, compared against the zero-shot baseline.
3. **Round 3 — preprocessing** (future spec) — raw vs. CLAHE-enhanced, single pool.
4. **Round 4 — fine-tuning** (future spec) — zero-shot vs. fine-tuned (`FREEZE_LAYERS=10`, same
   recipe as the prior project's Round 4) on SHEL5K's own train split, evaluated on its val
   split.

Each round's driver script follows the prior project's established shape (argparse CLI,
`--conf 0.001` eval threshold / `--display-conf 0.15` display-only threshold convention,
`report.md` + `report_per_class.md` outputs, saved example images) but with the bucket loop
removed — one comparison per round, not four.

## Output format

`report.md` (per round): a single summary row (no bucket column, since there is exactly one
pool): `| #Images | mAP@0.5 (condition A) | mAP@0.5 (condition B) | Δ |`. Round 1 has exactly two
conditions (`plain`, `elaborated`), so `report.md` has exactly one data row with those two
columns plus their delta — this is the single-pool equivalent of the prior project's
one-row-per-bucket table, collapsed to one row total since bucketing is gone.

`report_per_class.md`: `| Class | AP (condition A) | AP (condition B) |` — same shape as every
prior round, just without a `Bucket` column.

## Error handling

- Missing image files: same skip-and-continue pattern as every prior script.
- A VOC XML with an `<object><name>` outside `_CLASS_REMAP`'s keys (e.g. native `helmet` or
  `face`): silently drop that one `<object>` entry, do not drop the whole image record — an
  image can still contribute valid `hardhat`/`no-hardhat`/`person` boxes alongside dropped ones.
- VLM crop classification returning something other than exactly "hardhat"/"no-hardhat": treat
  as a parse failure, log and skip that detection (do not guess a default) — mirrors this
  project's existing philosophy of not silently fabricating data on ambiguous model output.

## Testing (offline logic in `test_offline.py`; real-model smoke tests separately)

1. `data.py`: `_CLASS_REMAP` + `load_labels()` against a small fixture VOC XML (assert exact
   remapped class names, dropped-class handling, per-image width/height captured correctly).
2. `sample_pool()`: determinism tests mirroring the existing `sample_bucket()` tests (same
   seed+call-order-independence guarantees, minus the bucket-name axis).
3. `yolo_format.py`: conversion test using two fixture images with *different* resolutions
   (this is the one genuinely new behavior vs. BDD100K's hardcoded-resolution converter) —
   assert normalized coordinates come out correctly for both.
4. `vlm_prompt.py`: `classify_crop()`'s prompt-construction logic tested offline (pure string
   assembly); the actual VLM call is a real-model smoke test only (2-3 real crops, manual
   plausibility check), matching the pattern used for `VLMPromptGenerator.describe()` in prior
   rounds.
5. Full run at whatever `n` the downloaded pool size supports (to be fixed once the mandatory
   dataset-download verification step confirms actual image counts).

## Deferred (not in scope for this design)

- Any PPE class beyond `person`/`hardhat`/`no-hardhat` (vests, gloves, masks) — explicit user
  scope decision, revisit only if this round's results justify the added class-imbalance risk.
- Applying VLM two-stage classification (Round 2) on top of Round 4's fine-tuned checkpoint
  (mirrors the prior project's practice of keeping each round's axis uncontaminated by others)
  — a possible future round, not built now.
- Hard Hat Workers as anything other than a fallback — only build against it if the SHEL5K
  download-verification step fails.
