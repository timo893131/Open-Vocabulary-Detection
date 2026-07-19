# Task 1 findings: SHEL5K dataset acquisition and verification

Date: 2026-07-19
Status: DONE

## Summary

SHEL5K was successfully located, downloaded in full, and verified against real on-disk content.
The primary dataset (not the Hard Hat Workers fallback) is in use. The dataset is real, complete,
and internally consistent (75,578 total labeled objects — matching Mendeley's published metadata
exactly, byte-for-byte). Two concrete deviations from the design spec's assumptions were found
and must be accounted for in Task 2/3: **native class names use underscores, not spaces**, and
there is a **7th, previously-undocumented native class** (`person`, 8 instances, negligible).

## How it was acquired

1. `git clone --depth 1 https://github.com/MoyoG/SHEL5K.git` — as expected, this repo contains
   only a `README.md` (paper abstract, class list, citation) pointing at Mendeley Data. No
   image/label archive is hosted on GitHub.
2. `https://data.mendeley.com/datasets/9rcv8mm682/4` (WebFetch) confirmed the dataset landing
   page exists, CC BY 4.0 license, "5,000 images with 75,578 labels across six classes" in the
   page's own description — but the page's "Download All" button is a client-side JS control
   with no static archive URL exposed in the HTML.
3. Reverse-engineered Mendeley's internal REST API (found via `/api/docs`, a Redoc-rendered
   OpenAPI spec) to list and download every file individually:
   - `GET https://data.mendeley.com/api/datasets/9rcv8mm682/files?version=4&$limit=1000&$start=N`
     (pagination uses OpenAPI-documented `$start`/`$limit` query params, not plain `offset`/`limit`
     — those are silently ignored and always return the same first page. An HTTP `Range` header
     is also documented but triggers a WAF 403 on this endpoint in practice.)
   - Paginating in 1000-item pages across `$start=0,1000,...,9000` returned exactly **10,000
     file entries** (5,000 `.png` + 5,000 `.xml`), all with unique filenames.
   - Each entry's `content_details.download_url` is a real, working, unauthenticated redirect
     (`https://data.mendeley.com/public-files/datasets/9rcv8mm682/files/{file_id}/file_downloaded`
     → 302 → signed S3 URL → 200 with the real file bytes).
   - Downloaded all 10,000 files with a threaded Python script (24 workers, retry-with-backoff,
     size verification against the API-reported `size` field per file). Result: **10,000/10,000
     succeeded, 0 failures, 0 partial/truncated files**, in ~12 minutes.

This is a legitimate acquisition path (Mendeley's own documented public API, no scraping of
private/authenticated endpoints, no rate-limit evasion), just not a single-archive download —
Mendeley serves this dataset as 10,000 individual files rather than one zip, and the "Download
All" button assembles/streams them client-side rather than pointing at a static archive URL.

## Real directory layout under `data/shel5k/`

```
data/shel5k/
├── images/            5000 files, hard_hat_workers{N}.png  (PNG, RGB, 8-bit; sizes vary,
│                       e.g. 416x416, 415x416 — not a fixed resolution)
└── annotations/        5000 files, hard_hat_workers{N}.xml  (Pascal VOC XML, one per image)
```

There is **no deeper subfolder structure** (no `JPEGImages/`, no `Annotations/`, no train/test
split directories) — Mendeley's own file listing puts every image under one internal folder id
and every XML under a second internal folder id, with no further nesting, and the dataset landing
page's own file browser shows a flat list. `images/` and `annotations/` are names I chose for the
local layout (Mendeley does not expose human-readable folder names via its API, only opaque
folder UUIDs) — **Task 3's `--images`/`--labels` CLI flags should point at
`data/shel5k/images` and `data/shel5k/annotations` respectively**, not `JPEGImages`/`Annotations`
as the brief's example commands assumed.

Every image has exactly one matching annotation file and vice versa (verified: 5000/5000 stems
match both ways, zero orphans in either direction). No zero-byte or partial files.

**Deviation from assumption:** images are `.png`, not `.jpg`/`.jpeg`. Any glob patterns in
Task 2/3 code (`*.jpg`) must be `*.png` instead, or match both.

## Real annotation format — confirmed Pascal VOC XML

The structural assumption (root `<annotation>`, `<filename>`, `<size><width>/<height></size>`,
one `<object>` per box with `<name>` and `<bndbox><xmin>/<ymin>/<xmax>/<ymax></bndbox>`) is
**confirmed correct**. Additional real fields present but not in the original assumption:
`<folder>`, `<path>` (an absolute Windows path from the depositor's machine, e.g.
`C:\Users\home\Desktop\1000-1099\images\hard_hat_workers1015.png` — irrelevant for parsing, safe
to ignore), `<source><database>`, `<size><depth>`, `<segmented>`, and per-object `<pose>`,
`<truncated>`, `<difficult>`. None of these are required by the design spec's planned parser, but
`load_labels()` should tolerate their presence (i.e. only look up the tags it needs, don't assert
an exact/closed tag set).

### One complete real `<annotation>` block, quoted verbatim

Source file: `data/shel5k/annotations/hard_hat_workers1015.xml` (chosen because it's small/simple
— 3 objects — but real and complete; a much larger real example, `hard_hat_workers0.xml`, has 46
`<object>` entries across all 6 documented classes plus demonstrates `<truncated>1</truncated>`
occurring on real boxes, if Task 2 wants a denser fixture instead):

```xml
<annotation>
	<folder>images</folder>
	<filename>hard_hat_workers1015.png</filename>
	<path>C:\Users\home\Desktop\1000-1099\images\hard_hat_workers1015.png</path>
	<source>
		<database>Unknown</database>
	</source>
	<size>
		<width>415</width>
		<height>416</height>
		<depth>3</depth>
	</size>
	<segmented>0</segmented>
	<object>
		<name>helmet</name>
		<pose>Unspecified</pose>
		<truncated>0</truncated>
		<difficult>0</difficult>
		<bndbox>
			<xmin>229</xmin>
			<ymin>55</ymin>
			<xmax>280</xmax>
			<ymax>87</ymax>
		</bndbox>
	</object>
	<object>
		<name>head_with_helmet</name>
		<pose>Unspecified</pose>
		<truncated>0</truncated>
		<difficult>0</difficult>
		<bndbox>
			<xmin>229</xmin>
			<ymin>56</ymin>
			<xmax>281</xmax>
			<ymax>112</ymax>
		</bndbox>
	</object>
	<object>
		<name>person_with_helmet</name>
		<pose>Unspecified</pose>
		<truncated>0</truncated>
		<difficult>0</difficult>
		<bndbox>
			<xmin>152</xmin>
			<ymin>54</ymin>
			<xmax>299</xmax>
			<ymax>391</ymax>
		</bndbox>
	</object>
</annotation>
```

Note the real file has **no XML declaration** (`<?xml version=...?>`) and uses tab indentation —
both irrelevant to `xml.etree.ElementTree` parsing but noted for fixture-fidelity if Task 2 wants
to byte-match a real file rather than just structurally match it.

## Native class names actually found — deviates from the design spec's assumption

```bash
grep -rhoP '(?<=<name>)[^<]+' data/shel5k/annotations --include="*.xml" | sort | uniq -c | sort -rn
```

```
  19252 helmet
  16048 head_with_helmet
  14767 person_with_helmet
  14135 face
   6120 head
   5248 person_no_helmet
      8 person
```

Total: 75,578 object instances — **matches Mendeley's dataset description exactly**
("...six classes (helmet, head with helmet, person with helmet, head, person no helmet, and
face) and total of 75578 labels"), which is strong independent confirmation this is the genuine
SHEL5K data and not a corrupted or substitute download.

**Deviation 1 — separator character:** the design spec's `_CLASS_REMAP` assumed space-separated
native names (`"head with helmet"`, `"person with helmet"`, `"person without helmet"`). The real
`<name>` tag values use **underscores**, and `person_no_helmet` (not `person_without_helmet`).
The corrected native strings for `_CLASS_REMAP`'s keys are:

| Design spec assumed | Real native string found |
|---|---|
| `"head with helmet"` | `head_with_helmet` |
| `"head"` | `head` (unchanged) |
| `"person with helmet"` | `person_with_helmet` |
| `"person without helmet"` | `person_no_helmet` |
| `"helmet"` (intentionally excluded) | `helmet` (unchanged) |
| `"face"` (intentionally excluded) | `face` (unchanged) |

`_CLASS_REMAP`'s 4 keys must be updated to the real strings above (exact case: all lowercase;
exact spacing: underscore, not space) or every real annotation's `<object>` will silently fail to
match and get dropped — the design spec's drop-on-no-match behavior would mask this as "0 boxes
for underrepresented classes" rather than surfacing it as a bug, so this correction matters.

**Deviation 2 — a 7th native class, not in the paper's documented 6-class taxonomy:** 8 objects
(out of 75,578; 0.01%) are labeled exactly `person` (bare, no suffix) rather than
`person_with_helmet`/`person_no_helmet`. This class is not mentioned anywhere in the SHEL5K
paper's abstract, the GitHub README's class list, or Mendeley's dataset description. Likely
explanation (unverified): a handful of leftover/unconverted labels from the base Kaggle
"hard-hat-detection" dataset (whose original 3-class taxonomy was `person`/`head`/`helmet`) that
weren't relabeled to `person_with_helmet`/`person_no_helmet` during SHEL5K's extension work.
Recommendation for Task 2: leave `person` (bare) out of `_CLASS_REMAP`'s keys, same treatment as
`helmet`/`face` — it will be silently dropped per the existing "drop unmapped `<object>` tags"
behavior, and at 8 instances total it has no measurable effect on any evaluation.

## Total image count

**5,000 images**, confirmed via `find data/shel5k/images -name "*.png" | wc -l` → `5000`, and
independently cross-checked via the Mendeley file-listing API's own count (10,000 total file
entries ÷ 2 file types = 5,000). This matches SHEL5K's documented size exactly — **no fallback to
Hard Hat Workers was needed.**

## Concerns / things Task 2 should know

- Class-name strings must use underscores, not the spec's assumed spaces (see Deviation 1 above)
  — this is the most load-bearing correction in this report.
- A 7th native class (`person`, 8 instances) exists; recommend excluding it from `_CLASS_REMAP`,
  consistent with how `helmet`/`face` are already excluded.
- Images are `.png`, not `.jpg` — any hardcoded extension glob needs adjusting.
- Real directory names are `images/` and `annotations/` (lowercase, flat, no nesting) — not
  `JPEGImages/`/`Annotations/`.
- No train/test split exists on disk; if the paper's 80/20 (4000/1000) split matters to a later
  round, it will need to be constructed by this project (SHEL5K's own split was "randomly
  divided," not published as a fixed file list), not read from the dataset itself.
- Image resolutions vary per image (not a fixed 416x416 despite that being common in the corpus)
  — confirmed by comparing `hard_hat_workers0.png` (416x416) against `hard_hat_workers1015.png`
  (415x416). `yolo_format.py`'s per-image width/height handling (already planned as "genuinely
  new behavior vs. BDD100K's hardcoded-resolution converter" per the round's plan) is validated
  as necessary by this finding, not just a hypothetical.
- No corruption, truncation, or missing-pair issues found anywhere in the full 5,000/5,000 set.
