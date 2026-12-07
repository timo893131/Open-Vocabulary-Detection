"""
Error analysis from annotations and predictions only (no images needed):
what the missed violations are, and what the false alarms land on.

    python scripts/error_analysis.py --results /path/to/ovd_results --out results/phase2/error_analysis.md

Run at each method's val-selected best-F1 threshold (the usable operating point; at the
recall-90 threshold the target is not reached and alerts are dominated by noise).

Missed violation units are grouped by their bare-head box: none labelled, <16 px,
16-32 px, >=32 px. False alarms (no-hardhat alerts that caught no violation) are grouped
by what lies under the alert's centre, checked in this order:
  - a labelled hard-hat head (IoU >= 0.3): the model called a helmet a bare head;
  - inside a violating person that another alert already caught: a duplicate;
  - inside a compliant person: somewhere on a person wearing a helmet;
  - anything else: background or an unlabelled person.
"""
import argparse
import gzip
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ovd.eval.compliance import ComplianceEval  # noqa: E402
from ovd.eval.detection import iou_matrix  # noqa: E402
from ovd.eval.errors import head_of_unit, short_side, size_bucket  # noqa: E402

RUNS = [("ft_world_nall_s0", "d. YOLO-World fine-tuning（seed 0）"),
        ("closed_yolo11_nall_s0", "e. YOLO11s（seed 0）"),
        ("two_stage_vlm", "c. VLM 兩階段"),
        ("zs_elaborated", "b. 類別描述 prompt")]
MISS_ORDER = ["no head box", "<16px", "16–32px", "≥32px"]
FA_ORDER = ["helmet head", "duplicate", "compliant person", "background / unlabelled"]
FA_LABEL = {"helmet head": "戴安全帽的頭被判成沒戴", "duplicate": "同一個違規者的重複告警",
            "compliant person": "合規者身上其他位置", "background / unlabelled": "背景或未標註的人"}
MISS_LABEL = {"no head box": "沒有頭部標註", "<16px": "頭 <16px", "16–32px": "頭 16–32px", "≥32px": "頭 ≥32px"}


def load(p):
    p = Path(p)
    if not p.exists():
        return None
    op = gzip.open if p.suffix == ".gz" else open
    with op(p, "rt", encoding="utf-8") as f:
        return json.load(f)


def _inside(b, x, y):
    return b[0] <= x <= b[2] and b[1] <= y <= b[3]


def classify_false_alarm(box, gt, caught_persons):
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    hats = [b for c, b in gt["boxes"] if c == "hardhat"]
    if hats and iou_matrix([box], hats).max() >= 0.3:
        return "helmet head"
    if any(_inside(p, cx, cy) for p in caught_persons):
        return "duplicate"
    if any(_inside(b, cx, cy) for b, v in gt.get("persons", []) if not v):
        return "compliant person"
    return "background / unlabelled"


def analyse(gts, preds, thr):
    comp = ComplianceEval({k: gts[k] for k in preds}, preds)
    miss = {k: 0 for k in MISS_ORDER}
    totals = {k: 0 for k in MISS_ORDER}
    caught_persons = {}
    for name, kind, box, catch in comp.units:
        head = head_of_unit(kind, box, gts[name])
        key = size_bucket(short_side(head)) if head is not None else "no head box"
        totals[key] += 1
        if catch is None or catch < thr:
            miss[key] += 1
        elif kind == "person":
            caught_persons.setdefault(name, []).append(box)
    fa = {k: 0 for k in FA_ORDER}
    for name, _, box in comp.false_alarms(thr):
        fa[classify_false_alarm(box, gts[name], caught_persons.get(name, []))] += 1
    return miss, totals, fa


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--out", default="results/phase2/error_analysis.md")
    args = ap.parse_args()
    root = Path(args.results)
    gts = load(root / "meta" / "gt_test.json")
    md = ["# Phase 2 錯誤分析（test，val 上 F1 最佳的門檻）", "",
          "由 `scripts/error_analysis.py` 只用標註與預測檔計算，不需要影像。分類規則見腳本開頭說明。", ""]
    miss_rows = ["| 方法 | 門檻 | 漏報總數 | " + " | ".join(MISS_LABEL[k] for k in MISS_ORDER) + " |",
                 "|---|---|---|" + "---|" * len(MISS_ORDER)]
    fa_rows = ["| 方法 | 誤報總數 | " + " | ".join(FA_LABEL[k] for k in FA_ORDER) + " | precision（原指標） | precision（同一人只算一次告警） |",
               "|---|---|" + "---|" * len(FA_ORDER) + "---|---|"]
    for rid, label in RUNS:
        preds, m = load(root / "preds" / f"{rid}__test.json.gz"), load(root / "metrics" / f"{rid}.json")
        if preds is None or m is None:
            miss_rows.append(f"| {label} | 未測 | 未測 |" + " 未測 |" * len(MISS_ORDER))
            fa_rows.append(f"| {label} | 未測 |" + " 未測 |" * (len(FA_ORDER) + 2))
            continue
        thr = m["thresholds"]["best_f1"]
        miss, totals, fa = analyse(gts, preds, thr)
        n_miss, n_fa = sum(miss.values()), sum(fa.values())
        miss_rows.append(f"| {label} | {thr:.3f} | {n_miss} | " + " | ".join(
            f"{miss[k]} / {totals[k]}（{miss[k] / totals[k]:.0%} 漏）" if totals[k] else "—" for k in MISS_ORDER) + " |")
        tp = sum(totals.values()) - n_miss
        p_raw = tp / (tp + n_fa) if tp + n_fa else float("nan")
        p_dedup = tp / (tp + n_fa - fa["duplicate"]) if tp + n_fa - fa["duplicate"] else float("nan")
        fa_rows.append(f"| {label} | {n_fa} | " + " | ".join(
            f"{fa[k]}（{fa[k] / n_fa:.0%}）" if n_fa else "0" for k in FA_ORDER) + f" | {p_raw:.3f} | {p_dedup:.3f} |")
    md += ["## 漏報：沒被抓到的違規，依頭部大小", "", "格式：漏掉的數量 / 該類違規總數。", "", *miss_rows, "",
           "## 誤報：告警落在什麼上面", "",
           "「重複告警」是同一個已被抓到的違規者身上的第二個以上告警；合規指標把它算成誤報。"
           "最後一欄改用「同一人只算一次告警」重算 precision，只是另一種計法，主表的數字不變。", "", *fa_rows, ""]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(md), encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
