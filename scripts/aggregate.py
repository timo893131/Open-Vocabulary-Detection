"""
Turn an unzipped results folder (from scripts/package_results.py) into the report:
markdown tables under results/phase2/ and figures under docs/img/.

    python scripts/aggregate.py --results /path/to/ovd_results --out results/phase2 --img docs/img

Every number written comes from a metrics/latency/meta JSON in that folder; a missing
run is written as "未測" (not run), never estimated.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ovd import TARGET_CLASSES  # noqa: E402
from ovd.config import DATA_EFFICIENCY_N, N_BOOT, SEEDS  # noqa: E402
from ovd.eval.bootstrap import mean_std, paired_bootstrap_delta  # noqa: E402
from ovd.eval.detection import DetectionEval  # noqa: E402
from ovd.eval.compliance import ComplianceEval  # noqa: E402
from ovd.jobs import run_id  # noqa: E402

NA = "未測"
ZERO_SHOT = [("zs_plain", "a. YOLO-World zero-shot（純類別名稱）"),
             ("zs_elaborated", "b. 類別描述 prompt"),
             ("two_stage_vlm", "c. VLM 兩階段（Qwen2-VL）")]
TRAINED = [("world", "d. YOLO-World fine-tuning"), ("closed", "e. YOLO11s（封閉類別）")]
COLORS = {"zs_plain": "#9c9c9c", "zs_elaborated": "#f2a600", "two_stage_vlm": "#00b894",
          "world": "#257de0", "closed": "#f47230"}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e5e5e5"
EN = {"zs_plain": "a. zero-shot, class names", "zs_elaborated": "b. descriptive prompts",
      "two_stage_vlm": "c. VLM two-stage", "world": "d. YOLO-World fine-tuned", "closed": "e. YOLO11s (closed-set)"}


def load(path):
    import gzip

    p = Path(path)
    if not p.exists():
        return None
    if p.suffix == ".gz":
        with gzip.open(p, "rt", encoding="utf-8") as f:
            return json.load(f)
    return json.loads(p.read_text(encoding="utf-8"))


def f3(x):
    return NA if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.3f}"


def ci(d):
    return f"{d['value']:.3f} [{d['ci_low']:.3f}, {d['ci_high']:.3f}]"


def pm(ms):
    if ms["mean"] is None:
        return NA
    if ms["n"] == 1:
        return f"{ms['mean']:.3f}（僅 1 個 seed）"
    return f"{ms['mean']:.3f} ± {ms['std']:.3f}（n={ms['n']}）"


class Results:
    def __init__(self, root):
        self.root = Path(root)

    def metrics(self, rid):
        return load(self.root / "metrics" / f"{rid}.json")

    def meta(self, name):
        return load(self.root / "meta" / name)

    def preds(self, rid, split):
        return load(self.root / "preds" / f"{rid}__{split}.json.gz")

    def latency(self, name):
        return load(self.root / "latency" / f"{name}.json")


def trained_runs(R, kind, n):
    return [m for m in (R.metrics(run_id(kind, n, s)) for s in SEEDS) if m]


def _get(m, *keys):
    for k in keys:
        if m is None:
            return None
        m = m.get(k)
    return m


def method_table(R):
    rows = ["| 方法 | 訓練標註 | mAP@0.5 | mAP@0.5:0.95 | 違規 recall | 違規 precision | 違規 F1 | 影像告警 recall / precision | 門檻（val 選定） |",
            "|---|---|---|---|---|---|---|---|---|"]
    for rid, label in ZERO_SHOT:
        m = R.metrics(rid)
        if not m:
            rows.append(f"| {label} | 0 | {NA} | {NA} | {NA} | {NA} | {NA} | {NA} | {NA} |")
            continue
        c = m.get("test_ci", {})
        at = m["test"]["at_threshold"]["recall90"]
        rows.append("| {} | 0 | {} | {} | {} | {} | {} | {:.3f} / {:.3f} | {}{} |".format(
            label, ci(c["mAP50"]) if "mAP50" in c else f3(m["test"]["detection"]["mAP50"]),
            ci(c["mAP50_95"]) if "mAP50_95" in c else f3(m["test"]["detection"]["mAP50_95"]),
            ci(c["person_recall@recall90"]) if c else f3(at["person"]["recall"]),
            ci(c["person_precision@recall90"]) if c else f3(at["person"]["precision"]),
            ci(c["person_f1@recall90"]) if c else f3(at["person"]["f1"]),
            at["image"]["recall"], at["image"]["precision"], at["threshold"],
            "" if m["thresholds"]["recall90_reached_on_val"] else "（val 未達 0.90）"))
    for kind, label in TRAINED:
        runs = trained_runs(R, kind, None)
        if not runs:
            rows.append(f"| {label} | 3,500 | {NA} | {NA} | {NA} | {NA} | {NA} | {NA} | {NA} |")
            continue

        def ms(*k):
            return pm(mean_std([_get(r, *k) for r in runs]))
        img_r = mean_std([_get(r, "test", "at_threshold", "recall90", "image", "recall") for r in runs])
        img_p = mean_std([_get(r, "test", "at_threshold", "recall90", "image", "precision") for r in runs])
        thr = mean_std([_get(r, "thresholds", "recall90") for r in runs])
        miss = sum(not _get(r, "thresholds", "recall90_reached_on_val") for r in runs)
        note = f"（{miss}/{len(runs)} 個 seed 在 val 未達 0.90）" if miss else ""
        rows.append("| {} | 3,500 | {} | {} | {} | {} | {} | {:.3f} / {:.3f} | {:.3f}（平均）{} |".format(
            label, ms("test", "detection", "mAP50"), ms("test", "detection", "mAP50_95"),
            ms("test", "at_threshold", "recall90", "person", "recall"),
            ms("test", "at_threshold", "recall90", "person", "precision"),
            ms("test", "at_threshold", "recall90", "person", "f1"), img_r["mean"], img_p["mean"], thr["mean"], note))
    return "\n".join(rows)


def best_f1_table(R):
    """Second operating point: the threshold with the best violation F1 on val, applied to test."""
    rows = ["| 方法 | 門檻（val 選定） | 違規 recall | 違規 precision | 違規 F1 | 影像告警 recall / precision |",
            "|---|---|---|---|---|---|"]
    for rid, label in ZERO_SHOT:
        m = R.metrics(rid)
        at = _get(m, "test", "at_threshold", "best_f1")
        if not at:
            rows.append(f"| {label} | {NA} | {NA} | {NA} | {NA} | {NA} |")
            continue
        p, i = at["person"], at["image"]
        rows.append(f"| {label} | {at['threshold']:.3f} | {p['recall']:.3f} | {p['precision']:.3f} | {p['f1']:.3f} | "
                    f"{i['recall']:.3f} / {i['precision']:.3f} |")
    for kind, label in TRAINED:
        runs = trained_runs(R, kind, None)
        if not runs:
            rows.append(f"| {label} | {NA} | {NA} | {NA} | {NA} | {NA} |")
            continue

        def ms(*k):
            return pm(mean_std([_get(r, "test", "at_threshold", "best_f1", *k) for r in runs]))
        thr = mean_std([_get(r, "thresholds", "best_f1") for r in runs])
        img_r = mean_std([_get(r, "test", "at_threshold", "best_f1", "image", "recall") for r in runs])
        img_p = mean_std([_get(r, "test", "at_threshold", "best_f1", "image", "precision") for r in runs])
        rows.append(f"| {label} | {thr['mean']:.3f}（平均） | {ms('person', 'recall')} | {ms('person', 'precision')} | "
                    f"{ms('person', 'f1')} | {img_r['mean']:.3f} / {img_p['mean']:.3f} |")
    return "\n".join(rows)


def recall_ceiling_note(R):
    """Test recall at the lowest threshold: the most a method can catch, and what it misses."""
    lines = []
    for kind, label in TRAINED:
        runs = trained_runs(R, kind, None)
        if not runs:
            continue
        top = mean_std([_get(r, "test", "curve_person")[0]["recall"] for r in runs])
        nohead = mean_std([_get(r, "test", "recall_by_attribute", "size", "no head box", "recall") for r in runs])
        n_nohead = _get(runs[0], "test", "recall_by_attribute", "size", "no head box", "n")
        lines.append(f"- {label}：門檻降到最低（{_get(runs[0], 'test', 'curve_person')[0]['threshold']}）時 test 違規 recall 為 "
                     f"{pm(top)}；其中沒有頭部標註的違規（n={n_nohead}）只抓到 {pm(nohead)}。")
    if not lines:
        return ""
    return ("recall ≥ 0.90 的目標在 val 上達不到時，門檻會落在網格最低值，precision 隨之崩落。各方法能達到的 recall 上限：\n\n"
            + "\n".join(lines))


def per_class_table(R):
    rows = ["| 方法 | " + " | ".join(f"AP50 {c}" for c in TARGET_CLASSES) + " |", "|---|" + "---|" * len(TARGET_CLASSES)]
    for rid, label in ZERO_SHOT:
        m = R.metrics(rid)
        pc = _get(m, "test", "detection", "per_class") or {}
        rows.append(f"| {label} | " + " | ".join(f3(_get(pc, c, "AP50")) for c in TARGET_CLASSES) + " |")
    for kind, label in TRAINED:
        runs = trained_runs(R, kind, None)
        rows.append(f"| {label} | " + " | ".join(
            pm(mean_std([_get(r, "test", "detection", "per_class", c, "AP50") for r in runs])) if runs else NA
            for c in TARGET_CLASSES) + " |")
    return "\n".join(rows)


def data_efficiency(R):
    curves = {}
    for kind, _ in TRAINED:
        pts = []
        for n in DATA_EFFICIENCY_N:
            runs = trained_runs(R, kind, n)
            pts.append({"n": 3500 if n is None else n,
                        "mAP50": mean_std([_get(r, "test", "detection", "mAP50") for r in runs]),
                        "f1": mean_std([_get(r, "test", "at_threshold", "best_f1", "person", "f1") for r in runs])})
        curves[kind] = pts
    ref = {rid: R.metrics(rid) for rid, _ in ZERO_SHOT}
    best_zs = max(((rid, m["test"]["detection"]["mAP50"]) for rid, m in ref.items() if m),
                  key=lambda x: x[1], default=None)
    rows = ["| 訓練圖張數 | d. YOLO-World FT mAP@0.5 | e. YOLO11s mAP@0.5 | d. 違規 F1（val 最佳 F1 門檻） | e. 違規 F1（val 最佳 F1 門檻） |", "|---|---|---|---|---|"]
    for i, n in enumerate(DATA_EFFICIENCY_N):
        w, c = curves["world"][i], curves["closed"][i]
        rows.append(f"| {3500 if n is None else n} | {pm(w['mAP50'])} | {pm(c['mAP50'])} | {pm(w['f1'])} | {pm(c['f1'])} |")
    crossing = {}
    if best_zs:
        for kind in curves:
            hit = [p["n"] for p in curves[kind] if p["mAP50"]["mean"] is not None and p["mAP50"]["mean"] > best_zs[1]]
            crossing[kind] = min(hit) if hit else None
    return curves, best_zs, crossing, "\n".join(rows)


def paired_deltas(R, n_boot=N_BOOT):
    gt = R.meta("gt_test.json")
    if gt is None:
        return NA
    rows = ["| 比較（test，同一批影像成對 bootstrap） | Δ mAP@0.5 [95% CI] | b 不優於 a 的比例 |", "|---|---|---|"]
    pairs = [("zs_plain", "zs_elaborated"), ("zs_plain", "two_stage_vlm"), ("zs_elaborated", "two_stage_vlm")]
    names = dict(ZERO_SHOT)
    for a, b in pairs:
        pa, pb = R.preds(a, "test"), R.preds(b, "test")
        if pa is None or pb is None:
            rows.append(f"| {names[b]} − {names[a]} | {NA} | {NA} |")
            continue
        imgs = sorted(set(pa) & set(pb))
        g = {k: gt[k] for k in imgs}
        ea = DetectionEval(g, pa, TARGET_CLASSES)
        eb = DetectionEval(g, pb, TARGET_CLASSES)
        d = paired_bootstrap_delta(lambda w: ea.summary(weights=w)["mAP50"], lambda w: eb.summary(weights=w)["mAP50"],
                                   len(imgs), n_boot)
        rows.append(f"| {names[b]} − {names[a]} | {d['delta']:+.3f} [{d['ci_low']:+.3f}, {d['ci_high']:+.3f}] | {d['p_not_better']:.3f} |")
    return "\n".join(rows)


def legacy_table(R):
    m = R.metrics("legacy_r1")
    if not m:
        return NA
    rows = ["| Prompt | 原報告（舊評估器，2026-07） | 這次重跑，舊評估器（跨圖彙總） | 這次重跑，新評估器 all-point mAP@0.5 | 新評估器 COCO mAP@0.5 | 新評估器 mAP@0.5:0.95 |",
            "|---|---|---|---|---|---|"]
    original = {"plain": 0.495, "elaborated": 0.535}  # results/phase2/round1_prompt_pooled_eval/report.md
    for k in ("plain", "elaborated"):
        v = m[k]
        rows.append(f"| {k} | {original[k]:.3f} | {v['legacy_pooled_map50']:.3f} | {v['per_image_all_point_map50']:.3f} | "
                    f"{v['per_image_coco']['mAP50']:.3f} | {v['per_image_coco']['mAP50_95']:.3f} |")
    return "\n".join(rows) + f"\n\n同一批 {m['n_images']} 張影像、同一組預測；只有評估方式不同。"


def attribute_table(R):
    rows = ["| 方法 | " + " | ".join(["頭 <16px", "頭 16–32px", "頭 ≥32px", "沒有頭部標註", "與他人重疊", "未重疊"]) + " |",
            "|---|---|---|---|---|---|---|"]
    keys = [("size", "<16px"), ("size", "16–32px"), ("size", "≥32px"), ("size", "no head box"),
            ("crowded", "crowded"), ("crowded", "isolated")]
    entries = [(rid, label) for rid, label in ZERO_SHOT] + [(run_id(k, None, 0), label + "（seed 0）") for k, label in TRAINED]
    for rid, label in entries:
        m = R.metrics(rid)
        a = _get(m, "test", "recall_by_attribute")
        if not a:
            rows.append(f"| {label} | " + " | ".join([NA] * len(keys)) + " |")
            continue
        cells = []
        for g, k in keys:
            d = a.get(g, {}).get(k)
            cells.append(f"{d['recall']:.2f}（n={d['n']}）" if d and d["recall"] is not None else "—（n=0）")
        rows.append(f"| {label} | " + " | ".join(cells) + " |")
    return "\n".join(rows)


def latency_table(R):
    rows = ["| 方法 | 裝置 | 中位數 ms/張 | p90 ms/張 | 備註 |", "|---|---|---|---|---|"]
    z, t, ts = R.latency("zero_shot"), R.latency("trained"), R.latency("two_stage")
    if z:
        rows.append(f"| a/b. YOLO-World zero-shot | {z['device']} | {z['zero_shot']['median_ms']:.1f} | {z['zero_shot']['p90_ms']:.1f} | batch 1，imgsz {z['imgsz']} |")
    if t:
        for rid, label in (("ft_world_nall_s0", "d. YOLO-World FT"), ("closed_yolo11_nall_s0", "e. YOLO11s")):
            v = t.get(rid)
            if isinstance(v, dict):
                rows.append(f"| {label} | {t['device']} | {v['median_ms']:.1f} | {v['p90_ms']:.1f} | batch 1 |")
    if ts and isinstance(ts.get("two_stage_end_to_end"), dict):
        e, b = ts["two_stage_end_to_end"], ts.get("two_stage_breakdown", {})
        rows.append(f"| c. VLM 兩階段 | {ts['device']} | {e['median_ms']:.1f} | {e['p90_ms']:.1f} | "
                    f"平均每張 {b.get('heads_per_image', float('nan')):.1f} 個頭部送 VLM |")
    if len(rows) == 2:
        rows.append(f"| {NA} | | | | |")
    return "\n".join(rows)


def stats_table(R):
    s = R.meta("stats.json")
    if not s:
        return NA
    rows = ["| split | 影像 | person | hardhat | no-hardhat | 未戴安全帽的人 | 違規單位 | 含違規的影像 | 頭部短邊中位數 |",
            "|---|---|---|---|---|---|---|---|---|"]
    for k in ("train", "val", "test"):
        v = s[k]
        rows.append(f"| {k} | {v['images']} | {v['boxes']['person']} | {v['boxes']['hardhat']} | {v['boxes']['no-hardhat']} | "
                    f"{v['persons_without_helmet']} | {v['violation_units']} | {v['images_with_violation']} | "
                    f"{v['head_short_side_px_percentiles']['p50']:.0f} px |")
    return "\n".join(rows)


# --- figures -----------------------------------------------------------------------
def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=TEXT2, length=0)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def fig_data_efficiency(curves, R, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=200)
    for kind, label in TRAINED:
        pts = [p for p in curves[kind] if p["mAP50"]["mean"] is not None]
        if not pts:
            continue
        x = [p["n"] for p in pts]
        y = np.array([p["mAP50"]["mean"] for p in pts])
        e = np.array([p["mAP50"]["std"] for p in pts])
        ax.plot(x, y, marker="o", color=COLORS[kind], linewidth=2, markersize=6, label=EN[kind])
        ax.fill_between(x, y - e, y + e, color=COLORS[kind], alpha=0.15, linewidth=0)
    for rid, label in ZERO_SHOT:
        m = R.metrics(rid)
        if m:
            v = m["test"]["detection"]["mAP50"]
            ax.axhline(v, color=COLORS[rid], linewidth=1.5, linestyle="--", label=f"{EN[rid]}: {v:.3f}")
    ax.set_xscale("log")
    ax.set_xticks([10, 50, 100, 500, 3500])
    ax.set_xticklabels(["10", "50", "100", "500", "3,500"])
    ax.set_xlabel("Training images (log scale)", color=TEXT2)
    ax.set_ylabel("test mAP@0.5", color=TEXT2)
    _style(ax)
    ax.legend(frameon=False, fontsize=7, loc="lower right", labelcolor=TEXT)
    fig.suptitle("How many labels does it take to beat zero-shot? (mean ± std, 3 seeds)", x=0.02, ha="left",
                 fontsize=10, color=TEXT)
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def fig_threshold(R, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    entries = [(rid, EN[rid], rid) for rid, _ in ZERO_SHOT] + \
              [(run_id(k, None, 0), EN[k] + " (seed 0)", k) for k, _ in TRAINED]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), dpi=200)
    any_data = False
    for rid, label, ck in entries:
        m = R.metrics(rid)
        if not m:
            continue
        any_data = True
        curve = m["test"]["curve_person"]
        thr = [c["threshold"] for c in curve]
        axes[0].plot([c["recall"] for c in curve], [c["precision"] for c in curve], color=COLORS[ck], linewidth=2, label=label)
        at = m["test"]["at_threshold"]["recall90"]["person"]
        axes[0].scatter([at["recall"]], [at["precision"]], color=COLORS[ck], s=50, edgecolor="white", linewidth=2, zorder=3)
        axes[1].plot(thr, [c["recall"] for c in curve], color=COLORS[ck], linewidth=2)
        axes[1].plot(thr, [c["precision"] for c in curve], color=COLORS[ck], linewidth=1.2, linestyle=":")
    if not any_data:
        plt.close(fig)
        return False
    axes[0].set_xlabel("Violation recall (person level)", color=TEXT2)
    axes[0].set_ylabel("Violation precision", color=TEXT2)
    axes[0].set_title("Dots: threshold chosen on val for recall ≥ 0.90", fontsize=8, color=TEXT2)
    axes[1].set_xlabel("Alert threshold", color=TEXT2)
    axes[1].set_ylabel("solid: recall · dotted: precision", color=TEXT2)
    axes[1].axhline(0.9, color=TEXT2, linewidth=0.8, linestyle="--")
    for ax in axes:
        _style(ax)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=8, labelcolor=TEXT, loc="lower center",
               ncol=min(5, len(labels)), bbox_to_anchor=(0.5, -0.01))
    fig.suptitle("Missing a violation costs more than a false alarm: choosing the alert threshold (test)",
                 x=0.02, ha="left", fontsize=10, color=TEXT)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--out", default="results/phase2")
    ap.add_argument("--img", default="docs/img")
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    args = ap.parse_args()
    R = Results(args.results)
    out, img = Path(args.out), Path(args.img)
    out.mkdir(parents=True, exist_ok=True)
    img.mkdir(parents=True, exist_ok=True)

    curves, best_zs, crossing, de_table = data_efficiency(R)
    sections = [
        ("資料集（SHEL5K，決定性切分）", stats_table(R)),
        ("方法比較（test，門檻在 val 上選定為 recall ≥ 0.90）", method_table(R) + "\n\n" + recall_ceiling_note(R)),
        ("另一個操作點：val 上違規 F1 最佳的門檻（test）", best_f1_table(R)),
        ("逐類別 AP@0.5（test）", per_class_table(R)),
        ("zero-shot 方法之間的成對比較", paired_deltas(R, args.n_boot)),
        ("資料效率（test mAP@0.5 與違規 F1，3 個 seed 平均 ± 標準差）", de_table),
        ("違規 recall 依頭部大小與重疊（test，recall-90 門檻）", attribute_table(R)),
        ("推論延遲", latency_table(R)),
        ("舊評估器偏差（Round 1 重跑）", legacy_table(R)),
    ]
    md = ["# Phase 2 結果（由 scripts/aggregate.py 從實驗結果檔產生）", "",
          "所有數字來自結果資料夾裡的 metrics / latency / meta JSON；「未測」表示該設定沒有結果檔。", ""]
    for title, body in sections:
        md += [f"## {title}", "", body, ""]
    if best_zs:
        md += ["## 要標註多少張才贏過最佳 zero-shot？", "",
               f"最佳 zero-shot 方法：`{best_zs[0]}`，test mAP@0.5 = {best_zs[1]:.3f}。"]
        for kind, label in TRAINED:
            c = crossing.get(kind)
            md.append(f"- {label}：" + (f"平均 mAP@0.5 首次超過它的訓練張數為 **{c}**（測試點：10/50/100/500/3,500）。"
                                        if c else "在測試的張數範圍內沒有超過，或尚未測。"))
        md.append("")
    (out / "report.md").write_text("\n".join(md), encoding="utf-8")

    figs = []
    if any(p["mAP50"]["mean"] is not None for k in curves for p in curves[k]):
        fig_data_efficiency(curves, R, img / "phase2_data_efficiency.png")
        figs.append("phase2_data_efficiency.png")
    if fig_threshold(R, img / "phase2_threshold.png"):
        figs.append("phase2_threshold.png")
    summary = {"best_zero_shot": best_zs, "crossing_n": crossing, "figures": figs}
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {out / 'report.md'}; figures: {figs}")


if __name__ == "__main__":
    main()
