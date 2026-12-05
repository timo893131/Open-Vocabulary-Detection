"""
從 results/phase1/*/report*.md 讀取既有數字，畫 README 用的圖，輸出到 docs/img/。
只讀報告、不跑模型、不需要 GPU 或資料集；圖上每個數字都能在對應 report 找到。

用法：
    python scripts/make_phase1_figures.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "img"

# 參考調色盤（類別色，固定順序）＋文字色
BUCKET_COLORS = {"night": "#257de0", "rain": "#f47230", "fog": "#00b894", "dusk": "#f2a600"}
BUCKETS = ["night", "rain", "fog", "dusk"]
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e5e5e5"

# 每個天候桶在磁碟上的訓練圖張數，出自
# docs/superpowers/specs/2026-07-18-finetune-design.md 的 "Data constraint" 表
TRAIN_IMAGES = {"night": 639, "dusk": 256, "rain": 117}


def read_table(path):
    """把 markdown 表格讀成 list[dict]（欄名 -> 字串）。"""
    rows = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines()
            if ln.strip().startswith("|")]
    header = [c.strip() for c in rows[0].strip("|").split("|")]
    out = []
    for ln in rows[2:]:
        cells = [c.strip() for c in ln.strip("|").split("|")]
        out.append(dict(zip(header, cells)))
    return out


def num(s):
    s = s.replace("−", "-").replace("+", "")
    return None if s in ("–", "-", "") else float(s)


def by_bucket(rows):
    return {r["Bucket"]: r for r in rows}


def style(ax):
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=TEXT_2, length=0)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def fig_ablation_overview():
    """BDD100K 各方法相對 zero-shot 的 Δ mAP@0.5，依天候桶分組。"""
    prompt = by_bucket(read_table(ROOT / "results/phase1/prompt_ablation/report.md"))
    vlm = by_bucket(read_table(ROOT / "results/phase1/vlm_prompt_ablation/report.md"))
    pre = by_bucket(read_table(ROOT / "results/phase1/preprocess_ablation/report.md"))
    ft = by_bucket(read_table(ROOT / "results/phase1/finetune/report.md"))

    methods = [
        ("Prompt: weather-descriptive", prompt, "Delta weather"),
        ("Prompt: CLIP-style", prompt, "Delta clip-style"),
        ("VLM prompt: long sentence", vlm, "Δ long"),
        ("VLM prompt: short keywords", vlm, "Δ short"),
        ("Preprocessing (CLAHE/denoise/dehaze)", pre, "Delta"),
        ("Fine-tuning (neck + head)", ft, "Delta"),
    ]

    fig, ax = plt.subplots(figsize=(9, 5.6), dpi=200)
    bar_h = 0.19
    n = len(methods)
    for i, (label, table, col) in enumerate(methods):
        y0 = n - 1 - i
        for j, b in enumerate(BUCKETS):
            y = y0 + (1.5 - j) * (bar_h + 0.02)
            v = num(table[b][col])
            if v is None:
                ax.text(0.003, y, f"{b}: n/a (3 train imgs)", va="center", ha="left",
                        fontsize=7, color=TEXT_2)
                continue
            ax.barh(y, v, height=bar_h, color=BUCKET_COLORS[b], edgecolor="white", linewidth=1)
            if label.startswith("Fine-tuning") or label.startswith("Preprocessing"):
                ha, dx = ("left", 0.003) if v >= 0 else ("right", -0.003)
                ax.text(v + dx, y, f"{v:+.3f}", va="center", ha=ha, fontsize=7, color=TEXT)
    ax.axvline(0, color=TEXT_2, linewidth=1)
    ax.set_yticks(range(n))
    ax.set_yticklabels([m[0] for m in reversed(methods)], color=TEXT, fontsize=9)
    ax.set_xlabel("Δ mAP@0.5 vs. zero-shot baseline (plain class names)", color=TEXT_2, fontsize=9)
    ax.set_xlim(-0.23, 0.15)
    style(ax)
    handles = [plt.Rectangle((0, 0), 1, 1, color=BUCKET_COLORS[b]) for b in BUCKETS]
    ax.legend(handles, BUCKETS, ncol=4, frameon=False, loc="lower left",
              bbox_to_anchor=(0, 1.0), fontsize=8, labelcolor=TEXT)
    fig.suptitle("BDD100K ablation: only fine-tuning beats the zero-shot baseline",
                 x=0.02, ha="left", fontsize=12, color=TEXT, y=0.99)
    fig.tight_layout()
    fig.savefig(OUT / "ablation_overview.png", facecolor="white")
    plt.close(fig)


def fig_finetune_vs_data():
    """Fine-tuning 增益 vs 該桶訓練圖張數。"""
    ft = by_bucket(read_table(ROOT / "results/phase1/finetune/report.md"))
    pts = sorted(((TRAIN_IMAGES[b], num(ft[b]["Delta"]), b) for b in TRAIN_IMAGES))

    fig, ax = plt.subplots(figsize=(6, 3.8), dpi=200)
    ax.plot([p[0] for p in pts], [p[1] for p in pts], color="#257de0", linewidth=2, zorder=1)
    for x, y, b in pts:
        ax.scatter(x, y, s=60, color="#257de0", edgecolor="white", linewidth=2, zorder=2)
        ax.annotate(f"{b}: {x} imgs, {y:+.3f}", (x, y), textcoords="offset points",
                    xytext=(-8, 10), ha="right" if b == "night" else "left",
                    fontsize=8, color=TEXT)
    ax.set_xlabel("Training images in bucket", color=TEXT_2, fontsize=9)
    ax.set_ylabel("Δ mAP@0.5 after fine-tuning", color=TEXT_2, fontsize=9)
    ax.set_xlim(0, 700)
    ax.set_ylim(-0.01, 0.13)
    style(ax)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.spines["left"].set_visible(True)
    ax.spines["left"].set_color(GRID)
    fig.suptitle("Fine-tuning gain grows with training data", x=0.02, ha="left",
                 fontsize=11, color=TEXT)
    fig.tight_layout()
    fig.savefig(OUT / "finetune_vs_data.png", facecolor="white")
    plt.close(fig)


def fig_finetune_night_per_class():
    """Night 桶逐類別 AP：zero-shot -> fine-tuned（只畫有標註的類別）。"""
    rows = [r for r in read_table(ROOT / "results/phase1/finetune/report_per_class.md")
            if r["Bucket"] == "night" and num(r["AP (zero-shot)"]) is not None]
    rows.sort(key=lambda r: num(r["AP (fine-tuned)"]) - num(r["AP (zero-shot)"]))

    fig, ax = plt.subplots(figsize=(6.4, 3.8), dpi=200)
    for i, r in enumerate(rows):
        a, b = num(r["AP (zero-shot)"]), num(r["AP (fine-tuned)"])
        ax.plot([a, b], [i, i], color=GRID, linewidth=3, zorder=1, solid_capstyle="round")
        ax.scatter(a, i, s=50, color="#9c9c9c", edgecolor="white", linewidth=2, zorder=2)
        ax.scatter(b, i, s=60, color="#257de0", edgecolor="white", linewidth=2, zorder=3)
        ax.text(max(a, b) + 0.02, i, f"{b - a:+.3f}", va="center", fontsize=8, color=TEXT)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r["Class"] for r in rows], color=TEXT, fontsize=9)
    ax.set_xlabel("AP@0.5 (night bucket)", color=TEXT_2, fontsize=9)
    ax.set_xlim(-0.02, 0.8)
    style(ax)
    handles = [plt.Line2D([], [], marker="o", linestyle="", color=c, markersize=7)
               for c in ("#9c9c9c", "#257de0")]
    ax.legend(handles, ["zero-shot", "fine-tuned"], frameon=False, loc="lower right",
              fontsize=8, labelcolor=TEXT)
    fig.suptitle("Night bucket: where the +0.112 comes from", x=0.02, ha="left",
                 fontsize=11, color=TEXT)
    fig.tight_layout()
    fig.savefig(OUT / "finetune_night_per_class.png", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    fig_ablation_overview()
    fig_finetune_vs_data()
    fig_finetune_night_per_class()
    print("已輸出：", *sorted(p.name for p in OUT.glob("*.png")))
