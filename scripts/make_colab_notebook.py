"""Generate notebooks/colab_runner.ipynb (kept as code so the notebook stays reviewable in diffs).

    python scripts/make_colab_notebook.py
"""
import json
from pathlib import Path

BRANCH = "claude/phase2-s2-experiments"

INTRO = f"""# Phase 2 實驗執行器（Google Colab，免費版 T4）

這本 notebook 跑完 README 裡 Phase 2 的全部實驗，結果存在你的 Google Drive，最後打包成一個 zip 給你下載。

## 你需要提供
- Google 帳號（掛載 Drive，需要約 **3 GB** 空間：資料集快取約 1 GB，訓練權重約 1.5 GB）
- 執行階段選 **GPU（T4）**：選單「執行階段 → 變更執行階段類型 → T4 GPU」
- **不需要**任何 token 或 API key

## 執行順序與預估時間（T4）

| 步驟 | 內容 | 預估 | 每次 session |
|---|---|---|---|
| 0. 設定（第 1–5 格） | 掛載 Drive、安裝套件、下載 SHEL5K | 第一次約 20 分鐘；之後約 3 分鐘 | 每次開新 session 都要跑 |
| Run A | 切分資料、zero-shot 兩種 prompt、Round 1 重跑（新舊評估器）、訓練速度校準、延遲 | 約 45 分鐘 | 1 次 |
| Run B | 全量訓練：YOLO-World FT 與 YOLO11s 各 3 個 seed | 約 3–5 小時 | 2 次 |
| Run C | 資料效率：10 / 50 / 100 / 500 張 × 2 模型 × 3 seed | 約 2–4 小時 | 1–2 次 |
| Run D | VLM 兩階段（Qwen2-VL）、延遲、失敗案例 | 約 1.5 小時 | 1 次 |
| 打包 | 產生 `ovd_results.zip` 並下載 | 2 分鐘 | 最後 1 次 |

B、C 的時間在 Run A 實測訓練速度後會重新估算（看第 6 格的輸出）。合計約 8–10 小時 GPU，**建議分 4–5 天跑**：免費版每天的 GPU 配額有限。

## 斷線怎麼辦
每個 job 完成後會在 Drive 留下完成標記；長的訓練會把 checkpoint 存在 Drive。斷線後：重新連線 → 重跑第 1–5 格 → 重跑同一個 Run 的那一格，會自動跳過已完成的部分並續跑。每一格的時間預算是 170 分鐘，快用完時會停在兩個 job 之間，並告訴你還剩幾個。

## 跑完之後
跑最後一格下載 `ovd_results.zip`，把它傳回給 Claude。zip 不含模型權重和資料集影像，只有指標、標註摘要、部分預測、訓練曲線，以及供錯誤分析用的少量失敗案例裁切圖。
"""

CELLS = [
    ("md", INTRO),
    ("md", "## 1. 設定"),
    ("code", f"""# 這兩個值通常不用改
BRANCH = "{BRANCH}"   # PR 合併後改成 "main"
DRIVE_ROOT = "/content/drive/MyDrive/ovd_phase2"   # 所有結果與 checkpoint 存這裡"""),
    ("code", """from google.colab import drive
drive.mount("/content/drive")
import os
os.makedirs(DRIVE_ROOT, exist_ok=True)"""),
    ("md", "## 2. 取得程式碼並安裝（約 2 分鐘）"),
    ("code", """%cd /content
!test -d Open-Vocabulary-Detection || git clone https://github.com/timo893131/Open-Vocabulary-Detection.git
%cd /content/Open-Vocabulary-Detection
!git fetch -q origin && git checkout -q $BRANCH && git pull -q origin $BRANCH && git log --oneline -1
!pip install -q -r requirements-colab.txt"""),
    ("code", """!nvidia-smi --query-gpu=name,memory.total --format=csv
import torch
assert torch.cuda.is_available(), "沒有 GPU：請到「執行階段 → 變更執行階段類型」選 T4 GPU"
print(torch.__version__, torch.cuda.get_device_name(0))"""),
    ("md", "## 3. 資料：SHEL5K（第一次約 15 分鐘，之後從 Drive 快取解壓約 1 分鐘）"),
    ("code", """import os, subprocess
DATA = "/content/data/shel5k"
CACHE = f"{DRIVE_ROOT}/data_cache/shel5k.tar"
if not os.path.exists(f"{DATA}/images"):
    if os.path.exists(CACHE):
        os.makedirs("/content/data", exist_ok=True)
        subprocess.run(["tar", "-xf", CACHE, "-C", "/content/data"], check=True)
    else:
        subprocess.run(["python", "scripts/download_shel5k.py", "--out", DATA], check=True)
        os.makedirs(os.path.dirname(CACHE), exist_ok=True)
        subprocess.run(["tar", "-cf", CACHE, "-C", "/content/data", "shel5k"], check=True)
print(len(os.listdir(f"{DATA}/images")), "images,", len(os.listdir(f"{DATA}/annotations")), "annotations")"""),
    ("md", "## 4. 目前進度與預估（隨時可以跑）"),
    ("code", """!python scripts/run_jobs.py --root $DRIVE_ROOT --list"""),
    ("md", "## Run A（約 45 分鐘）"),
    ("code", """!python scripts/run_jobs.py --group A --root $DRIVE_ROOT --data $DATA --budget-min 170"""),
    ("md", "## Run B：全量訓練（約 3–5 小時，分 2 次 session；同一格重跑即可續跑）"),
    ("code", """!python scripts/run_jobs.py --group B --root $DRIVE_ROOT --data $DATA --budget-min 170"""),
    ("md", "## Run C：資料效率曲線（約 2–4 小時，分 1–2 次 session）"),
    ("code", """!python scripts/run_jobs.py --group C --root $DRIVE_ROOT --data $DATA --budget-min 170"""),
    ("md", """## Run D：VLM 兩階段（約 1.5 小時）
第一個 job（`vlm_smoke`）會先用 16 個真實頭部裁切測試 Qwen2-VL，結果在 `meta/vlm_smoke.json`：戴安全帽的平均 P(no) 應明顯低於沒戴的。若兩者差不多，代表 VLM 判斷不可靠，後面的兩階段結果也會照實反映這點（不會因此停下）。"""),
    ("code", """!python scripts/run_jobs.py --group D --root $DRIVE_ROOT --data $DATA --budget-min 170
!cat $DRIVE_ROOT/meta/vlm_smoke.json | head -c 600"""),
    ("md", "## 打包並下載結果（全部 Run 完成後；中途也可以先打包一次）"),
    ("code", """!python scripts/run_jobs.py --root $DRIVE_ROOT --list | head -5
!python scripts/package_results.py --root $DRIVE_ROOT --out /content/ovd_results.zip
from google.colab import files
files.download("/content/ovd_results.zip")"""),
]


def cell(kind, src):
    lines = src.splitlines(keepends=True)
    if kind == "md":
        return {"cell_type": "markdown", "metadata": {}, "source": lines}
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": lines}


def main():
    nb = {"cells": [cell(k, s) for k, s in CELLS],
          "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
                       "kernelspec": {"display_name": "Python 3", "name": "python3"},
                       "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 0}
    out = Path(__file__).resolve().parent.parent / "notebooks" / "colab_runner.ipynb"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
