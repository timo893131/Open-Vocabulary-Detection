# 開放詞彙物件偵測：工地安全帽合規偵測

**用文字指定要偵測的東西，不重新標註也能上線嗎？要標多少張才划算？** 這個專案用 YOLO-World（CLIP 文字編碼器）、Qwen2-VL 與自己實作的 COCO 評估器，在工地安全帽合規偵測（SHEL5K）上比較「零標註的開放詞彙方法」和「標註後訓練的傳統做法」，並用業務指標回答：沒戴安全帽的人，有多少被抓到？

> **狀態**：Phase 2 的評估工具、實驗腳本與 Colab 執行流程已完成，並在合成資料上端到端測試過；實驗本身尚未在 GPU 上執行。下面 Phase 2 的結果欄位在實際跑完前一律標示「未測」。

> **TL;DR (English)** — Open-vocabulary detection (YOLO-World + CLIP, Qwen2-VL) for hard-hat compliance on SHEL5K, compared against fine-tuning and a closed-set YOLO under one COCO-checked evaluator, with person-level violation recall and a data-efficiency curve. Phase 1 (archived) was a 6-round ablation on BDD100K weather domains where only fine-tuning helped (night mAP@0.5 0.233 → 0.345, +0.112, computed with an evaluator later found to pool boxes across images; see below).

## 結果亮點

| 項目 | 數字 | 出處 |
|---|---|---|
| Phase 1：fine-tuning（night 桶） | mAP@0.5 0.233 → 0.345（**+0.112**） | [results/phase1/finetune/report.md](results/phase1/finetune/report.md) |
| Phase 1：prompt 工程、VLM prompt、前處理 | 四個天候桶全部低於 zero-shot 基準 | [results/phase1/](results/phase1/) |
| Phase 2 Round 1：類別描述 prompt（SHEL5K，300 張） | mAP@0.5 0.495 → 0.535（+0.040），單次執行 | [results/phase2/round1_prompt_pooled_eval/report.md](results/phase2/round1_prompt_pooled_eval/report.md) |
| Phase 2：五種方法比較、資料效率曲線、違規 recall | 未測 | — |

**以上三列數字都來自舊評估器**，它把不同圖片的框混在一起比對（見下方〈評估器修正〉）。履歷上的「mAP@0.5 提升 0.11」對應第一列：BDD100K **night** 桶 0.233 → 0.345（+0.112）；同一輪 dusk +0.030、rain +0.003，fog 只有 3 張訓練圖沒有做 fine-tuning。

## 評估器修正（2026-12）

Phase 1 與 Round 1 使用的 `evaluate.py` 把同一類別在所有圖片的預測框和標註框彙總成一個清單比對，**沒有圖片 ID**，A 圖的預測可能配到 B 圖座標相近的標註框。新的 [`ovd/eval/detection.py`](ovd/eval/detection.py) 逐圖比對，在 10 組隨機案例上和 pycocotools 的 mAP@0.5 與 mAP@0.5:0.95 一致到 1e-6（[測試](tests/test_detection_eval.py)）。

- 舊數字**不重算、不刪除**，保留原值並標示來源；舊演算法原樣保存在 [`ovd/eval/legacy_pooled.py`](ovd/eval/legacy_pooled.py)。
- 偏差有多大：Phase 2 會在同一批 SHEL5K 預測上同時跑新舊評估器，結果寫在這裡。目前未測。
- Phase 1 的相對比較（同一評估器下的差值）方向仍有參考價值，但絕對數值可能偏高。

## Phase 1（已歸檔）：負面結果也是發現

Phase 1 延續作者碩士論文 DVLA-AFR 的「單一來源域泛化」評估設定（以晴天日間為訓練域，在夜間、雨天、濃霧、黃昏評估），用來測試開放詞彙偵測器在同一設定下能不能靠 prompt、前處理或 VLM 補救。碩論的方法本身不在這個 repo；**這個作品的主軸是 Phase 2**。

![BDD100K 消融總覽](docs/img/ablation_overview.png)

| 方法 | Δ mAP@0.5（四個天候桶） | 報告 |
|---|---|---|
| Prompt 工程（天候描述 / CLIP 風格） | −0.032 ～ −0.173 | [prompt_ablation](results/phase1/prompt_ablation/report.md) |
| VLM 輔助 prompt（Qwen2-VL，長句 / 短詞） | −0.038 ～ −0.201 | [vlm_prompt_ablation](results/phase1/vlm_prompt_ablation/report.md) |
| 影像前處理（CLAHE / 去噪 / 去霧） | −0.003 ～ −0.028 | [preprocess_ablation](results/phase1/preprocess_ablation/report.md) |
| Fine-tuning（凍結骨幹，訓練 neck+head） | night +0.112、dusk +0.030、rain +0.003、fog 未做 | [finetune](results/phase1/finetune/report.md) |

學到的三件事，也是轉到 Phase 2 的理由：

1. **只有動到權重的方法有效，而且增益跟訓練資料量一起上升**：rain 117 張 +0.003、dusk 256 張 +0.030、night 639 張 +0.112（只有 3 個點、單次訓練，只能說趨勢一致）。
2. **文字端的修飾越長越傷**：VLM 長句 prompt 讓 night 的 `person` AP 從 0.400 掉到 0.018（[逐類別](results/phase1/vlm_prompt_ablation/report_per_class.md)）。
3. **資料本身是天花板**：本機只下載了約 1.7% 的 BDD100K；即使完整下載，濃霧訓練圖全資料集也只有 130 張（本機只有 3 張）。

<details><summary>Phase 1 細節圖</summary>

<img src="docs/img/finetune_vs_data.png" width="520" alt="Fine-tuning 增益 vs 訓練圖張數">
<img src="docs/img/finetune_night_per_class.png" width="560" alt="Night 桶逐類別 AP">

圖由 [`scripts/make_phase1_figures.py`](scripts/make_phase1_figures.py) 直接讀取 `results/phase1/*/report*.md` 產生。
</details>

## Phase 2：工地安全帽合規偵測（SHEL5K）

**為什麼是這個問題**：合規偵測和產線 AOI 的「新瑕疵類別」是同一類問題：類別會變、標註昂貴、漏報比誤報嚴重。開放詞彙偵測讓你先用文字上線，再決定要不要花錢標註。

預計比較（同一個 test set、同一個評估器）：

| 方法 | 需要標註 | mAP@0.5 | mAP@0.5:0.95 | 違規 recall |
|---|---|---|---|---|
| a. YOLO-World zero-shot（純類別名稱） | 0 張 | 未測 | 未測 | 未測 |
| b. 類別描述 prompt | 0 張 | 未測 | 未測 | 未測 |
| c. VLM 兩階段（偵測頭部 → Qwen2-VL 判斷） | 0 張 | 未測 | 未測 | 未測 |
| d. YOLO-World fine-tuning | 10 ～ 3,500 張 | 未測 | 未測 | 未測 |
| e. YOLO11（封閉類別） | 10 ～ 3,500 張 | 未測 | 未測 | 未測 |

評估設計（已實作）：

- **切分**：以檔名的 SHA-1 決定性切成 train 3,500 / val 500 / test 1,000（[`ovd/data/splits.py`](ovd/data/splits.py)）。val 只用來選門檻；test 只在最後報告。資料效率子集為巢狀（10 ⊂ 50 ⊂ 100 ⊂ 500）。
- **偵測指標**：mAP@0.5、mAP@0.5:0.95，COCO 101 點插值，逐圖比對。
- **業務指標**（[`ovd/eval/compliance.py`](ovd/eval/compliance.py)）：以「沒戴安全帽的人」為單位的 precision / recall / F1，以及影像層級告警；在 val 上選出 recall ≥ 0.90 的門檻再套到 test。
- **不確定性**：沒有訓練的方法用 test 影像 bootstrap（1,000 次）95% 信賴區間；訓練過的方法報 3 個 seed 平均 ± 標準差（[`ovd/eval/bootstrap.py`](ovd/eval/bootstrap.py)）。

## 專案結構

| 路徑 | 內容 |
|---|---|
| `ovd/data/` | SHEL5K VOC 解析（保留人層級的戴／未戴標註）、決定性切分、YOLO 格式匯出 |
| `ovd/eval/` | COCO 對齊的偵測評估、合規指標、bootstrap、錯誤分析屬性；`legacy_pooled.py` 為舊評估器（僅用於量化偏差） |
| `ovd/models/` | YOLO-World / YOLO11 統一介面、Qwen2-VL 頭部裁切分類、兩階段流程 |
| `ovd/config.py`、`ovd/jobs.py`、`ovd/pipeline.py` | 所有實驗設定集中一處；41 個 job 的執行計畫（A–D 四組）與實作，可斷點續跑 |
| `scripts/` | `run_jobs.py`（依時間預算執行）、`download_shel5k.py`、`package_results.py`、`aggregate.py`（結果 → 報告與圖） |
| `app/app.py`、`ovd/demo_logic.py` | Gradio demo：逐人安全帽判定、任意文字類別偵測 |
| `notebooks/colab_runner.ipynb` | Colab 免費版 T4 的執行器（由 `scripts/make_colab_notebook.py` 產生） |
| `tests/` | pytest，CI 不需要 GPU、torch 或資料集 |
| `legacy/` | Phase 1 與 Round 1 的凍結程式碼，說明見 [legacy/README.md](legacy/README.md) |
| `results/` | 各輪報告；`phase1/` 為歸檔結果 |
| `docs/superpowers/` | 每輪的設計文件與實作計畫 |

## Quick start

```bash
pip install -r requirements-dev.txt
python -m pytest -q tests        # 不需要 GPU、torch 或資料集
```

完整實驗：在 Colab 打開 [`notebooks/colab_runner.ipynb`](notebooks/colab_runner.ipynb)，依序執行 Run A–D（共約 8–10 小時 T4，可分多天、斷線續跑），最後下載 `ovd_results.zip`，再用 `python scripts/aggregate.py --results <解壓後資料夾>` 產生報告與圖。

不用 GPU 也能確認整條流程能跑（合成資料，數字沒有意義）：

```bash
pip install -r requirements.txt   # 另外安裝適合你環境的 torch
python -c "import sys; sys.path.insert(0, 'tests'); from synthetic import make_dataset; make_dataset('/tmp/syn')"
OVD_SMOKE=1 python scripts/run_jobs.py --root /tmp/syn_out --data /tmp/syn --work /tmp/syn_work --group A
```

## Demo（Gradio）

```bash
pip install -r requirements.txt   # 另外安裝適合你環境的 torch（CPU 版即可）
python app/app.py                 # http://127.0.0.1:7860
OVD_FT_WEIGHTS=/path/to/last.pt python app/app.py   # 另外提供微調模型（權重不在 repo）
```

- **安全帽合規**分頁：上傳照片，每個人框成紅（沒戴）、綠（有戴）或黃（沒偵測到頭部，無法判定）。沒偵測到頭部不算合規，避免把偵測器的漏抓顯示成通過。人與頭的對應規則和合規指標相同：頭框中心落在哪個人框內。
- **開放詞彙**分頁：輸入任意以逗號分隔的英文類別，YOLO-World 直接偵測，不需要訓練。
- 零樣本模式可在 CPU 跑。VLM 兩階段模式需要 GPU，在 CPU 上只會顯示提示訊息。
- 告警門檻預設 0.25 只是示範用，不是調校結果；在 val 上選出的門檻見 Phase 2 報告。
- demo 不代表評估結果：任何準確度數字只看 Phase 2 的報告。在 Ultralytics 附帶的 `zidane.jpg` 上，零樣本模式找到兩個人，但沒有偵測到任何頭部，所以兩人都顯示為「無法判定」。

## 資料與授權

資料集**不包含在這個 repo**，也不會提交。

- **SHEL5K**：[Mendeley Data](https://data.mendeley.com/datasets/9rcv8mm682/4)，[論文](https://doi.org/10.3390/s22062315)。資料於 2026-07 下載時的紀錄標示為 CC BY 4.0（[下載紀錄](docs/superpowers/plans/ppe-round1-task1-dataset-report.md)）；影像源自 Kaggle 的 Safety Helmet Detection 資料集。授權頁面尚待重新確認，在確認前 README 不放資料集影像。
- **BDD100K**：依 [BDD100K 授權](https://doc.bdd100k.com/license.html) 自行下載；本 repo 不散布任何 BDD100K 影像。

## 限制（目前）

- Phase 1 與 Round 1 的數字來自有缺陷的舊評估器，且多為單次執行、小樣本（每桶 80 張，fog 13 張）。
- Phase 2 的方法比較尚未執行。
