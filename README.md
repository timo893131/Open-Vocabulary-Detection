# 開放詞彙物件偵測：工地安全帽合規偵測

**一句話**：用文字指定要偵測的東西（YOLO-World + CLIP、Qwen2-VL），和「標註後訓練」的傳統做法，在工地安全帽合規（SHEL5K）上用同一個經 pycocotools 驗證的評估器正面比較，並回答業務問題：沒戴安全帽的人有多少被抓到、要標幾張圖才划算、每張圖要多少毫秒。

> **TL;DR (English)** — On SHEL5K hard-hat compliance, zero-shot open-vocabulary detection (YOLO-World, descriptive prompts, a YOLO-World→Qwen2-VL two-stage) reaches mAP@0.5 ≈ 0.46 but essentially cannot find bare heads (AP ≤ 0.034). Ten labelled images of YOLO-World fine-tuning reach 0.759 ± 0.068 (YOLO11s: 0.503 ± 0.082); with all 3,500 both reach ≈ 0.91. The open-vocabulary pre-training pays off as label efficiency, not zero-shot accuracy. The VLM is not the bottleneck of the two-stage pipeline (AUC 0.962 on the heads it sees); head proposals are (15.6 % of bare heads proposed). A re-run also showed that an earlier "+0.040 from descriptive prompts" came entirely from an evaluator bug that pooled boxes across images.

## 結果亮點

所有 Phase 2 數字來自 Kaggle T4 上實際跑出的結果檔：彙整在 [results/phase2/report.md](results/phase2/report.md) 與 [error_analysis.md](results/phase2/error_analysis.md)，原始 JSON 在 [results/phase2/raw/](results/phase2/raw/)。test 1,000 張；沒有訓練的方法為 bootstrap 95% CI，訓練過的方法為 3 個 seed 的平均 ± 標準差。

| 發現 | 數字 | 出處 |
|---|---|---|
| 零樣本抓不到沒戴安全帽的頭 | `no-hardhat` AP@0.5：類別名稱 0.000、描述式 prompt 0.001、VLM 兩階段 0.034 | [報告〈逐類別 AP〉](results/phase2/report.md) |
| 10 張標註就超過所有零樣本方法 | YOLO-World 微調 10 張：mAP@0.5 0.759 ± 0.068；最佳零樣本 0.460 | [報告〈資料效率〉](results/phase2/report.md) |
| 開放詞彙預訓練的價值在「少標註」 | 10 張：YOLO-World 0.759 vs YOLO11s 0.503；3,500 張：0.910 vs 0.907 | [報告〈資料效率〉](results/phase2/report.md) |
| 可用的告警操作點 | 微調 YOLO-World，val 選出 F1 最佳門檻：違規 P 0.860 ± 0.020、R 0.782 ± 0.016、F1 0.819 ± 0.001 | [報告〈另一個操作點〉](results/phase2/report.md) |
| VLM 兩階段的瓶頸不在 VLM | 有候選框的頭上 VLM AUC 0.962；但只有 15.6% 的沒戴安全帽頭部有候選框 | [error_analysis.md](results/phase2/error_analysis.md) |
| 延遲（T4，batch 1） | YOLO11s 17.7 ms、YOLO-World 19.2 ms、VLM 兩階段 154.8 ms（中位數） | [報告〈推論延遲〉](results/phase2/report.md) |
| 舊評估器的偏差 | Round 1「描述式 prompt +0.040」在正確評估下為 +0.001 | [報告〈舊評估器偏差〉](results/phase2/report.md) |
| Phase 1：fine-tuning（BDD100K night 桶，舊評估器） | mAP@0.5 0.233 → 0.345（**+0.112**） | [results/phase1/finetune/report.md](results/phase1/finetune/report.md) |

履歷上的「mAP@0.5 提升 0.11」對應最後一列：Phase 1 BDD100K **night** 桶 0.233 → 0.345（+0.112）。這個數字是用舊評估器算的（它把不同圖片的框混在一起比對，見〈評估器修正〉），同一輪 dusk +0.030、rain +0.003，fog 只有 3 張訓練圖沒有做 fine-tuning。

## 問題

合規偵測和產線 AOI 的「新瑕疵類別」是同一類問題：類別會變、標註昂貴、**漏報比誤報嚴重**。開放詞彙偵測的賣點是「用文字就能上線」。這個專案要回答的是：

1. 零標註的開放詞彙方法，能不能直接拿來抓沒戴安全帽的人？
2. 不能的話，要標多少張？開放詞彙預訓練在少標註時有沒有比封閉類別模型划算？
3. 換成業務指標（以「沒戴安全帽的人」為單位的 recall / precision）和延遲，結論一樣嗎？

## 方法與結果

同一個 test set（1,000 張）、同一個評估器；門檻一律在 val（500 張）上選，再套到 test。

| 方法 | 訓練標註 | mAP@0.5 | mAP@0.5:0.95 | 違規 F1（val 選定的 F1 最佳門檻） | T4 延遲中位數 |
|---|---|---|---|---|---|
| a. YOLO-World zero-shot（類別名稱） | 0 | 0.457 [0.447, 0.470] | 0.201 [0.195, 0.208] | 0.013 | 19.4 ms |
| b. 類別描述 prompt | 0 | 0.456 [0.445, 0.469] | 0.186 [0.180, 0.193] | 0.063 | 19.4 ms |
| c. VLM 兩階段（YOLO-World `head` → Qwen2-VL-2B） | 0 | 0.460 [0.447, 0.471] | 0.217 [0.210, 0.224] | 0.167 | 154.8 ms |
| d. YOLO-World fine-tuning | 3,500 | 0.910 ± 0.001 | 0.635 ± 0.000 | 0.819 ± 0.001 | 19.2 ms |
| e. YOLO11s（封閉類別） | 3,500 | 0.907 ± 0.001 | 0.625 ± 0.000 | 0.808 ± 0.002 | 17.7 ms |

- 三種零樣本方法的 mAP@0.5 彼此沒有可分辨的差異（成對 bootstrap，所有 Δ 的 95% CI 都跨 0），mAP 主要來自 `person` 類別；真正要抓的 `no-hardhat` 幾乎是 0。
- d 與 e 在全量資料時 mAP@0.5 相差 0.003，差異小於實務意義；YOLO-World 的 mAP@0.5:0.95 高 0.010，延遲多 1.5 ms。

### 要標多少張？

![資料效率曲線](docs/img/phase2_data_efficiency.png)

| 訓練圖 | YOLO-World FT mAP@0.5 | YOLO11s mAP@0.5 | YOLO-World 違規 F1 | YOLO11s 違規 F1 |
|---|---|---|---|---|
| 10 | 0.759 ± 0.068 | 0.503 ± 0.082 | 0.655 ± 0.143 | 0.515 ± 0.122 |
| 50 | 0.819 ± 0.002 | 0.705 ± 0.006 | 0.754 ± 0.019 | 0.715 ± 0.014 |
| 100 | 0.847 ± 0.007 | 0.777 ± 0.006 | 0.779 ± 0.009 | 0.744 ± 0.001 |
| 500 | 0.882 ± 0.007 | 0.866 ± 0.004 | 0.797 ± 0.004 | 0.785 ± 0.003 |
| 3,500 | 0.910 ± 0.001 | 0.907 ± 0.001 | 0.819 ± 0.001 | 0.808 ± 0.002 |

10 張時 seed 間的差異很大（標準差 0.07–0.14），代表「抽到哪 10 張」很重要；50 張起穩定。差距隨資料量縮小，到 3,500 張幾乎消失。

### 門檻：漏報比誤報貴

![門檻與 recall/precision](docs/img/phase2_threshold.png)

原本的設計是在 val 上選出違規 recall ≥ 0.90 的最高門檻。**這個目標在 val 上沒有任何方法達到**：微調模型把門檻降到最低（0.001），test recall 也只到 0.897 ± 0.003，此時 precision 掉到 0.285。報告照實標示「val 未達 0.90」，並另外報告 val 上 F1 最佳的門檻（約 0.44）：違規 recall 0.782、precision 0.860；影像層級告警 recall 0.718、precision 0.935。實務上要更高 recall，得先處理下面的漏報來源，而不是再降門檻。

## 失敗案例

錯誤分析只用標註與預測檔計算（[`scripts/error_analysis.py`](scripts/error_analysis.py)，結果見 [error_analysis.md](results/phase2/error_analysis.md)），門檻為 val 選定的 F1 最佳門檻。資料集影像的授權尚未確認，所以這裡**不放失敗案例的影像**；裁切圖由執行流程產生，只供作者本人檢視。

**漏報**（微調 YOLO-World，seed 0，共 267 個違規沒抓到）：

| 違規的頭部 | 漏掉 / 總數 |
|---|---|
| 沒有頭部標註（人被標成沒戴，但沒有頭部框） | 91 / 95（96%） |
| 頭 < 16 px | 123 / 401（31%） |
| 頭 16–32 px | 45 / 551（8%） |
| 頭 ≥ 32 px | 8 / 190（4%） |

由 AI 助手（Claude）檢視了 30 張漏報裁切圖，作者尚未逐張複核；看到的類型：距離很遠的小頭、頭被畫面邊緣或其他物體切掉只剩身體、從背面或下方拍攝的電線桿上工人；也有幾張看起來像有戴安全帽，可能是標註問題（30 張的定性觀察，沒有量化）。

**誤報**（同一模型，共 165 個）：48% 是同一個已被抓到的違規者身上的第二個告警（指標把它算成誤報；同一人只算一次時 precision 0.855 → 0.919）、39% 落在背景或未標註的人、12% 是戴安全帽的頭被判成沒戴。後者 19 個裡有 12 個帽子的主色被判為灰色（依裁切圖主色自動判定，可能包含白色或銀色帽；沒有整體帽色的基準比例可比較，只作參考；[error_analysis.md〈帽色〉](results/phase2/error_analysis.md)）。

**VLM 兩階段為什麼沒用**：第一階段 zero-shot `head` prompt 只框到 15.6% 的沒戴安全帽頭部（戴安全帽的頭 58.4%）；在有框到的頭上，Qwen2-VL 的 P(沒戴) 區分兩類的 ROC AUC 為 0.962。要改善的是候選框，而不是 VLM。

## 架構

面試準備筆記（設計取捨、可能被問的問題）見 [docs/interview-notes.md](docs/interview-notes.md)。

```mermaid
flowchart LR
    A[SHEL5K VOC 標註] --> B["ovd/data<br/>解析、SHA-1 決定性切分<br/>train 3500 / val 500 / test 1000"]
    B --> C{方法}
    C --> C1["零樣本 YOLO-World<br/>類別名稱 / 描述式 prompt"]
    C --> C2["兩階段<br/>YOLO-World head 候選框 → Qwen2-VL-2B<br/>P(no) 由 yes/no token logits 計算"]
    C --> C3["YOLO-World fine-tuning<br/>YOLO11s 封閉類別<br/>10/50/100/500/3500 張 × 3 seeds"]
    C1 & C2 & C3 --> D["預測 JSON（逐圖）"]
    D --> E["ovd/eval<br/>COCO mAP（對齊 pycocotools）<br/>逐人違規 P/R/F1、bootstrap CI"]
    E --> F["scripts/aggregate.py<br/>scripts/error_analysis.py"]
    F --> G["results/phase2/*.md<br/>docs/img/*.png"]
    subgraph 執行
      H["scripts/kaggle_push.py<br/>4 個 Kaggle T4 batch notebook（A→B,C→D）<br/>job 完成標記、可續跑"]
    end
    H -.-> C
```

## 專案結構

| 路徑 | 內容 |
|---|---|
| `ovd/data/` | SHEL5K VOC 解析（保留逐人的戴／未戴標註）、決定性切分、YOLO 格式匯出 |
| `ovd/eval/` | 對齊 pycocotools 的偵測評估、逐人合規指標、bootstrap、錯誤分析屬性；`legacy_pooled.py` 是舊評估器，只用來量化偏差 |
| `ovd/models/` | YOLO-World / YOLO11 統一介面、Qwen2-VL 頭部裁切分類、兩階段流程 |
| `ovd/config.py`、`ovd/jobs.py`、`ovd/pipeline.py` | 所有實驗設定、41 個 job 的執行計畫（A–D）與實作，可斷點續跑 |
| `scripts/` | `kaggle_push.py`（送 Kaggle）、`run_jobs.py`、`download_shel5k.py`、`aggregate.py`、`error_analysis.py`、`package_results.py` |
| `kaggle/`、`notebooks/` | Kaggle notebook 範本；Colab 執行器（替代方案） |
| `app/` | Gradio demo |
| `results/phase2/` | 報告、錯誤分析與原始結果檔，說明見 [results/phase2/README.md](results/phase2/README.md) |
| `results/phase1/` | Phase 1 歸檔結果（舊評估器） |
| `docs/` | 圖、[面試筆記](docs/interview-notes.md)、每輪的設計文件（`superpowers/`） |
| `legacy/` | Phase 1 與 Round 1 的凍結程式，說明見 [legacy/README.md](legacy/README.md) |
| `tests/` | pytest；CI 不需要 GPU、torch 或資料集 |

## Quick start

```bash
pip install -r requirements-dev.txt
python -m pytest -q tests        # 不需要 GPU、torch 或資料集
```

重現全部實驗（Kaggle，免費 T4；實測 A 19 分、B 134 分、C 166 分、D 10 分，B 與 C 可同時跑）：

```bash
pip install kaggle               # 並設定 Kaggle API token
python scripts/kaggle_push.py --user <kaggle 帳號> --stage a   # 完成後再送 b、c（可同時），最後 d
# 下載各 stage 的 output 合併後：
python scripts/aggregate.py --results <合併後的 ovd_phase2 資料夾> --out results/phase2 --img docs/img
python scripts/error_analysis.py --results <同上> --out results/phase2/error_analysis.md
```

也可以用 Colab：打開 [`notebooks/colab_runner.ipynb`](notebooks/colab_runner.ipynb) 依序執行 Run A–D。

不用 GPU 確認整條流程能跑（合成資料，數字沒有意義）：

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
- 告警門檻預設 0.25 只是示範用，不是調校結果；在 val 上選出的門檻見 [Phase 2 報告](results/phase2/report.md)（微調模型的 F1 最佳門檻約 0.44）。
- demo 不代表評估結果：任何準確度數字只看 Phase 2 的報告。在 Ultralytics 附帶的 `zidane.jpg` 上，零樣本模式找到兩個人，但沒有偵測到任何頭部，所以兩人都顯示為「無法判定」。

## 設計決策

- **自己寫評估器，但用 pycocotools 驗證**：需要逐人合規指標和 bootstrap 的權重介面，pycocotools 做不到；所以自己實作，並在 10 組隨機案例上和 pycocotools 對到 1e-6（[測試](tests/test_detection_eval.py)）。這個驗證也是發現舊評估器 bug 的原因。
- **業務指標以「人」為單位**：mAP 不回答「沒戴安全帽的人有沒有被抓到」。違規單位是標註為沒戴的人，加上不在任何人框內的裸頭；告警是 `no-hardhat` 預測，依分數貪婪配對（[`ovd/eval/compliance.py`](ovd/eval/compliance.py)）。
- **門檻只在 val 上選**：test 只在最後報告一次；recall 目標達不到時照實標示，而不是改用 test 選門檻。
- **固定訓練步數、不做 early stopping**：epoch 數依訓練張數固定（`min(300, max(30, ⌈15000/N⌉))`），val 只拿來選門檻，避免用 val 選模型又用 val 選門檻。
- **巢狀資料子集**：每個 seed 的 10 ⊂ 50 ⊂ 100 ⊂ 500，讓曲線反映資料量而不是「剛好抽到哪幾張」。
- **兩階段的 VLM 輸出用 logits，不用生成文字**：讀 `yes`/`no` 兩個 token 的機率，得到可排序的分數，才能畫 PR 曲線和選門檻。
- **可續跑的 job 計畫**：41 個 job 各自留完成標記，免費 GPU 斷線後重送同一個 stage 會跳過已完成的部分。
- **demo 不把「沒偵測到頭」當成合規**：寧可顯示「無法判定」，也不把偵測器的漏抓顯示成綠燈。

## 評估器修正（2026-12）

Phase 1 與 Round 1 使用的 `evaluate.py` 把同一類別在所有圖片的預測框和標註框彙總成一個清單比對，**沒有圖片 ID**，A 圖的預測可能配到 B 圖座標相近的標註框。新的 [`ovd/eval/detection.py`](ovd/eval/detection.py) 逐圖比對，在 10 組隨機案例上和 pycocotools 的 mAP@0.5 與 mAP@0.5:0.95 一致到 1e-6（[測試](tests/test_detection_eval.py)）。

- 舊數字**不重算、不刪除**，保留原值並標示來源；舊演算法原樣保存在 [`ovd/eval/legacy_pooled.py`](ovd/eval/legacy_pooled.py)。
- 偏差有多大：在 Round 1 的同一批 300 張 SHEL5K 影像、同一組預測上，舊評估器重現原報告的 0.495 / 0.535，新評估器則是 0.475 / 0.476（COCO mAP@0.5）。**Round 1「描述式 prompt +0.040」完全來自評估器**（[報告〈舊評估器偏差〉](results/phase2/report.md)）。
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

## 資料與授權

資料集**不包含在這個 repo**，也不會提交。

- **SHEL5K**：[Mendeley Data](https://data.mendeley.com/datasets/9rcv8mm682/4)，[論文](https://doi.org/10.3390/s22062315)。資料於 2026-07 下載時的紀錄標示為 CC BY 4.0（[下載紀錄](docs/superpowers/plans/ppe-round1-task1-dataset-report.md)）；影像源自 Kaggle 的 Safety Helmet Detection 資料集。授權頁面尚待重新確認，在確認前 README 不放資料集影像。
- **BDD100K**：依 [BDD100K 授權](https://doc.bdd100k.com/license.html) 自行下載；本 repo 不散布任何 BDD100K 影像。

## 限制

- **單一資料集**：只在 SHEL5K（5,000 張）上評估；沒有測其他工地場景或其他 PPE（反光背心等）。
- **標註本身的限制**：95 個違規者沒有頭部框，這類幾乎都抓不到；從檢視的漏報裁切圖看，也有疑似標註錯誤。指標的上限受標註影響。
- **recall ≥ 0.90 的目標沒有達到**：報告的可用操作點是 F1 最佳門檻（recall 約 0.78）。
- **VLM 只試了 Qwen2-VL-2B 與一種問法**；兩階段的候選框只用 zero-shot `head` prompt，沒有試用微調過的頭部偵測器當第一階段。
- **延遲只測 T4、batch 1、imgsz 640**；demo 的 CPU 延遲只是在開發容器上的觀察，不列入結果。
- **Phase 1 與 Round 1 的數字來自有缺陷的舊評估器**，且多為單次執行、小樣本（每桶 80 張，fog 13 張）。
