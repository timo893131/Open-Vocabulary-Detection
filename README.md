# 開放詞彙物件偵測實驗平台

用 **YOLO-World**（CLIP 文字編碼器驅動的零樣本開放詞彙偵測器）打造的實驗平台：不用重新訓練固定類別的偵測頭，只要給文字提示（`"car"`, `"hardhat"`, `"traffic light"`…）就能指定要偵測的類別。專案的核心不是單一次訓練，而是**系統性測試哪些方法真的能提升偵測效能**——包括 prompt 工程、VLM 輔助動態提示、傳統影像前處理、輕量 fine-tuning——並且用嚴謹的對照實驗（固定 seed、可重現抽樣、per-class 拆解、獨立複驗）誠實回報每種方法的實際效果，包括負面結果。

**一句話摘要**：在 BDD100K 上做了 4 種方法、6 輪消融實驗。不動模型權重的方法（prompt 工程、VLM 動態 prompt、影像前處理）在所有天候桶都輸給 zero-shot 基準，只有 fine-tuning 是正面結果：夜間場景 mAP@0.5 **0.233 → 0.345（+0.112）**，而且增益隨訓練資料量上升。之後依據這個結論，把專案轉到資料量充足的工地安全帽偵測（SHEL5K），在新任務上 prompt 工程第一次贏過基準：mAP@0.5 **0.495 → 0.535（+0.040）**。

> **TL;DR (English)** — Ablation study of an open-vocabulary detector (YOLO-World) across 4 methods and 6 rounds on BDD100K. Prompt engineering, VLM-generated prompts and image preprocessing all underperformed the zero-shot baseline; only lightweight fine-tuning (frozen backbone, neck + head trained) helped: night-scene mAP@0.5 **0.233 → 0.345 (+0.112)**, with gains growing with training-set size. The project then moved to hard-hat compliance detection (SHEL5K), where descriptive class prompts raised mAP@0.5 **0.495 → 0.535 (+0.040)**.

## 結果一覽

各方法相對於 zero-shot 基準（純類別名稱 prompt）的 mAP@0.5 變化。數字直接取自各輪 `report.md`，點連結可看完整表格。

| 方法 | 資料集 / 評估範圍 | 基準 mAP@0.5 | 套用後 mAP@0.5 | Δ mAP@0.5 | 報告 |
|---|---|---|---|---|---|
| Prompt 工程（天候描述 / CLIP 風格） | BDD100K，night / rain / fog / dusk 四桶 | 0.233–0.315 | 0.069–0.218 | −0.032 ～ −0.173 | [results_prompt_ablation](results_prompt_ablation/report.md) |
| Prompt 工程（類別特徵描述） | SHEL5K，300 張 | 0.495 | 0.535 | **+0.040** | [results_ppe_prompt_ablation](results_ppe_prompt_ablation/report.md) |
| VLM 輔助 prompt（Qwen2-VL，長句 / 短詞） | BDD100K，四桶 | 0.233–0.315 | 0.083–0.212 | −0.038 ～ −0.201 | [results_vlm_prompt_ablation](results_vlm_prompt_ablation/report.md) |
| 影像前處理（CLAHE / 去噪 / 去霧） | BDD100K，四桶 | 0.233–0.315 | 0.205–0.312 | −0.003 ～ −0.028 | [results_preprocess_ablation](results_preprocess_ablation/report.md) |
| **Fine-tuning**（凍結骨幹，訓練 neck+head） | BDD100K，**night** 桶（80 張） | 0.233 | 0.345 | **+0.112** | [results_finetune](results_finetune/report.md) |
| Fine-tuning | BDD100K，dusk / rain 桶（各 80 張） | 0.315 / 0.256 | 0.345 / 0.259 | +0.030 / +0.003 | [results_finetune](results_finetune/report.md) |

- 「fine-tuning 提升 0.11」指的是 BDD100K **night** 桶：0.233 → 0.345（+0.112）。同一輪的 dusk、rain 分別只有 +0.030、+0.003；fog 桶本機只有 3 張訓練圖，沒有做 fine-tuning。
- zero-shot 基準各桶數字見 [results/report.md](results/report.md)。圖表由 [`docs/make_figures.py`](docs/make_figures.py) 直接讀取上述 report 產生，不需要 GPU 或資料集。

![BDD100K 消融總覽](docs/img/ablation_overview.png)

## 重點發現

**1. Fine-tuning 的增益跟訓練資料量同步上升。** 三個桶的本機訓練圖分別是 rain 117、dusk 256、night 639 張，對應的 Δ mAP@0.5 是 +0.003、+0.030、+0.112。只有 3 個資料點、單一 seed，所以只能說趨勢一致，不能當成定量的線性關係；但這正是後來決定換資料集的依據。

<img src="docs/img/finetune_vs_data.png" width="520" alt="Fine-tuning 增益 vs 訓練圖張數">

**2. +0.112 集中在少數類別。** night 桶逐類別看，traffic light AP 0.128 → 0.422（+0.294），car、traffic sign 各 +0.177；truck、rider 幾乎沒變。燈號與標誌在夜間的外觀（發光、反光）和白天差異最大，推測凍結骨幹後，neck+head 主要學到的是這類夜間外觀的特徵融合與框回歸。

<img src="docs/img/finetune_night_per_class.png" width="560" alt="Night 桶逐類別 AP">

**3. 文字端的介入越長越傷。** VLM 生成的長句 prompt 讓 `person` AP 幾乎歸零（night 0.400 → 0.018），改成短關鍵字後回到 0.373；CLIP 風格模板（`"a photo of a {cls} at night"`）也比天候描述更差。推測 YOLO-World 的文字嵌入對類別名稱以外的修飾詞很敏感，額外描述會把文字向量拉離它在訓練時對齊的視覺特徵。

**4. 影像前處理是「小而一致」的負面。** CLAHE / 去噪 / 去霧在四個桶都讓 mAP 下降（−0.003 ～ −0.028），幅度小但方向一致，推測是偵測器在未強化的影像分布上訓練，人眼看起來「更清楚」的強化反而造成分布偏移。

**5. 換到 SHEL5K 後，prompt 工程第一次贏過基準，但瓶頸也更清楚。** 類別特徵描述讓 mAP@0.5 從 0.495 → 0.535（+0.040，4 組 seed 複驗）；逐類別看是 `hardhat` +0.130 帶動，`person` 反而 −0.038，而真正關鍵的 `no-hardhat` 只有 0.017 → 0.046，仍是下一輪要解的問題（[逐類別報告](results_ppe_prompt_ablation/report_per_class.md)）。

## 實驗方法

- **頭對頭比較**：每輪都用同一個 seed 從同一個池子抽同一批評估圖（BDD100K 每桶 80 張，fog 桶只有 13 張；SHEL5K 300 張），只改變一個變因。
- **自製 mAP@0.5 評估器**（[`evaluate.py`](evaluate.py)）：不依賴 pycocotools，all-point interpolation，並輸出逐類別 AP，避免整體平均掩蓋單一類別的崩壞（例如發現 3 的 `person`）。
- **評估門檻與展示門檻分開**：mAP 用 conf=0.001 的完整偵測列表計算，範例圖才用 0.15 篩選。
- **每輪先寫設計文件再實作**：動機、替代方案與限制都記錄在 [`docs/superpowers/`](docs/superpowers/)。
- **離線測試**：[`test_offline.py`](test_offline.py) 覆蓋抽樣決定性、mAP 計算、格式轉換、前處理等純邏輯，不需要 GPU。

## 限制

- BDD100K 本機只下載了約 1.7%（1,160 / 69,863 張訓練圖），各桶訓練圖是部分下載下的子集，不是隨機抽樣。
- Fine-tuning 報告只有單次訓練的結果，評估集每桶 80 張；+0.112 尚未做多 seed 複驗。
- 每個桶各自訓練、各自評估，沒有測跨天候的泛化或退化（例如 night 模型在 rain 上是否變差）。

## 專案脈絡

專案分兩個階段，每個階段都遵循「設計文件 → 實作計畫 → 開發 → 獨立審查」的流程，每一輪實驗、每一次程式碼異動都有完整記錄（見 `docs/`）。

### Phase 1：自駕場景天候域泛化（BDD100K，已歸檔）

在 BDD100K 自駕資料集上，測試「訓練域（晴天日間）vs 未見天候域（夜間/雨天/濃霧/黃昏）」的域泛化問題，跑了 6 輪對照實驗：

| 輪次 | 測試方法 | 結果 |
|---|---|---|
| 1-2 | 天候描述式 prompt 工程 | 負面——任何 prompt 修飾都輸給純類別名稱 |
| 3 | 傳統 CV 前處理（CLAHE / 去噪 / 去霧） | 負面——每種強化都讓 mAP 變差 |
| 4 | 輕量 fine-tuning（凍結骨幹，只訓練 neck+head） | **正面**——night mAP@0.5 +0.112，增益隨訓練張數上升（見上方圖表） |
| 5-6 | VLM（Qwen2-VL）動態生成 per-image prompt | 負面/部分回補——長句子最傷，改短詞後回補大半損傷但仍未打贏基準 |

**結論**：6 輪裡只有動到模型權重的 fine-tuning 是唯一乾淨的正面訊號，而且它的效果被資料量卡住——濃霧桶在本機的部分下載裡只有 3 張訓練圖，而即使完整下載，整個 BDD100K 也只有 130 張濃霧訓練圖——這是資料集本身的限制，不是多下載就能解決的。

### Phase 2：工地安全帽合規偵測（SHEL5K，進行中）

基於 Phase 1 的發現，把專案遷移到一個資料量更充足、天花板更高的任務：偵測工地照片裡的人員是否配戴安全帽（`person` / `hardhat` / `no-hardhat` 三類），資料集換成 **SHEL5K**（5,000 張真實工地照片，75,578 個標註框），拿掉環境天候分桶的評估框架，改成單一整體評估。

| 輪次 | 測試方法 | 結果 |
|---|---|---|
| 1 | zero-shot 基準 vs 「類別特徵描述」式 prompt 工程 | **正面**——mAP@0.5 從 0.495 提升到 0.535（+0.040），這是整個專案第一次 prompt 工程贏過基準，獨立用 4 組不同 seed 複驗確認效果穩定重現 |

**進行中**：VLM 兩階段裁切分類（先偵測候選頭部框，再讓 VLM 逐一判斷是否配戴安全帽）、前處理消融、fine-tuning，依序規劃中。

## 系統架構

```
輸入影像 → [可選：前處理強化] → [可選：VLM 生成/輔助 prompt]
         → OpenVocabDetector（YOLO-World + CLIP 文字編碼器零樣本比對）
         → 自製 mAP@0.5 評估器（逐類別 AP 拆解）
```

| 檔案 | 用途 |
|---|---|
| `model.py` | 包裝 Ultralytics YOLO-World，`set_classes()` 是「開放詞彙」的關鍵機制 |
| `data.py` | 讀取資料集標註、抽樣、取出 ground-truth 框（目前對應 SHEL5K） |
| `evaluate.py` | 不依賴 pycocotools 的 mAP@0.5 計算器，含逐類別 AP 拆解 |
| `preprocess.py` | 傳統 CV 影像強化（CLAHE 對比提升、雙邊濾波去噪、簡化版去霧） |
| `vlm_prompt.py` | 本地 VLM（Qwen2-VL-2B-Instruct）輔助的動態 prompt / 分類邏輯 |
| `visualize.py` | 把偵測框畫到圖上存檔，當作報告的質化範例 |
| `run_prompt_ablation.py` / `run_preprocess_ablation.py` / `run_finetune.py` / `run_vlm_prompt_ablation.py` | 各輪對照實驗的驅動腳本 |
| `docs/make_figures.py` | 讀取 `results_*/report*.md` 畫 README 圖表（matplotlib，ultralytics 已附帶），不跑模型 |
| `test_offline.py` | 不需要 GPU/網路的離線邏輯驗證（分桶/抽樣/評估/格式轉換等純邏輯） |

## 快速開始

```bash
pip install -r requirements.txt
python test_offline.py          # 離線驗證核心邏輯，不需要 GPU
python run_prompt_ablation.py \
  --images data/shel5k/images \
  --labels data/shel5k/annotations \
  --n-samples 300
```

跑完會在 `results_ppe_prompt_ablation/`（或對應輪次的輸出資料夾）產出 `report.md`（整體 mAP 比較表）、`report_per_class.md`（逐類別拆解）與標好框的範例圖。

## 專案文件

每一輪實驗的完整設計動機、架構決策、實作計畫都保留在 `docs/superpowers/`：

- `docs/superpowers/specs/` — 每輪的設計文件（為什麼這樣設計、考慮過哪些替代方案）
- `docs/superpowers/plans/` — 每輪的逐步實作計畫（含測試策略）
- `results_*/` — 各輪實際跑出來的報告與範例圖
