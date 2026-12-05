# 開放詞彙物件偵測實驗平台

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

- 「fine-tuning 提升 0.11」指的是 BDD100K **night** 桶：0.233 → 0.345（+0.112）。同一輪的 dusk、rain 分別只有 +0.030、+0.003；fog 桶只有 3 張訓練圖，沒有做 fine-tuning。
- zero-shot 基準各桶數字見 [results/report.md](results/report.md)。

用 **YOLO-World**（CLIP 文字編碼器驅動的零樣本開放詞彙偵測器）打造的實驗平台：不用重新訓練固定類別的偵測頭，只要給文字提示（`"car"`, `"hardhat"`, `"traffic light"`…）就能指定要偵測的類別。專案的核心不是單一次訓練，而是**系統性測試哪些方法真的能提升偵測效能**——包括 prompt 工程、VLM 輔助動態提示、傳統影像前處理、輕量 fine-tuning——並且用嚴謹的對照實驗（固定 seed、可重現抽樣、per-class 拆解、獨立複驗）誠實回報每種方法的實際效果，包括負面結果。

## 專案脈絡

專案分兩個階段，每個階段都遵循「設計文件 → 實作計畫 → 開發 → 獨立審查」的流程，每一輪實驗、每一次程式碼異動都有完整記錄（見 `docs/`）。

### Phase 1：自駕場景天候域泛化（BDD100K，已歸檔）

在 BDD100K 自駕資料集上，測試「訓練域（晴天日間）vs 未見天候域（夜間/雨天/濃霧/黃昏）」的域泛化問題，跑了 6 輪對照實驗：

| 輪次 | 測試方法 | 結果 |
|---|---|---|
| 1-2 | 天候描述式 prompt 工程 | 負面——任何 prompt 修飾都輸給純類別名稱 |
| 3 | 傳統 CV 前處理（CLAHE / 去噪 / 去霧） | 負面——每種強化都讓 mAP 變差 |
| 4 | 輕量 fine-tuning（凍結骨幹，只訓練 neck+head） | **正面**——night mAP@0.5 +0.112，效果跟訓練張數幾乎線性相關 |
| 5-6 | VLM（Qwen2-VL）動態生成 per-image prompt | 負面/部分回補——長句子最傷，改短詞後回補大半損傷但仍未打贏基準 |

**結論**：6 輪裡只有動到模型權重的 fine-tuning 是唯一乾淨的正面訊號，而且它的效果被資料量卡住——BDD100K 完整下載後，某些天候類別（如濃霧）在整個資料集裡本來就只有 130 張訓練圖，不是下載不完整的問題，是資料集本身的限制。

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
