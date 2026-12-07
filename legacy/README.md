# legacy/：凍結的舊版程式

這裡的程式**只為了可追溯而保留，不再維護**。新的程式碼在 `ovd/`、`scripts/`、`app/`。

| 資料夾 | 內容 | 來源 commit | 產出的結果 |
|---|---|---|---|
| `phase1/` | BDD100K 天候域泛化 6 輪消融的全部腳本（含當時的 `data.py`、`evaluate.py`、`test_offline.py`、demo notebook） | `6338c8c`（SHEL5K 轉向前最後一個 commit），逐檔原樣複製 | `results/phase1/` |
| `phase2_round1/` | SHEL5K Round 1（plain vs elaborated prompt）的腳本 | `08ce095` | `results/phase2/round1_prompt_pooled_eval/` |

## 重要：這些結果用的是有缺陷的評估器

兩個資料夾裡的 `evaluate.py` 會把同一類別在**所有圖片**的預測框與標註框彙總成一個清單再比對，沒有圖片 ID。因此 A 圖的預測框可以配到 B 圖座標相近的標註框而被算成真陽性。修正後的評估器在 `ovd/eval/detection.py`（逐圖比對，和 pycocotools 對齊測試），舊演算法原樣保留在 `ovd/eval/legacy_pooled.py`，用來量化偏差。

**實測偏差**（Round 1 的同一批 300 張 SHEL5K 影像、同一組預測，只換評估器）：舊評估器重現原報告的 plain 0.495 / elaborated 0.535（+0.040）；正確的逐圖評估為 0.475 / 0.476（+0.001），見 [results/phase2/report.md〈舊評估器偏差〉](../results/phase2/report.md)。Phase 1 的數字沒有重算。

## 如何重現

```bash
git checkout 6338c8c   # Phase 1；需要自行取得 BDD100K（授權見 README）
git checkout 08ce095   # Phase 2 Round 1；需要 SHEL5K
```

在目前的 HEAD 上，這些腳本依賴的 `data.py` / `model.py` 等檔案已複製到同一個資料夾內，從該資料夾執行即可 import；但資料路徑與當時相同，需自行準備資料。
