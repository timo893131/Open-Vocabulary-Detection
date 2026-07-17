# 開放詞彙物件偵測 Demo — 惡劣天氣自駕場景

延續碩士論文 **DVLA-AFR**（惡劣天氣下的單一來源域泛化物件偵測）的評估設計，
把偵測器換成**開放詞彙（open-vocabulary）**的 **YOLO-World**：不用重新訓練固定
類別的偵測頭，只要給文字提示（"car", "pedestrian", "traffic light"…）就能指定
要偵測的類別，這正是目前 ADAS／自駕相關職缺很常問的關鍵詞。

## 為什麼選這個資料集：BDD100K

原本論文用的資料集已經清掉了，這裡改用 **BDD100K 10K 子集**，原因：

1. **原生就有 weather / timeofday 標籤**（clear／rainy／foggy／snowy…、
   daytime／night／dawn-dusk…），可以直接拿來重現論文「訓練域（晴天日間）
   vs 未見天候域（夜間/雨天/濃霧/黃昏）」的分桶評估邏輯，不用自己重新標註。
2. **業界／學界都認識這個資料集**，履歷上寫「BDD100K」比自製小資料集更有辨識度，
   域泛化相關論文也常拿它當 benchmark，跟你論文的敘事完全接得上。
3. 10K 子集（而非完整 100K）大小可控，免費註冊後就能下載，適合快速做出成果。

下載連結（需要免費註冊）：<https://doc.bdd100k.com/download.html>
下載 `10K images` + 對應的 `det_20 labels`（json 檔）即可，不需要完整 100K。

> 備註：目前這個 sandbox 環境本身連不到 HuggingFace / Kaggle，也裝不動
> PyTorch（單次操作有 45 秒限制，模型套件太大會下載不完），所以模型推論
> 的部分沒辦法在這裡直接跑給你看。程式碼本身的邏輯（分桶、mAP 計算）已經
> 用假資料驗證過沒有 bug，实际推論請在 **Google Colab**（免費 GPU、網路暢通）
> 或你自己的機器上執行，`open_vocab_detection_demo.ipynb` 已經把所有步驟包好了。

## 檔案說明

| 檔案 | 用途 |
|---|---|
| `data.py` | 讀取 BDD100K label json，依 weather/timeofday 分桶，取出各桶的 ground-truth 框 |
| `model.py` | 包裝 Ultralytics YOLO-World，`set_classes()` 就是「開放詞彙」的關鍵 |
| `evaluate.py` | 不依賴 pycocotools 的 mAP@0.5 計算器 |
| `visualize.py` | 把偵測框畫到圖上存檔，當作報告的質化範例 |
| `run_demo.py` | 主程式：跑推論、算每個天候桶的 mAP、輸出 `report.md` 與範例圖 |
| `test_offline.py` | 用假資料驗證 `data.py` / `evaluate.py` 邏輯是否正確（不需要 GPU） |
| `open_vocab_detection_demo.ipynb` | 可直接在 Google Colab 打開執行的完整版本 |

## 快速開始（Google Colab，推薦）

1. 到 <https://doc.bdd100k.com/download.html> 免費註冊並下載 `10K images` + `det_20 labels`（val split 即可）
2. 打開 `open_vocab_detection_demo.ipynb`，選 **Runtime → Change runtime type → GPU**
3. 依 notebook 裡的步驟：安裝套件 → 寫入程式碼 → 跑離線驗證 → 掛載資料集 → 執行 demo
4. 跑完會得到 `results/report.md`（各天候桶的 mAP@0.5 表格）與幾張標好框的範例圖

## 本機執行

```bash
pip install -r requirements.txt
python run_demo.py \
  --images /path/to/bdd100k/images/10k/val \
  --labels /path/to/bdd100k_labels_images_val.json \
  --n-per-bucket 30 \
  --out results
```

## 跑完之後怎麼寫進履歷

把 `results/report.md` 的數字填進履歷「專案經驗」，例如：

> 以 YOLO-World 建立零樣本開放詞彙物件偵測 pipeline，在 BDD100K 惡劣天氣子集上
> 依天候/時段分桶評估，量化夜間、雨天、濃霧、黃昏等未見天候下的 mAP@0.5 表現，
> 呼應碩士論文之域泛化評估設計。

有實際數字最有說服力，建議至少完整跑一次、把真實數字放上履歷，再跟我說一聲，
我可以幫你把履歷跟自傳的專案段落一起更新成最終版本。
