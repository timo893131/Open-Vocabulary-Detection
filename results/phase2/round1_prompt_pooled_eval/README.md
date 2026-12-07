# Round 1（已被取代）

這個資料夾的 `report.md`、`report_per_class.md` 是 2026-07 的原始輸出，**原樣保留、不修改**。

這些數字用的是舊評估器：它把所有圖片的框混在一起比對（見 [legacy/README.md](../../../legacy/README.md)）。在同一批 300 張影像、同一組預測上重跑：

| Prompt | 原報告（舊評估器） | 正確的逐圖評估（COCO mAP@0.5） |
|---|---|---|
| plain | 0.495 | 0.475 |
| elaborated | 0.535 | 0.476 |

所以原報告的「+0.040」來自評估器，不是 prompt。重跑的出處是 [../report.md〈舊評估器偏差〉](../report.md)，原始檔在 [../raw/metrics/legacy_r1.json](../raw/metrics/legacy_r1.json)。
