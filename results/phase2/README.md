# Phase 2 結果檔

| 檔案 | 內容 | 怎麼產生 |
|---|---|---|
| [report.md](report.md) | 方法比較、資料效率、門檻、延遲、舊評估器偏差 | `python scripts/aggregate.py --results <合併的 ovd_phase2> --out results/phase2 --img docs/img` |
| [error_analysis.md](error_analysis.md) | 漏報、誤報分類，以及兩階段方法的逐段診斷 | `python scripts/error_analysis.py --results <同上> --out results/phase2/error_analysis.md` |
| [summary.json](summary.json) | 給 README 用的摘要（最佳零樣本方法、資料效率交叉點） | 同 `aggregate.py` |
| [raw/](raw/) | 兩份報告讀取的原始檔 | 4 個 Kaggle T4 stage 的輸出（commit `8e80e48`） |
| [round1_prompt_pooled_eval/](round1_prompt_pooled_eval/) | 2026-07 Round 1 的原始報告（舊評估器，已被取代） | `legacy/phase2_round1/` |

`raw/` 的結構：

- `metrics/<run>.json`：每個方法或訓練 run 的 val/test 指標、門檻、曲線、bootstrap CI。
  - run 名稱：`zs_plain`、`zs_elaborated`、`two_stage_vlm`、`legacy_r1`、`ft_world_n{10,50,100,500,all}_s{0,1,2}`、`closed_yolo11_n…_s…`。
- `latency/*.json`：T4、batch 1 的延遲。
- `meta/`：
  - `split.json`：切分的檔名清單；
  - `stats.json`：資料統計；
  - `calibration.json`：每步訓練秒數；
  - `vlm_smoke.json`：VLM 在 16 個真實頭部上的快速檢查。
- `runs/<run>/`：Ultralytics 的 `results.csv`（訓練曲線）與 `args.yaml`（訓練設定）。
- `done/<job>.json`：每個 job 的執行時間與摘要。
- `failures/ft_world_nall_s0/cases.json.gz`：微調 YOLO-World（seed 0）的失敗案例清單（影像檔名、框、分數、頭部大小、亮度、告警下的安全帽主色；不含影像），`error_analysis.py` 的帽色統計讀這個檔。

不包含：資料集影像、標註轉檔（`gt_*.json`）、其他方法的逐框預測、失敗案例裁切圖、模型權重。重現時需要自行下載 SHEL5K，見主 README〈資料與授權〉。
