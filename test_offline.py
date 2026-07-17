"""
不需要 GPU / 網路的離線驗證腳本：
用假造的 BDD100K 格式資料，測試 data.py 的分桶邏輯與 evaluate.py 的 mAP 計算
是否正確，確保這兩個模組本身沒有邏輯錯誤（模型推論的部分需要在有 GPU/網路的
環境，例如 Colab，才能實際跑；這裡完全不做模型載入或推論，也不會下載權重）。
注意：因為下面會從 model.py 匯入純函式 translate_class_name、從 visualize.py
匯入 filter_detections_by_conf 來測試，而 model.py 在模組層級 import torch /
ultralytics、visualize.py import cv2，所以執行本腳本仍需要這些套件已安裝
（即使實際上完全不會用到模型或讀寫真的圖片）。
"""
from data import bucket_images, ground_truth_boxes, TARGET_CLASSES, summarize, sample_bucket
from evaluate import mean_average_precision

fake_records = [
    {  # 參考域：晴天白天
        "name": "img_clear_day.jpg",
        "attributes": {"weather": "clear", "timeofday": "daytime"},
        "labels": [{"category": "car", "box2d": {"x1": 10, "y1": 10, "x2": 50, "y2": 50}}],
    },
    {  # 夜間
        "name": "img_night.jpg",
        "attributes": {"weather": "clear", "timeofday": "night"},
        "labels": [{"category": "car", "box2d": {"x1": 20, "y1": 20, "x2": 60, "y2": 60}}],
    },
    {  # 雨天
        "name": "img_rain.jpg",
        "attributes": {"weather": "rainy", "timeofday": "daytime"},
        "labels": [{"category": "person", "box2d": {"x1": 5, "y1": 5, "x2": 25, "y2": 45}}],
    },
    {  # 濃霧
        "name": "img_fog.jpg",
        "attributes": {"weather": "foggy", "timeofday": "daytime"},
        "labels": [{"category": "bus", "box2d": {"x1": 0, "y1": 0, "x2": 100, "y2": 80}}],
    },
    {  # 黃昏
        "name": "img_dusk.jpg",
        "attributes": {"weather": "clear", "timeofday": "dawn/dusk"},
        "labels": [{"category": "truck", "box2d": {"x1": 15, "y1": 15, "x2": 55, "y2": 55}}],
    },
]

buckets = bucket_images(fake_records)
print("=== bucket_images 測試 ===")
for name, n_img, n_box in summarize(buckets):
    print(f"  {name:20s} images={n_img} boxes={n_box}")

assert len(buckets["reference_clear_day"]) == 1
assert len(buckets["night"]) == 1
assert len(buckets["rain"]) == 1
assert len(buckets["fog"]) == 1
assert len(buckets["dusk"]) == 1
print("bucket_images 分桶結果符合預期\n")

print("=== mean_average_precision 測試 ===")
# 模擬「夜間」桶：預測框跟標註框幾乎重疊 -> AP 應該接近 1
gt_box = [20, 20, 60, 60]
pred_perfect = [(0.9, [21, 21, 61, 61])]
m_ap, per_class = mean_average_precision(
    {"car": pred_perfect}, {"car": [gt_box]}, TARGET_CLASSES
)
print(f"  高度重疊預測 -> mAP={m_ap:.3f} (預期接近 1.0)")
assert m_ap > 0.85

# 模擬完全沒偵測到 -> AP 應該是 0
m_ap0, _ = mean_average_precision({"car": []}, {"car": [gt_box]}, TARGET_CLASSES)
print(f"  完全沒有預測 -> mAP={m_ap0:.3f} (預期 0.0)")
assert m_ap0 == 0.0

# 模擬完全不重疊的錯誤預測 -> AP 應該是 0
pred_wrong = [(0.9, [200, 200, 240, 240])]
m_ap_wrong, _ = mean_average_precision({"car": pred_wrong}, {"car": [gt_box]}, TARGET_CLASSES)
print(f"  完全不重疊預測 -> mAP={m_ap_wrong:.3f} (預期 0.0)")
assert m_ap_wrong == 0.0

print("=== sample_bucket 決定性測試 ===")
big_pool = [
    {"name": f"img_{i}.jpg", "attributes": {"weather": "clear", "timeofday": "daytime"}, "labels": []}
    for i in range(20)
]

# 情境一：先抽 "night"，再抽 "rain"（模擬 run_demo.py 依序處理多個桶）
sample_night_first = sample_bucket(big_pool, n=5, seed=0, bucket_name="night")
sample_rain_after_night = sample_bucket(big_pool, n=5, seed=0, bucket_name="rain")

# 情境二：只抽 "rain"（模擬另一支腳本只處理部分桶，不曾先抽過 "night"）
sample_rain_alone = sample_bucket(big_pool, n=5, seed=0, bucket_name="rain")

assert [r["name"] for r in sample_rain_after_night] == [r["name"] for r in sample_rain_alone], \
    "同一個 bucket_name 應該永遠抽到同一批圖，不受其他桶有沒有先被抽樣影響"
print("  同 (seed, bucket_name)，不同呼叫順序 -> 抽樣結果一致，通過")

sample_night_again = sample_bucket(big_pool, n=5, seed=0, bucket_name="night")
assert [r["name"] for r in sample_night_first] == [r["name"] for r in sample_night_again]
print("  同 (seed, bucket_name)，重複呼叫 -> 抽樣結果一致，通過")

different_seed = sample_bucket(big_pool, n=5, seed=1, bucket_name="night")
assert [r["name"] for r in different_seed] != [r["name"] for r in sample_night_first], \
    "不同 seed 應該抽到不同批次"
print("  不同 seed -> 抽樣結果不同，通過\n")

print("=== translate_class_name 測試 ===")
from model import translate_class_name

assert translate_class_name("car", None) == "car"
assert translate_class_name(
    "car at night", {"car at night": "car", "person at night": "person"}
) == "car"
assert translate_class_name("unmapped_label", {"car at night": "car"}) == "unmapped_label"
print("  prompt_map 翻譯與無 prompt_map 情況皆符合預期\n")

print("=== filter_detections_by_conf 測試 ===")
from visualize import filter_detections_by_conf

dets = [
    ("car", 0.5, [0, 0, 10, 10]),
    ("car", 0.14, [0, 0, 10, 10]),
    ("car", 0.15, [0, 0, 10, 10]),
]
filtered = filter_detections_by_conf(dets, min_conf=0.15)
assert len(filtered) == 2, "應保留 confidence >= 0.15 的框（邊界值本身要保留）"
assert all(d[1] >= 0.15 for d in filtered)
print("  信心分數門檻篩選（含邊界）符合預期\n")

print("=== format_ap 測試 ===")
from evaluate import format_ap

assert format_ap(0.5) == "0.500"
assert format_ap(None) == "–"
print("  AP 數值格式化（含 None 情況）符合預期\n")

print("\n全部通過：data.py 與 evaluate.py 的邏輯正確無誤。")
print("下一步：在有 GPU/網路的環境（建議 Google Colab）安裝 ultralytics 並換上真實 BDD100K 資料即可出圖出報告。")
