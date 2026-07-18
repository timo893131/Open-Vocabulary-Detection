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

print("=== preprocess.py 修復函式測試 ===")
import numpy as np
from preprocess import identity, enhance_low_light, enhance_denoise, enhance_dehaze

# identity：原封不動回傳
sample = np.full((10, 10, 3), 100, dtype=np.uint8)
assert np.array_equal(identity(sample), sample)
print("  identity 原樣回傳符合預期")

# enhance_low_light：合成低對比灰階漸層（模擬低光照片），處理後對比應提升
gradient = np.linspace(40, 60, 50).astype(np.uint8)
dark_img = np.tile(gradient, (50, 1))
dark_img = np.stack([dark_img] * 3, axis=-1)
enhanced = enhance_low_light(dark_img)
assert enhanced.shape == dark_img.shape
assert enhanced.dtype == dark_img.dtype
assert enhanced.std() > dark_img.std(), "CLAHE 應該要提升低對比影像的像素標準差"
print(f"  enhance_low_light 對比提升符合預期（{dark_img.std():.2f} -> {enhanced.std():.2f}）")

# enhance_denoise：固定底色疊加隨機雜訊，處理後局部變異應下降
rng = np.random.default_rng(0)
base = np.full((50, 50, 3), 128, dtype=np.uint8)
noise = rng.integers(-30, 30, size=(50, 50, 3))
noisy_img = np.clip(base.astype(np.int16) + noise, 0, 255).astype(np.uint8)
denoised = enhance_denoise(noisy_img)
assert denoised.shape == noisy_img.shape
assert denoised.dtype == noisy_img.dtype
assert denoised.std() < noisy_img.std(), "雙邊濾波應該要降低雜訊影像的區域變異程度"
print(f"  enhance_denoise 雜訊抑制符合預期（{noisy_img.std():.2f} -> {denoised.std():.2f}）")

# enhance_dehaze：合成偏亮、低對比灰階漸層（模擬霧化影像），處理後對比應提升
gradient2 = np.linspace(150, 180, 50).astype(np.uint8)
hazy_img = np.tile(gradient2, (50, 1))
hazy_img = np.stack([hazy_img] * 3, axis=-1)
dehazed = enhance_dehaze(hazy_img)
assert dehazed.shape == hazy_img.shape
assert dehazed.dtype == hazy_img.dtype
assert dehazed.std() > hazy_img.std(), "去霧處理應該要提升低對比霧化影像的像素標準差"
print(f"  enhance_dehaze 對比提升符合預期（{hazy_img.std():.2f} -> {dehazed.std():.2f}）\n")

print("=== PREPROCESS_RECIPES 對照表測試 ===")
from preprocess import PREPROCESS_RECIPES

assert list(PREPROCESS_RECIPES.keys()) == ["night", "rain", "fog", "dusk"]
assert PREPROCESS_RECIPES["night"] is enhance_low_light
assert PREPROCESS_RECIPES["dusk"] is enhance_low_light
assert PREPROCESS_RECIPES["rain"] is enhance_denoise
assert PREPROCESS_RECIPES["fog"] is enhance_dehaze
print("  PREPROCESS_RECIPES 桶名對照與順序符合預期\n")

print("=== draw_and_save 陣列輸入測試 ===")
import os
from visualize import draw_and_save

fake_img = np.zeros((20, 20, 3), dtype=np.uint8)
fake_dets = [("car", 0.9, [2, 2, 10, 10])]
tmp_out_path = "test_offline_tmp_draw.jpg"
draw_and_save(fake_img, fake_dets, tmp_out_path)
assert os.path.exists(tmp_out_path), "draw_and_save 應該要能直接吃 numpy array 並存檔"
os.remove(tmp_out_path)
print("  draw_and_save 吃 numpy array 輸入符合預期\n")

print("\n=== yolo_format.py 轉換測試 ===")
from yolo_format import to_yolo_label_lines, split_train_val, write_data_yaml

# 基本轉換
rec = {"labels": [{"category": "car", "box2d": {"x1": 100, "y1": 200, "x2": 300, "y2": 400}}]}
lines = to_yolo_label_lines(rec, ["car", "truck"])
assert lines == ["0 0.156250 0.416667 0.156250 0.277778"], lines
print("  基本轉換符合預期")

# 座標裁切（框超出圖片邊界）
rec_clamp = {"labels": [{"category": "car", "box2d": {"x1": 1250, "y1": 100, "x2": 1350, "y2": 200}}]}
lines_clamp = to_yolo_label_lines(rec_clamp, ["car", "truck"])
assert lines_clamp == ["0 0.988281 0.208333 0.023438 0.138889"], lines_clamp
print("  座標裁切（超出圖片邊界）符合預期")

# 不在 target_classes 裡的類別會被排除
rec_filter = {"labels": [
    {"category": "car", "box2d": {"x1": 100, "y1": 200, "x2": 300, "y2": 400}},
    {"category": "train", "box2d": {"x1": 10, "y1": 10, "x2": 20, "y2": 20}},
]}
lines_filter = to_yolo_label_lines(rec_filter, ["car", "truck"])
assert lines_filter == ["0 0.156250 0.416667 0.156250 0.277778"], lines_filter
print("  非目標類別排除符合預期")

# split_train_val 決定性：不管輸入順序為何，結果一致
recs = [{"name": f"img{i}.jpg"} for i in range(20)]
train1, val1 = split_train_val(recs, 0.15, 0, "rain")
train2, val2 = split_train_val(list(reversed(recs)), 0.15, 0, "rain")
assert {r["name"] for r in train1} == {r["name"] for r in train2}
assert {r["name"] for r in val1} == {r["name"] for r in val2}
print("  split_train_val 決定性（不受輸入順序影響）符合預期")

# split_train_val train/val 無重疊
assert {r["name"] for r in train1}.isdisjoint({r["name"] for r in val1})
print("  split_train_val train/val 無重疊符合預期")

# split_train_val 不同 seed 產生不同切分
train3, val3 = split_train_val(recs, 0.15, 1, "rain")
assert {r["name"] for r in val1} != {r["name"] for r in val3}
print("  split_train_val 不同 seed 產生不同切分符合預期")

# write_data_yaml：names 順序與數量正確
import tempfile
from pathlib import Path
with tempfile.TemporaryDirectory() as tmp:
    out = Path(tmp) / "data.yaml"
    write_data_yaml(out, "/fake/root", ["car", "truck", "bus"])
    content = out.read_text(encoding="utf-8")
    assert "0: car" in content and "1: truck" in content and "2: bus" in content
    assert "path: /fake/root" in content
print("  write_data_yaml 內容符合預期")

print("\n=== vlm_prompt.py build_vlm_prompts 測試 ===")
from vlm_prompt import build_vlm_prompts

classes, prompt_map = build_vlm_prompts("a dark rainy night scene", ["car", "person"])
assert classes == ["car, a dark rainy night scene", "person, a dark rainy night scene"], classes
assert prompt_map == {
    "car, a dark rainy night scene": "car",
    "person, a dark rainy night scene": "person",
}, prompt_map
print("  build_vlm_prompts 組合符合預期")

print("\n全部通過：data.py 與 evaluate.py 的邏輯正確無誤。")
print("下一步：在有 GPU/網路的環境（建議 Google Colab）安裝 ultralytics 並換上真實 BDD100K 資料即可出圖出報告。")
