"""
BDD100K 惡劣天氣子集 loader。

預期輸入是 BDD100K 官方的 det_20 label JSON 格式：
[
  {
    "name": "img.jpg",
    "attributes": {"weather": "rainy", "timeofday": "night", "scene": "..."},
    "labels": [
      {"category": "car", "box2d": {"x1":.., "y1":.., "x2":.., "y2":..}},
      ...
    ]
  },
  ...
]

依 (weather, timeofday) 將圖片分桶，重現論文 DVLA-AFR「僅用晴天日間資料訓練，
在夜間／雨天／濃霧／黃昏等未見場景評估」的域泛化評估設計。
"""
import json
import random
from collections import defaultdict

# 開放詞彙偵測器要找的類別，直接對齊 BDD100K 原生類別，方便 apples-to-apples 評估
TARGET_CLASSES = [
    "car", "truck", "bus", "person", "rider",
    "bicycle", "motorcycle", "traffic light", "traffic sign",
]

# 對應論文的「已見」參考域：晴天 + 白天
REFERENCE_BUCKET = ("clear", "daytime")

# 對應論文的「未見」評估域：夜間 / 雨天 / 濃霧 / 黃昏
EVAL_BUCKETS = {
    "night": lambda w, t: t == "night",
    "rain": lambda w, t: w == "rainy",
    "fog": lambda w, t: w == "foggy",
    "dusk": lambda w, t: t == "dawn/dusk",
}


def load_labels(label_path):
    with open(label_path, "r", encoding="utf-8") as f:
        return json.load(f)


def bucket_images(records):
    """依天候/時段將圖片分桶。一張圖可能同時符合多個桶（例如又是夜間又下雨），
    分別計入即可，不互斥。"""
    buckets = defaultdict(list)
    for r in records:
        attrs = r.get("attributes", {})
        weather = attrs.get("weather", "undefined")
        tod = attrs.get("timeofday", "undefined")

        if (weather, tod) == REFERENCE_BUCKET:
            buckets["reference_clear_day"].append(r)

        for name, rule in EVAL_BUCKETS.items():
            if rule(weather, tod):
                buckets[name].append(r)

    return buckets


def sample_bucket(records, n, seed, bucket_name):
    """從某個桶抽出最多 n 筆，使用跟 (seed, bucket_name) 綁定的獨立 RNG。
    這保證同一個桶名在同一個 seed 下，不管在哪支腳本、跟哪些其他桶一起被抽樣、
    抽樣呼叫的先後順序為何，結果都完全一樣——避免用單一全域 random.seed() 依序
    抽樣時，某個桶的抽樣結果被「它之前被抽過幾次」這種無關因素影響。"""
    rng = random.Random(f"{seed}-{bucket_name}")
    return rng.sample(records, min(n, len(records)))


def ground_truth_boxes(record, classes=TARGET_CLASSES):
    """取出單張圖片中，屬於關注類別的 (class_name, [x1,y1,x2,y2]) 標註框。"""
    out = []
    for lbl in record.get("labels", []):
        cat = lbl.get("category")
        box = lbl.get("box2d")
        if cat in classes and box:
            out.append((cat, [box["x1"], box["y1"], box["x2"], box["y2"]]))
    return out


def summarize(buckets):
    """快速檢查各桶的圖片數與標註框數。"""
    rows = []
    for name, recs in buckets.items():
        n_images = len(recs)
        n_boxes = sum(len(ground_truth_boxes(r)) for r in recs)
        rows.append((name, n_images, n_boxes))
    return rows
