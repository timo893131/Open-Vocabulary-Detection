"""
BDD100K JSON 標註格式 -> YOLO 訓練格式的轉換工具。純邏輯，不碰模型/GPU，可離線測試。
"""
import random

IMG_W, IMG_H = 1280, 720  # BDD100K 全部圖片固定尺寸，已用實際圖片驗證過


def to_yolo_label_lines(record, target_classes, img_w=IMG_W, img_h=IMG_H):
    """把一筆 BDD100K record 的 box2d 標註轉成 YOLO 格式文字行列表
    （"class_id cx cy w h"，皆正規化到 0-1，class_id 是 target_classes 的索引）。
    只保留 category 在 target_classes 裡的標註框；座標會裁切到圖片範圍內，
    避免少數超出邊界的標註讓 ultralytics 的訓練資料檢查報錯。"""
    lines = []
    for lbl in record.get("labels", []):
        cat = lbl.get("category")
        box = lbl.get("box2d")
        if cat not in target_classes or not box:
            continue
        cid = target_classes.index(cat)
        x1 = max(0.0, min(box["x1"], img_w))
        x2 = max(0.0, min(box["x2"], img_w))
        y1 = max(0.0, min(box["y1"], img_h))
        y2 = max(0.0, min(box["y2"], img_h))
        cx = (x1 + x2) / 2 / img_w
        cy = (y1 + y2) / 2 / img_h
        w = (x2 - x1) / img_w
        h = (y2 - y1) / img_h
        lines.append(f"{cid} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
    return lines


def split_train_val(records, val_fraction, seed, bucket_name):
    """依 (seed, bucket_name) 決定性地把 records 切成 (train, val)。
    先依 name 排序成固定順序，才對這個固定順序做 shuffle，這樣不管呼叫端
    傳進來的 records 原本順序為何，切分結果都一樣（避免重演 sample_bucket
    當初遇到的跨腳本抽樣順序漂移問題——random.Random.shuffle() 的結果會受
    輸入串列原始順序影響，光靠固定 RNG seed 不夠）。"""
    ordered = sorted(records, key=lambda r: r["name"])
    rng = random.Random(f"{seed}-{bucket_name}-split")
    rng.shuffle(ordered)
    n_val = max(1, int(len(ordered) * val_fraction))
    return ordered[n_val:], ordered[:n_val]  # (train, val)


def write_data_yaml(out_path, dataset_root, target_classes):
    """寫出 ultralytics 訓練用的 data.yaml：train/val 圖片路徑（相對 dataset_root）
    跟 class id -> 名稱對照表（照 target_classes 的順序，id 從 0 開始）。"""
    names_block = "\n".join(f"  {i}: {c}" for i, c in enumerate(target_classes))
    content = (
        f"path: {dataset_root}\n"
        "train: train/images\n"
        "val: val/images\n"
        "names:\n"
        f"{names_block}\n"
    )
    out_path.write_text(content, encoding="utf-8")
