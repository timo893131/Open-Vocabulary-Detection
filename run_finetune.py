"""
對每個天候桶跑輕量微調：凍結 vision backbone（跟 CLIP 文字編碼器——這是
ultralytics WorldTrainer 內建行為，文字編碼器不論 freeze 設多少都不會被訓練），
只微調 neck 跟偵測 head。需要先跑過 prepare_yolo_dataset.py 產生
yolo_data/<bucket>/data.yaml。

用法：
    python run_finetune.py --buckets night rain dusk
"""
import argparse
from pathlib import Path

import torch
from ultralytics import YOLOWorld

from data import TARGET_CLASSES

FREEZE_LAYERS = 10  # 凍結整個 vision backbone（layer 0-9），只留 neck+WorldDetect head 可訓練
EPOCHS = 60          # 上限，小資料集配合 backbone 凍結通常遠早於此就觸發 early stopping
PATIENCE = 15
BATCH = 16
IMGSZ = 640


def finetune_bucket(bucket_name, data_yaml, weights, out_dir, seed):
    model = YOLOWorld(weights)
    model.model.to("cuda" if torch.cuda.is_available() else "cpu")
    model.set_classes(TARGET_CLASSES)  # 固定 9 類，跟前幾輪評估用的 plain prompt 條件一致
    model.train(
        data=str(data_yaml),
        freeze=FREEZE_LAYERS,
        epochs=EPOCHS,
        batch=BATCH,
        imgsz=IMGSZ,
        patience=PATIENCE,
        project=str(out_dir),
        name=bucket_name,
        seed=seed,
        verbose=False,
        exist_ok=True,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--buckets", nargs="+", default=["night", "rain", "dusk"])
    ap.add_argument("--yolo-data", default="yolo_data")
    ap.add_argument("--weights", default="yolov8s-worldv2.pt")
    ap.add_argument("--out", default="runs/finetune")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    yolo_data_root = Path(args.yolo_data)
    out_dir = Path(args.out).resolve()

    for bucket_name in args.buckets:
        data_yaml = yolo_data_root / bucket_name / "data.yaml"
        if not data_yaml.exists():
            print(f"[{bucket_name}] 跳過：找不到 {data_yaml}，請先跑 prepare_yolo_dataset.py")
            continue
        print(f"[{bucket_name}] 開始微調...")
        finetune_bucket(bucket_name, data_yaml, args.weights, out_dir, args.seed)
        print(f"[{bucket_name}] 完成，checkpoint 存於 {out_dir / bucket_name / 'weights' / 'best.pt'}")


if __name__ == "__main__":
    main()
