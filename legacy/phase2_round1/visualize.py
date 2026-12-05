"""將偵測結果畫到圖片上並存檔，用於專案報告的質化範例。"""
import cv2
import numpy as np


def filter_detections_by_conf(dets, min_conf):
    """篩出信心分數 >= min_conf 的偵測框，只用於畫範例圖，不影響 mAP 計算
    （mAP 計算應該用未篩選過的完整偵測列表，門檻交給 evaluate.py 的排序機制處理）。"""
    return [d for d in dets if d[1] >= min_conf]


def draw_and_save(image, detections, out_path):
    if isinstance(image, np.ndarray):
        img = image.copy()
    else:
        img = cv2.imread(str(image))
    if img is None:
        return
    for cls_name, conf, (x1, y1, x2, y2) in detections:
        p1, p2 = (int(x1), int(y1)), (int(x2), int(y2))
        cv2.rectangle(img, p1, p2, (0, 220, 0), 2)
        label = f"{cls_name} {conf:.2f}"
        cv2.putText(img, label, (p1[0], max(0, p1[1] - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 220, 0), 1, cv2.LINE_AA)
    cv2.imwrite(str(out_path), img)
