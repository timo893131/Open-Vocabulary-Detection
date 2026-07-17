"""將偵測結果畫到圖片上並存檔，用於專案報告的質化範例。"""
import cv2


def draw_and_save(image_path, detections, out_path):
    img = cv2.imread(str(image_path))
    if img is None:
        return
    for cls_name, conf, (x1, y1, x2, y2) in detections:
        p1, p2 = (int(x1), int(y1)), (int(x2), int(y2))
        cv2.rectangle(img, p1, p2, (0, 220, 0), 2)
        label = f"{cls_name} {conf:.2f}"
        cv2.putText(img, label, (p1[0], max(0, p1[1] - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 220, 0), 1, cv2.LINE_AA)
    cv2.imwrite(str(out_path), img)
