"""
包一層薄薄的介面在 Ultralytics YOLO-World 外面，這樣之後想換成
Grounding DINO 或 OWL-ViT，只要改這個檔案，run_demo.py 完全不用動。
"""
from ultralytics import YOLOWorld


class OpenVocabDetector:
    def __init__(self, weights="yolov8s-worldv2.pt", classes=None, conf=0.15):
        self.model = YOLOWorld(weights)
        if classes:
            self.model.set_classes(classes)  # 這就是「開放詞彙」的關鍵：用文字提示指定要偵測的類別
        self.conf = conf

    def predict(self, image_path):
        """回傳 [(class_name, confidence, [x1,y1,x2,y2]), ...]"""
        results = self.model.predict(image_path, conf=self.conf, verbose=False)[0]
        names = results.names
        out = []
        for box in results.boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            xyxy = box.xyxy[0].tolist()
            out.append((names[cls_id], conf, xyxy))
        return out
