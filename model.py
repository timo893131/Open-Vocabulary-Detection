"""
包一層薄薄的介面在 Ultralytics YOLO-World 外面，這樣之後想換成
Grounding DINO 或 OWL-ViT，只要改這個檔案，run_demo.py 完全不用動。
"""
from ultralytics import YOLOWorld


def translate_class_name(raw_name, prompt_map):
    """把偵測器回傳的原始類別字串（可能是天候提示詞，例如 "car at night"）
    透過 prompt_map 翻譯回基礎類別名稱（例如 "car"），讓 evaluate.py 可以直接
    拿去跟 BDD100K 的 ground truth 類別比對。沒有 prompt_map 時原樣回傳。"""
    if prompt_map:
        return prompt_map.get(raw_name, raw_name)
    return raw_name


class OpenVocabDetector:
    def __init__(self, weights="yolov8s-worldv2.pt", classes=None, conf=0.15):
        self.model = YOLOWorld(weights)
        self.prompt_map = None
        if classes:
            self.model.set_classes(classes)  # 這就是「開放詞彙」的關鍵：用文字提示指定要偵測的類別
        self.conf = conf

    def set_classes(self, classes, prompt_map=None):
        """切換偵測類別，可在同一個模型實例上重複呼叫（不用重新載入權重，
        只是重新跑一次 CLIP 文字編碼器把新的提示詞轉成 embedding）。
        prompt_map: {文字提示: 基礎類別名稱}，用於天候提示詞實驗；不給則維持原樣輸出。"""
        self.model.set_classes(classes)
        self.prompt_map = prompt_map

    def predict(self, image_path):
        """回傳 [(class_name, confidence, [x1,y1,x2,y2]), ...]"""
        results = self.model.predict(image_path, conf=self.conf, verbose=False)[0]
        names = results.names
        out = []
        for box in results.boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            xyxy = box.xyxy[0].tolist()
            cls_name = translate_class_name(names[cls_id], self.prompt_map)
            out.append((cls_name, conf, xyxy))
        return out
