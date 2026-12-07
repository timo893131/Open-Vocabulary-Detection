"""
One interface over the Ultralytics detectors used here.

- ``kind="world"``: YOLO-World. ``set_prompts({class: prompt})`` re-encodes the prompts
  with its CLIP text encoder; outputs are translated back to the project's class names.
  This is what "open vocabulary" means in practice: the class list is text.
- ``kind="closed"``: an ordinary YOLO whose classes are fixed by its training data.

``predict`` returns, per image, ``[[class, score, [x1, y1, x2, y2]], ...]``.
"""
import time

from ovd.config import EVAL_CONF, IMGSZ, MAX_DET


def _device():
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


class Detector:
    def __init__(self, weights, kind="world", conf=EVAL_CONF, imgsz=IMGSZ, max_det=MAX_DET, half=True):
        from ultralytics import YOLO, YOLOWorld

        self.kind = kind
        self.device = _device()
        self.model = YOLOWorld(weights) if kind == "world" else YOLO(weights)
        # Move before set_classes(): the cached CLIP text encoder must live on the same
        # device as the detector, or later set_classes() calls mix CPU and GPU tensors.
        self.model.to(self.device)
        self.conf, self.imgsz, self.max_det = conf, imgsz, max_det
        self.half = half and self.device == "cuda"
        self.prompt_to_class = None

    def set_prompts(self, prompts):
        """prompts: {project class: text prompt}. Only valid for YOLO-World."""
        if self.kind != "world":
            raise ValueError("a closed-set detector has no text prompts")
        texts = list(prompts.values())
        self.model.set_classes(texts)
        self.prompt_to_class = {t: c for c, t in prompts.items()}

    def _convert(self, result):
        names = result.names
        out = []
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            return out
        xyxy = boxes.xyxy.cpu().numpy().tolist()
        conf = boxes.conf.cpu().numpy().tolist()
        cls = boxes.cls.cpu().numpy().astype(int).tolist()
        for b, s, c in zip(xyxy, conf, cls):
            name = names[c]
            if self.prompt_to_class:
                name = self.prompt_to_class.get(name, name)
            out.append([name, round(float(s), 5), [round(v, 2) for v in b]])
        return out

    def predict(self, paths, batch=16):
        """paths -> {file name: detections}; also returns wall-clock seconds per image."""
        from pathlib import Path

        paths = [str(p) for p in paths]
        out = {}
        t0 = time.perf_counter()
        for i in range(0, len(paths), batch):
            chunk = paths[i:i + batch]
            results = self.model.predict(
                chunk, conf=self.conf, imgsz=self.imgsz, max_det=self.max_det,
                half=self.half, verbose=False, device=self.device,
            )
            for p, r in zip(chunk, results):
                out[Path(p).name] = self._convert(r)
        sec = (time.perf_counter() - t0) / max(1, len(paths))
        return out, sec

    def predict_one(self, image):
        """Single image (path or HxWx3 BGR array), batch size 1: used for latency and the demo."""
        r = self.model.predict(image, conf=self.conf, imgsz=self.imgsz, max_det=self.max_det,
                               half=self.half, verbose=False, device=self.device)[0]
        return self._convert(r)
