"""Qwen2-VL crop classifier: P(no hard hat) for a batch of head crops."""
from ovd.config import VLM_MODEL_ID, VLM_QUESTION
from ovd.models.two_stage import yes_no_probability

MIN_SIDE, MAX_SIDE = 112, 448


def _resize(img):
    """Qwen2-VL needs at least 28x28 patches; tiny heads are upscaled, large ones capped."""
    w, h = img.size
    scale = 1.0
    if min(w, h) < MIN_SIDE:
        scale = MIN_SIDE / max(1, min(w, h))
    if max(w, h) * scale > MAX_SIDE:
        scale = MAX_SIDE / max(w, h)
    if scale != 1.0:
        img = img.resize((max(28, round(w * scale)), max(28, round(h * scale))))
    return img


class CropClassifier:
    def __init__(self, model_id=VLM_MODEL_ID, question=VLM_QUESTION, batch=16):
        import torch
        from transformers import AutoProcessor, Qwen2VLForConditionalGeneration

        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if self.device == "cuda" else torch.float32  # T4 has no bf16
        self.processor = AutoProcessor.from_pretrained(
            model_id, min_pixels=MIN_SIDE * MIN_SIDE, max_pixels=MAX_SIDE * MAX_SIDE)
        self.processor.tokenizer.padding_side = "left"  # last position = answer slot for every row
        self.model = Qwen2VLForConditionalGeneration.from_pretrained(model_id, dtype=dtype).to(self.device).eval()
        tok = self.processor.tokenizer
        self.yes_ids = sorted({tok.encode(w, add_special_tokens=False)[0] for w in ("Yes", "yes", " Yes", " yes")})
        self.no_ids = sorted({tok.encode(w, add_special_tokens=False)[0] for w in ("No", "no", " No", " no")})
        msg = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]}]
        self.prompt = self.processor.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
        self.batch = batch
        self.fell_back_to_fp32 = False

    def p_no_helmet(self, crops):
        torch = self.torch
        out = []
        for i in range(0, len(crops), self.batch):
            imgs = [_resize(c) for c in crops[i:i + self.batch]]
            inputs = self.processor(text=[self.prompt] * len(imgs), images=imgs,
                                    padding=True, return_tensors="pt").to(self.device)
            with torch.no_grad():
                logits = self.model(**inputs).logits[:, -1, :].float()
            if not torch.isfinite(logits).all() and self.model.dtype == torch.float16:
                # fp16 overflow (T4 has no bf16): switch to fp32 for good and redo the batch
                self.model = self.model.float()
                with torch.no_grad():
                    logits = self.model(**inputs).logits[:, -1, :].float()
                self.fell_back_to_fp32 = True
            ly = torch.logsumexp(logits[:, self.yes_ids], dim=1).tolist()
            ln = torch.logsumexp(logits[:, self.no_ids], dim=1).tolist()
            out.extend(yes_no_probability(a, b) for a, b in zip(ly, ln))
        return out
