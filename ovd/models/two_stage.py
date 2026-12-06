"""
VLM two-stage helmet check.

Stage 1: YOLO-World with neutral prompts ("person", "head") proposes heads; it does
not try to tell hardhat from bare head, which is exactly what its CLIP text embedding
struggled with in Round 1 (no-hardhat AP 0.017).
Stage 2: each head crop (expanded so the brim is visible) goes to Qwen2-VL with a
yes/no question. The answer is read as a probability from the logits of the "yes" and
"no" tokens, not as generated text, so the output has a score that can be ranked,
thresholded and plotted like any detector's.

Each head becomes two detections: hardhat with score s_head * P(yes) and no-hardhat
with score s_head * P(no). Persons pass through from Stage 1 unchanged.

The pure helpers below are unit-tested; ``TwoStage`` needs a GPU in practice.
"""
import time

from ovd.config import CROP_MARGIN, HEAD_MAX_PER_IMAGE, HEAD_MIN_SCORE, TWO_STAGE_PROMPTS


def expand_box(box, margin, width, height):
    x1, y1, x2, y2 = box
    dw, dh = (x2 - x1) * margin, (y2 - y1) * margin
    return [max(0.0, x1 - dw), max(0.0, y1 - dh), min(float(width), x2 + dw), min(float(height), y2 + dh)]


def select_heads(dets, min_score=HEAD_MIN_SCORE, max_n=HEAD_MAX_PER_IMAGE):
    heads = [d for d in dets if d[0] == "head" and d[1] >= min_score]
    return sorted(heads, key=lambda d: -d[1])[:max_n]


def combine(dets, p_no):
    """Stage-1 detections + P(no hard hat) per selected head -> project-class detections."""
    persons = [d for d in dets if d[0] == "person"]
    heads = select_heads(dets)
    if len(heads) != len(p_no):
        raise ValueError("one probability per selected head is required")
    out = [list(d) for d in persons]
    for (_, s, box), p in zip(heads, p_no):
        out.append(["hardhat", round(s * (1.0 - p), 5), box])
        out.append(["no-hardhat", round(s * p, 5), box])
    return out


def yes_no_probability(logit_yes, logit_no):
    """P(no) from the two answer-token logits (softmax over just those two)."""
    import math

    m = max(logit_yes, logit_no)
    ey, en = math.exp(logit_yes - m), math.exp(logit_no - m)
    return en / (ey + en)


class TwoStage:
    def __init__(self, detector, classifier):
        self.detector = detector
        self.detector.set_prompts(TWO_STAGE_PROMPTS)
        self.classifier = classifier

    def run(self, paths, batch=16):
        """-> ({file name: detections}, timing dict)."""
        from pathlib import Path

        from PIL import Image

        stage1, det_sec = self.detector.predict(paths, batch=batch)
        out, n_heads, t_vlm = {}, 0, 0.0
        for p in paths:
            name = Path(p).name
            dets = stage1[name]
            heads = select_heads(dets)
            img = Image.open(p).convert("RGB")
            crops = [img.crop(tuple(expand_box(h[2], CROP_MARGIN, *img.size))) for h in heads]
            t0 = time.perf_counter()
            p_no = self.classifier.p_no_helmet(crops) if crops else []
            t_vlm += time.perf_counter() - t0
            n_heads += len(crops)
            out[name] = combine(dets, p_no)
        n = max(1, len(paths))
        return out, {"detector_sec_per_image": det_sec, "vlm_sec_per_image": t_vlm / n,
                     "heads_per_image": n_heads / n}
