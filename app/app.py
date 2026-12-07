"""
Gradio demo: hard-hat compliance + open-vocabulary detection.

    python app/app.py                   # http://127.0.0.1:7860
    OVD_FT_WEIGHTS=path/to/last.pt python app/app.py   # also offer the fine-tuned model

Modes (compliance tab):
- 零樣本（類別名稱 / 描述式 prompt）: YOLO-World with the plain class names or the Round 1
  descriptive prompts, no training. Runs on CPU. Plain names are the default only because the
  descriptive "person" prompt missed both people in the bundled sample photo; which prompt
  set is better on SHEL5K is what the Phase 2 evaluation measures, not this demo.
- 微調模型: a fine-tuned checkpoint from the Colab runs, if OVD_FT_WEIGHTS points to one.
  Weights are not in this repo.
- VLM 兩階段: YOLO-World head proposals + Qwen2-VL; needs a GPU (and ~5 GB download).

The default alert threshold is a demo default, not a tuned value; the val-selected
thresholds are reported in results/phase2/report.md.
"""
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ovd import config  # noqa: E402
from ovd.demo_logic import draw, summary_rows, verdicts  # noqa: E402

ZERO_SHOT, ZERO_SHOT_DESC = "零樣本：類別名稱", "零樣本：描述式 prompt"
FINETUNED, TWO_STAGE = "微調模型", "VLM 兩階段（需要 GPU）"
_cache = {}
_prompts_now = {}


def _with_prompts(key, prompts):
    """Re-encode the text prompts only when they change (CLIP text encoding takes ~3 s on CPU)."""
    det = _detector(key)
    if _prompts_now.get(key) != prompts:
        det.set_prompts(prompts)
        _prompts_now[key] = dict(prompts)
    return det


def _detector(key):
    from ovd.models.detectors import Detector

    if key not in _cache:
        if key == "world":
            _cache[key] = Detector(config.YOLO_WORLD_WEIGHTS, "world", conf=0.05)
        elif key == "finetuned":
            _cache[key] = Detector(os.environ["OVD_FT_WEIGHTS"], "world", conf=0.05)
        elif key == "two_stage":
            from ovd.models.two_stage import TwoStage
            from ovd.models.vlm_crop import CropClassifier

            _cache[key] = TwoStage(_detector("world_ts"), CropClassifier())
        elif key in ("world_ts", "world_free"):
            _cache[key] = Detector(config.YOLO_WORLD_WEIGHTS, "world", conf=0.05)
    return _cache[key]


def _gpu():
    import torch

    return torch.cuda.is_available()


def check_compliance(image, mode, threshold):
    if image is None:
        return None, [], "請先上傳一張照片。"
    import tempfile

    t0 = time.perf_counter()
    if mode == TWO_STAGE:
        if not _gpu():
            return None, [], "VLM 兩階段模式需要 GPU（Qwen2-VL 在 CPU 上每個頭需要數秒）。請改用零樣本或微調模式。"
        with tempfile.NamedTemporaryFile(suffix=".png") as f:
            image.save(f.name)
            out, _ = _detector("two_stage").run([f.name])
            dets = out[Path(f.name).name]
    elif mode == FINETUNED:
        if not os.environ.get("OVD_FT_WEIGHTS"):
            return None, [], "沒有設定 OVD_FT_WEIGHTS：微調權重不在 repo 裡，請先用 Colab 訓練並指定 last.pt 路徑。"
        dets = _detector("finetuned").predict_one(image)
    else:
        prompts = config.ELABORATED_PROMPTS if mode == ZERO_SHOT_DESC else config.PLAIN_PROMPTS
        dets = _with_prompts("world", prompts).predict_one(image)
    ms = (time.perf_counter() - t0) * 1000
    persons, loose = verdicts(dets, threshold)
    heads = [d for d in dets if d[0] in ("hardhat", "no-hardhat") and d[1] >= threshold]
    n_bad = sum(p["violation"] for p in persons) + len(loose)
    n_unknown = sum(p["status"] == "unknown" for p in persons)
    msg = (f"偵測到 {len(persons)} 人：**{n_bad} 人沒戴安全帽**、{n_unknown} 人沒偵測到頭部無法判定（告警門檻 {threshold:.2f}）。"
           f"推論 {ms:.0f} ms（{'GPU' if _gpu() else 'CPU'}，含前處理）。")
    return draw(image, persons, loose, heads), summary_rows(persons, loose), msg


def open_vocab(image, text, threshold):
    if image is None:
        return None, "請先上傳一張照片。"
    classes = [c.strip() for c in text.split(",") if c.strip()]
    if not classes:
        return None, "請輸入至少一個類別，用逗號分隔。"
    det = _with_prompts("world_free", {c: c for c in classes})
    dets = [d for d in det.predict_one(image) if d[1] >= threshold]
    counts = {c: sum(1 for d in dets if d[0] == c) for c in classes}
    return draw(image, [], [], extra=dets), "、".join(f"{c}: {n}" for c, n in counts.items())


def build():
    import gradio as gr
    import ultralytics

    assets = Path(ultralytics.__file__).parent / "assets"
    examples = [str(p) for p in (assets / "zidane.jpg", assets / "bus.jpg") if p.exists()]
    modes = [ZERO_SHOT, ZERO_SHOT_DESC] + ([FINETUNED] if os.environ.get("OVD_FT_WEIGHTS") else []) + [TWO_STAGE]

    with gr.Blocks(title="開放詞彙安全帽合規偵測") as demo:
        gr.Markdown("# 開放詞彙安全帽合規偵測\n上傳工地照片，標出每個人有沒有戴安全帽；或在第二個分頁輸入任意文字類別，"
                    "體驗「用文字指定要偵測什麼」。方法與評估見 [README](https://github.com/timo893131/Open-Vocabulary-Detection)。")
        with gr.Tab("安全帽合規"):
            with gr.Row():
                with gr.Column():
                    img = gr.Image(type="pil", label="工地照片")
                    mode = gr.Radio(modes, value=ZERO_SHOT, label="方法")
                    thr = gr.Slider(0.05, 0.9, value=0.25, step=0.05,
                                    label="告警門檻（示範用預設值，非調校結果；越低越不容易漏報）")
                    btn = gr.Button("檢查", variant="primary")
                with gr.Column():
                    out_img = gr.Image(label="結果：紅＝沒戴、綠＝有戴、黃＝沒偵測到頭部（無法判定）")
                    msg = gr.Markdown()
                    table = gr.Dataframe(headers=["#", "判定", "人體信心", "未戴分數"], label="逐人結果")
            btn.click(check_compliance, [img, mode, thr], [out_img, table, msg])
            if examples:
                gr.Examples(examples, inputs=img, label="範例（Ultralytics 附帶的測試照片，非工地）")
        with gr.Tab("開放詞彙：輸入任意類別"):
            with gr.Row():
                with gr.Column():
                    img2 = gr.Image(type="pil", label="照片")
                    text = gr.Textbox(value="person, bus, handbag, hard hat", label="要偵測的類別（逗號分隔）")
                    thr2 = gr.Slider(0.05, 0.9, value=0.2, step=0.05, label="顯示門檻")
                    btn2 = gr.Button("偵測", variant="primary")
                with gr.Column():
                    out2 = gr.Image(label="結果")
                    counts = gr.Markdown()
            btn2.click(open_vocab, [img2, text, thr2], [out2, counts])
            if examples:
                gr.Examples(examples, inputs=img2, label="範例")
    return demo


if __name__ == "__main__":
    build().launch(server_name=os.environ.get("HOST", "127.0.0.1"), server_port=int(os.environ.get("PORT", 7860)))
