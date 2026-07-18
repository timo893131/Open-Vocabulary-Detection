"""
VLM 動態 prompt 生成：讓視覺語言模型直接看每張圖片的內容，生成該圖片專屬的
場景描述，再套進偵測 prompt 裡。跟前幾輪的天候樣板不同——樣板是每個桶固定
一句話，這裡是每張圖片各自生成，真正做到跟影像內容綁定的細粒度。
"""
import torch
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
from PIL import Image

DESCRIBE_PROMPT = (
    "Describe the lighting and weather conditions visible in this driving scene "
    "in one short sentence, focused on what would make objects hard to detect."
)

SHORT_DESCRIBE_PROMPT = (
    "In 2-4 words, name the main condition in this driving scene that would "
    "make objects hard to detect (e.g. low light, heavy rain, dense fog, glare)."
)


class VLMPromptGenerator:
    def __init__(self, model_id="Qwen/Qwen2-VL-2B-Instruct"):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = Qwen2VLForConditionalGeneration.from_pretrained(
            model_id, dtype=torch.float16, device_map=self.device
        )

    def describe(self, image_path, instruction=DESCRIBE_PROMPT):
        """對單張圖片跑一次 VLM 推論，回傳生成的場景描述（去除頭尾空白）。
        instruction 決定要 VLM 生成長句子還是短詞——預設沿用原本的長句子指令，
        呼叫端可傳入 SHORT_DESCRIBE_PROMPT 改成短詞模式，內部推論邏輯完全不變。"""
        image = Image.open(image_path)
        messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": instruction}]}]
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[text], images=[image], return_tensors="pt").to(self.device)
        out = self.model.generate(**inputs, max_new_tokens=50)
        result = self.processor.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        return result[0].strip()


def build_vlm_prompts(description, target_classes):
    """把 VLM 生成的場景描述套進每個類別，組成偵測用的 prompt 清單跟翻譯表。
    刻意用最簡單的樣板（"{cls}, {description}"），不疊加額外修辭——上一輪已經證明
    複雜的天候樣板會讓 mAP 變差，這一輪要單獨測試「有沒有看真實影像內容」這個變因，
    不要混入樣板複雜度這個已知的負面因子。"""
    classes = [f"{cls}, {description}" for cls in target_classes]
    prompt_map = {f"{cls}, {description}": cls for cls in target_classes}
    return classes, prompt_map
