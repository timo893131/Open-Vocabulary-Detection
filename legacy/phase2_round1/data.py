"""
SHEL5K 安全帽合規偵測資料集 loader（PASCAL VOC XML 格式）。

不分桶——這是這個專案第一次明確拋棄「環境天候域泛化」評估框架後的資料層，
整個資料集是單一個池子，用 sample_pool() 做決定性抽樣，取代原本 BDD100K
版本的 bucket_images()/sample_bucket()。
"""
import random
import xml.etree.ElementTree as ET
from pathlib import Path

# 開放詞彙偵測器要找的類別。刻意只留 3 類，避免重蹈 BDD100K bicycle/motorcycle/
# rider 那種類別太稀疏、AP 永遠是 0 或無法計算的覆轍。
TARGET_CLASSES = ["person", "hardhat", "no-hardhat"]

# SHEL5K 原生 6 類（底線分隔，例如 "head_with_helmet"，不是空格——已對照真實
# 下載下來的標註檔驗證過，見 docs/superpowers/plans/ppe-round1-task1-dataset-report.md）
# -> 這個專案的 3 類。"helmet"（安全帽物件本身）、"face"，以及一個文件裡沒提到、
# 只出現 8 次的原生類別 "person"（不帶後綴），都刻意不在這裡，代表遇到這些原生
# 類別的框會被丟棄，不會報錯。
_CLASS_REMAP = {
    "head_with_helmet": "hardhat",
    "head": "no-hardhat",
    "person_with_helmet": "person",
    "person_no_helmet": "person",
}


def load_labels(labels_dir):
    """解析 labels_dir 底下每個 VOC XML，套用 _CLASS_REMAP。回傳每張圖片一筆：
    {"name": 檔名, "width": int, "height": int, "boxes": [(類別, [x1,y1,x2,y2]), ...]}。
    原生類別不在 _CLASS_REMAP 裡的框會被丟棄，不會讓整張圖片的記錄消失。"""
    records = []
    for xml_path in sorted(Path(labels_dir).glob("*.xml")):
        root = ET.parse(xml_path).getroot()
        filename = root.findtext("filename")
        size = root.find("size")
        width = int(size.findtext("width"))
        height = int(size.findtext("height"))
        boxes = []
        for obj in root.findall("object"):
            mapped = _CLASS_REMAP.get(obj.findtext("name"))
            if mapped is None:
                continue
            bnd = obj.find("bndbox")
            box = [
                float(bnd.findtext("xmin")), float(bnd.findtext("ymin")),
                float(bnd.findtext("xmax")), float(bnd.findtext("ymax")),
            ]
            boxes.append((mapped, box))
        records.append({"name": filename, "width": width, "height": height, "boxes": boxes})
    return records


def sample_pool(records, n, seed):
    """從整個池子做決定性抽樣，取代 BDD100K 版本的 sample_bucket()——沒有桶名
    這個軸了，單純用 seed 建一個獨立 RNG，一樣保證同 seed 重複呼叫結果一致。"""
    rng = random.Random(seed)
    return rng.sample(records, min(n, len(records)))


def ground_truth_boxes(record):
    """單張圖片裡屬於 TARGET_CLASSES 的 (class_name, [x1,y1,x2,y2]) 標註框。
    篩選已經在 load_labels() 的 _CLASS_REMAP 階段做完了，這裡直接回傳。"""
    return list(record["boxes"])
