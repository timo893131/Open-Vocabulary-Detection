"""
影像前處理修復手法，依天候桶配對對應的修復配方。這裡先用寫死的桶名 -> 函式
對照表；之後如果要接 LLM/VLM 動態判斷影像退化類型、選擇或生成修復配方，只要
換掉 PREPROCESS_RECIPES 這個查表邏輯，呼叫端（run_preprocess_ablation.py）
完全不用動。
"""
import cv2
import numpy as np


def identity(image):
    """不做任何處理，原圖直接回傳（"raw" 對照組用）。"""
    return image


def enhance_low_light(image):
    """CLAHE 只在 LAB 色彩空間的 L（亮度）通道做，避免直接對 BGR 三通道
    分別處理導致色偏。適合夜間/黃昏。"""
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l = clahe.apply(l)
    lab = cv2.merge((l, a, b))
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def enhance_denoise(image):
    """雙邊濾波，保留邊緣的前提下抑制雨紋這類高頻雜訊。適合雨天。"""
    return cv2.bilateralFilter(image, d=9, sigmaColor=75, sigmaSpace=75)


def enhance_dehaze(image, patch_size=15, omega=0.95, t0=0.1):
    """簡化版 dark channel prior 去霧（He et al. 2009 核心概念，省略 guided
    filter 透射率精修，改用 box filter 平滑，實作風險較低，不追求還原論文
    品質，只求比不處理更清楚）。適合濃霧。"""
    img = image.astype(np.float64) / 255.0

    min_channel = np.min(img, axis=2)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (patch_size, patch_size))
    dark_channel = cv2.erode(min_channel, kernel)

    num_pixels = dark_channel.size
    num_top = max(int(num_pixels * 0.001), 1)
    flat_dark = dark_channel.flatten()
    top_indices = np.argpartition(flat_dark, -num_top)[-num_top:]
    flat_img = img.reshape(-1, 3)
    atmospheric_light = flat_img[top_indices].max(axis=0)

    normed = img / np.maximum(atmospheric_light, 1e-6)
    transmission = 1 - omega * cv2.erode(np.min(normed, axis=2), kernel)
    transmission = cv2.boxFilter(transmission, -1, (patch_size, patch_size))

    t = np.maximum(transmission, t0)[:, :, np.newaxis]
    recovered = (img - atmospheric_light) / t + atmospheric_light
    recovered = np.clip(recovered, 0, 1)
    return (recovered * 255).astype(np.uint8)


PREPROCESS_RECIPES = {
    "night": enhance_low_light,
    "rain": enhance_denoise,
    "fog": enhance_dehaze,
    "dusk": enhance_low_light,
}
