# -*- coding: utf-8 -*-
"""
舌诊图像预处理工具

提升舌象识别准确率的预处理管线：
  1. 白平衡校正 — 消除光源色温干扰，还原舌体真实颜色
  2. CLAHE 增强 — 局部对比度增强，凸显裂纹/齿痕纹理
  3. 图像质量评估 — 模糊检测，低质量图像提前拒绝
"""
import cv2
import numpy as np
from PIL import Image


def white_balance_gray_world(img: Image.Image) -> Image.Image:
    """灰度世界白平衡校正

    假设图像中所有颜色的平均值趋向灰色，
    据此缩放各通道以消除光源色温偏差。
    对舌色诊断至关重要——不同光源下同一舌头颜色差异巨大。
    """
    arr = np.array(img).astype(np.float32)
    mean_b = arr[:, :, 0].mean()
    mean_g = arr[:, :, 1].mean()
    mean_r = arr[:, :, 2].mean()

    avg = (mean_b + mean_g + mean_r) / 3.0
    if avg < 1:
        return img

    scale_b = avg / mean_b if mean_b > 1 else 1.0
    scale_g = avg / mean_g if mean_g > 1 else 1.0
    scale_r = avg / mean_r if mean_r > 1 else 1.0

    arr[:, :, 0] = np.clip(arr[:, :, 0] * scale_b, 0, 255)
    arr[:, :, 1] = np.clip(arr[:, :, 1] * scale_g, 0, 255)
    arr[:, :, 2] = np.clip(arr[:, :, 2] * scale_r, 0, 255)

    return Image.fromarray(arr.astype(np.uint8))


def apply_clahe(img: Image.Image, clip_limit: float = 2.0, tile_size: int = 8) -> Image.Image:
    """CLAHE 限制对比度自适应直方图均衡

    在 Lab 空间仅对亮度通道做 CLAHE，
    保留原始色彩信息的同时增强局部对比度，
    使裂纹、齿痕等微细纹理更清晰。
    """
    arr = np.array(img)
    lab = cv2.cvtColor(arr, cv2.COLOR_RGB2LAB)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile_size, tile_size))
    lab[:, :, 0] = clahe.apply(lab[:, :, 0])
    arr = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    return Image.fromarray(arr)


def assess_quality(img: Image.Image) -> dict:
    """评估图像质量

    返回:
      {
        'blur_score': float,       拉普拉斯方差，越高越清晰
        'is_blurry': bool,          是否模糊
        'brightness': float,        平均亮度 0-255
        'is_too_dark': bool,        是否过暗
        'is_too_bright': bool,      是否过亮
        'quality': str,             'good' / 'acceptable' / 'poor'
      }
    """
    arr = np.array(img.convert('L'))
    blur_score = float(cv2.Laplacian(arr, cv2.CV_64F).var())
    brightness = float(arr.mean())

    is_blurry = blur_score < 20.0
    is_too_dark = brightness < 30.0
    is_too_bright = brightness > 235.0

    if is_blurry or is_too_dark or is_too_bright:
        quality = 'poor'
    elif blur_score < 60.0 or brightness < 50.0 or brightness > 210.0:
        quality = 'acceptable'
    else:
        quality = 'good'

    return {
        'blur_score': round(blur_score, 2),
        'is_blurry': is_blurry,
        'brightness': round(brightness, 2),
        'is_too_dark': is_too_dark,
        'is_too_bright': is_too_bright,
        'quality': quality,
    }


def preprocess_tongue_image(
    img: Image.Image,
    use_white_balance: bool = True,
    use_clahe: bool = True,
) -> Image.Image:
    """舌诊图像预处理管线

    按顺序执行：白平衡校正 → CLAHE 增强
    两步均不改变图像尺寸，仅增强颜色还原和纹理可见性。
    """
    if use_white_balance:
        img = white_balance_gray_world(img)
    if use_clahe:
        img = apply_clahe(img)
    return img
