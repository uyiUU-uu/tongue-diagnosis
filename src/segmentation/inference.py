# -*- coding: utf-8 -*-
"""
Phase 1.4: 舌体分割推理器
加载训练好的 U-Net，对输入图片做分割 → 裁剪出舌体区域 → 输出裁剪后的图片

用法:
    from src.segmentation.inference import TongueSegmenter
    segmenter = TongueSegmenter()
    cropped_img = segmenter.segment_and_crop('user_load.jpg')
"""
import os
import numpy as np
from PIL import Image

import torch
from torchvision import transforms

from src.segmentation.unet import unet


class TongueSegmenter:
    """舌体分割与裁剪"""

    def __init__(self, weight_path=None, img_size=256, device=None):
        self.device = device or torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
        self.img_size = img_size
        # 创新点：多尺度+翻转分割 TTA 开关（默认开启，提升舌体检出率）
        self.use_tta = True

        # 默认权重路径
        if weight_path is None:
            project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
            weight_path = os.path.join(project_root, 'weights', 'segmentation', 'best_unet.pth')

        self.model = unet().to(self.device)
        if os.path.exists(weight_path):
            self.model.load_state_dict(torch.load(weight_path, map_location=self.device))
            print("[Segmenter] Loaded weights from {}".format(weight_path))
        else:
            print("[Segmenter] Warning: no weights found at {}, using random init".format(weight_path))
        self.model.eval()

        self.transform = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])

    def predict_mask(self, pil_img):
        """预测掩码，返回与原图同尺寸的二值 mask (numpy array)"""
        original_size = pil_img.size  # (W, H)

        # 预处理
        input_tensor = self.transform(pil_img.convert('RGB')).unsqueeze(0).to(self.device)

        # 推理
        with torch.no_grad():
            output = self.model(input_tensor)
            # UNet.forward already returns sigmoid probabilities (BCELoss in training).
            # Applying sigmoid twice turns e.g. background p=.1 into p=.525.
            output = output.squeeze().cpu().numpy()

        # Resize 回原始尺寸
        # Keep probabilities as float until thresholding; uint8 would move .5
        # to 128/255 and discard valid probabilities just above the boundary.
        mask = Image.fromarray(output.astype(np.float32))
        mask = mask.resize(original_size, Image.BILINEAR)
        mask = np.array(mask)
        mask_binary = (mask > 0.5).astype(np.uint8) * 255

        return mask_binary

    def predict_mask_tta(self, pil_img):
        """多尺度 + 水平翻转 TTA 分割（创新点）

        策略：
        1. 原图推理一次得到 mask0
        2. 水平翻转图推理一次，掩码翻转回来得到 mask1
        3. 1.25 倍放大图推理，掩码缩回原尺寸得到 mask2
        4. 三个掩码投票（>=2 票视为舌体），去噪更稳

        返回与原图同尺寸的二值 mask (numpy uint8)
        """
        w, h = pil_img.size

        # 1) 原图
        m0 = self.predict_mask(pil_img)

        # 2) 水平翻转
        flipped = pil_img.transpose(Image.FLIP_LEFT_RIGHT)
        m1 = self.predict_mask(flipped)
        m1 = np.array(Image.fromarray(m1).transpose(Image.FLIP_LEFT_RIGHT))

        # 3) 1.25 倍放大
        big = pil_img.resize((int(w * 1.25), int(h * 1.25)), Image.LANCZOS)
        m2 = self.predict_mask(big)
        m2 = np.array(Image.fromarray(m2).resize((w, h), Image.BILINEAR))

        # 投票融合：>=2 票为舌体
        vote = ((m0 > 0).astype(np.uint8)
                + (m1 > 0).astype(np.uint8)
                + (m2 > 0).astype(np.uint8))
        mask = (vote >= 2).astype(np.uint8) * 255
        return mask

    def predict_mask_auto(self, pil_img):
        """自动选择：启用 TTA 时用 TTA 掩码，否则用单次"""
        if self.use_tta:
            return self.predict_mask_tta(pil_img)
        return self.predict_mask(pil_img)

    def segment_and_crop(self, img_path, padding_ratio=0.05, fallback_to_original=True):
        """分割舌体并裁剪

        Args:
            img_path: 图片路径
            padding_ratio: BBox 外扩比例，避免裁太紧
            fallback_to_original: 如果分割失败是否回退到原图

        Returns:
            PIL.Image: 裁剪后的舌体图片
        """
        img = Image.open(img_path).convert('RGB')
        mask = self.predict_mask(img)

        # 找 BBox
        rows = np.any(mask > 0, axis=1)
        cols = np.any(mask > 0, axis=0)

        if not rows.any() or not cols.any():
            if fallback_to_original:
                print("[Segmenter] No tongue detected, using original image")
                return img
            raise ValueError("No tongue region detected")

        rmin, rmax = np.where(rows)[0][[0, -1]]
        cmin, cmax = np.where(cols)[0][[0, -1]]

        # 外扩 padding
        h, w = mask.shape
        ph = int((rmax - rmin) * padding_ratio)
        pw = int((cmax - cmin) * padding_ratio)
        rmin = max(0, rmin - ph)
        rmax = min(h - 1, rmax + ph)
        cmin = max(0, cmin - pw)
        cmax = min(w - 1, cmax + pw)

        # 裁剪
        cropped = img.crop((cmin, rmin, cmax + 1, rmax + 1))
        return cropped

    def segment_and_crop_with_mask(self, img_path, padding_ratio=0.05):
        """分割并返回裁剪图 + 掩码图（用于可视化）

        Returns:
            (cropped_img, mask_overlay_img, cropped_mask)
        """
        img = Image.open(img_path).convert('RGB')
        mask = self.predict_mask(img)

        rows = np.any(mask > 0, axis=1)
        cols = np.any(mask > 0, axis=0)

        if not rows.any() or not cols.any():
            return img, Image.fromarray(mask), Image.fromarray(mask)

        rmin, rmax = np.where(rows)[0][[0, -1]]
        cmin, cmax = np.where(cols)[0][[0, -1]]

        h, w = mask.shape
        ph = int((rmax - rmin) * padding_ratio)
        pw = int((cmax - cmin) * padding_ratio)
        rmin = max(0, rmin - ph)
        rmax = min(h - 1, rmax + ph)
        cmin = max(0, cmin - pw)
        cmax = min(w - 1, cmax + pw)

        cropped = img.crop((cmin, rmin, cmax + 1, rmax + 1))
        cropped_mask = Image.fromarray(mask).crop((cmin, rmin, cmax + 1, rmax + 1))

        # 掩码叠加图（红色半透明）
        overlay = np.array(img).copy()
        red_layer = np.zeros_like(overlay)
        red_layer[:, :, 0] = 255
        mask_bool = mask > 0
        overlay[mask_bool] = (overlay[mask_bool] * 0.5 + red_layer[mask_bool] * 0.5).astype(np.uint8)
        overlay_img = Image.fromarray(overlay)

        return cropped, overlay_img, cropped_mask
