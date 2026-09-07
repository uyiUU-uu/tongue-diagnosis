# -*- coding: utf-8 -*-
"""
Phase 1.1: 解析 LabelMe JSON 标注 → 生成舌体分割 Mask 数据集

用法:
    python -m src.segmentation.generate_masks
    python -m src.segmentation.generate_masks --data-root data --output-root data/segmentation --img-size 256
"""
import os
import json
import argparse
import numpy as np
from PIL import Image, ImageDraw


def polygon_to_mask(points, width, height):
    """将多边形顶点转换为二值掩码 (0=背景, 255=舌体)"""
    mask = Image.new('L', (width, height), 0)
    poly = [(p[0], p[1]) for p in points]
    ImageDraw.Draw(mask).polygon(poly, outline=255, fill=255)
    return np.array(mask)


def process_all(data_root, output_root, img_size=256):
    """处理所有标注文件，生成图片+掩码对"""
    img_out = os.path.join(output_root, 'images')
    mask_out = os.path.join(output_root, 'masks')
    os.makedirs(img_out, exist_ok=True)
    os.makedirs(mask_out, exist_ok=True)

    total = 0
    skipped = 0

    for d in sorted(os.listdir(data_root)):
        full = os.path.join(data_root, d)
        if not os.path.isdir(full) or d == 'test' or d == 'segmentation':
            continue

        jsons = [f for f in os.listdir(full) if f.endswith('.json')]

        for jf in jsons:
            json_path = os.path.join(full, jf)
            with open(json_path, 'r', encoding='utf-8') as fp:
                data = json.load(fp)

            # 对应的图片
            img_name = data.get('imagePath', jf.replace('.json', '.jpg'))
            img_path = os.path.join(full, img_name)
            if not os.path.exists(img_path):
                skipped += 1
                continue

            img = Image.open(img_path).convert('RGB')
            w = data.get('imageWidth', img.width)
            h = data.get('imageHeight', img.height)

            # 生成原始尺寸 mask
            shapes = data.get('shapes', [])
            if not shapes:
                skipped += 1
                continue

            mask = polygon_to_mask(shapes[0]['points'], w, h)

            # Resize 到统一尺寸
            img_resized = img.resize((img_size, img_size), Image.BILINEAR)
            mask_resized = Image.fromarray(mask).resize((img_size, img_size), Image.NEAREST)
            mask_resized = np.array(mask_resized)

            # 二值化 (resize 后可能有中间值)
            mask_resized = (mask_resized > 127).astype(np.uint8) * 255

            # 保存
            base_name = jf.replace('.json', '')
            img_resized.save(os.path.join(img_out, base_name + '.png'))
            Image.fromarray(mask_resized).save(os.path.join(mask_out, base_name + '.png'))

            total += 1

            if total % 200 == 0:
                print("Processed {} images...".format(total))

    print("Done! Generated {} image-mask pairs, skipped {}.".format(total, skipped))
    print("Images: {}".format(img_out))
    print("Masks:  {}".format(mask_out))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="生成舌体分割 Mask 数据集")
    parser.add_argument('--data-root', type=str, default='data')
    parser.add_argument('--output-root', type=str, default='data/segmentation')
    parser.add_argument('--img-size', type=int, default=256)
    args = parser.parse_args()
    process_all(args.data_root, args.output_root, args.img_size)
