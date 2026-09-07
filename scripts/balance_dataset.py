# -*- coding: utf-8 -*-
"""
数据集平衡脚本

对少数类进行过采样增强，通过旋转、翻转、颜色抖动等方式
生成新样本，使各类别样本数达到目标数量。

用法:
    python -m scripts.balance_dataset
    python -m scripts.balance_dataset --target-ratio 0.5  # 少数类补到多数类的50%
    python -m scripts.balance_dataset --target-count 2000  # 所有类补到固定数量
"""
import os
import argparse
import random
from PIL import Image, ImageEnhance, ImageOps

import cv2
import numpy as np


TASK_DIRS = {
    'color': {
        'seg_dir': 'data/tongue_color_seg',
        'classes': ['crimson', 'red', 'white'],
    },
    'coated': {
        'seg_dir': 'data/tongue_coated_seg',
        'classes': ['nocoated', 'white', 'yellow'],
    },
    'crack': {
        'seg_dir': 'data/tongue_crack_seg',
        'classes': ['crack', 'normal'],
    },
    'indent': {
        'seg_dir': 'data/tongue_indent_seg',
        'classes': ['indentation', 'normal'],
    },
}


def count_images(directory):
    """统计目录中的图片数量"""
    if not os.path.exists(directory):
        return 0
    return len([f for f in os.listdir(directory)
                if f.lower().endswith(('.jpg', '.png', '.jpeg'))])


def augment_image(img):
    """对图片应用随机增强，返回增强后的 PIL Image"""
    arr = np.array(img)

    # 随机水平翻转
    if random.random() > 0.5:
        arr = np.fliplr(arr).copy()

    # 随机垂直翻转（舌体上下也有一定对称性）
    if random.random() > 0.7:
        arr = np.flipud(arr).copy()

    # 随机旋转 (-10 ~ 10 度)
    angle = random.uniform(-10, 10)
    h, w = arr.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    arr = cv2.warpAffine(arr, M, (w, h), borderMode=cv2.BORDER_REFLECT_101)

    # 随机亮度调整
    pil = Image.fromarray(arr)
    brightness_factor = random.uniform(0.85, 1.15)
    pil = ImageEnhance.Brightness(pil).enhance(brightness_factor)

    # 随机对比度调整
    contrast_factor = random.uniform(0.85, 1.15)
    pil = ImageEnhance.Contrast(pil).enhance(contrast_factor)

    # 随机饱和度调整
    color_factor = random.uniform(0.9, 1.1)
    pil = ImageEnhance.Color(pil).enhance(color_factor)

    return pil


def balance_task(project_root, task_name, task_config, target_ratio, target_count):
    """平衡单个任务的数据集"""
    seg_dir = os.path.join(project_root, task_config['seg_dir'])

    # 统计各类别样本数
    class_counts = {}
    for cls in task_config['classes']:
        cls_dir = os.path.join(seg_dir, cls)
        count = count_images(cls_dir)
        class_counts[cls] = count
        print("  {} - {}: {} images".format(task_name, cls, count))

    max_count = max(class_counts.values())

    if target_count > 0:
        goal = target_count
    else:
        goal = int(max_count * target_ratio)

    print("  {} target per class: {}".format(task_name, goal))

    total_generated = 0
    for cls in task_config['classes']:
        cls_dir = os.path.join(seg_dir, cls)
        current = class_counts[cls]
        needed = goal - current

        if needed <= 0:
            continue

        # 获取原始图片列表
        originals = [f for f in os.listdir(cls_dir)
                     if f.lower().endswith(('.jpg', '.png', '.jpeg'))]

        if not originals:
            print("  WARNING: {} - {} has no images to augment".format(task_name, cls))
            continue

        generated = 0
        for i in range(needed):
            src_name = random.choice(originals)
            src_path = os.path.join(cls_dir, src_name)

            img = Image.open(src_path).convert('RGB')
            augmented = augment_image(img)

            ext = os.path.splitext(src_name)[1]
            # 保留源图标识：'sx_0001.jpg' -> 'sx_0001__aug1.jpg'
            # 供 train.py 的 group_split 按源图分组，防同源增强副本跨 train/val 泄漏
            src_stem = os.path.splitext(src_name)[0]
            new_name = "{}__aug{}{}".format(src_stem, i, ext)
            new_path = os.path.join(cls_dir, new_name)
            augmented.save(new_path, quality=95)
            generated += 1

        total_generated += generated
        print("  {} - {}: generated {} augmented images (total: {})".format(
            task_name, cls, generated, current + generated))

    return total_generated


def main():
    parser = argparse.ArgumentParser(description="平衡舌诊数据集")
    parser.add_argument('--target-ratio', type=float, default=0.5,
                        help='少数类补到多数类的比例 (0.5=50%)')
    parser.add_argument('--target-count', type=int, default=0,
                        help='固定目标数量 (0=按比例计算)')
    parser.add_argument('--project-root', type=str, default='.',
                        help='项目根目录')
    args = parser.parse_args()

    project_root = os.path.abspath(args.project_root)
    print("Project root: {}".format(project_root))
    print("Target ratio: {} (or fixed count: {})\n".format(args.target_ratio, args.target_count))

    total = 0
    for task_name, task_config in TASK_DIRS.items():
        print("=== Task: {} ===".format(task_name))
        generated = balance_task(
            project_root, task_name, task_config,
            args.target_ratio, args.target_count,
        )
        total += generated
        print()

    print("Done! Total augmented images generated: {}".format(total))


if __name__ == '__main__':
    main()
