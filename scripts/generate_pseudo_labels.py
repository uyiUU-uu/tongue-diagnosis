# -*- coding: utf-8 -*-
"""
伪标签生成器 (多进程加速版 v3)

优化点:
  1. 断点续传: 跳过已生成标签的图片
  2. cv2.kmeans 替代 sklearn MiniBatchKMeans (5-10x)
  3. multiprocessing 多 worker 并行 (3x)
  4. numpy 向量化替代逐像素循环 (已在 v2 实现)

用法:
    python scripts/generate_pseudo_labels.py --data-dir data --output-dir datasets/tongue_detect --workers 3
"""
import os
import sys
import argparse
import random
import time
import numpy as np
from pathlib import Path
from PIL import Image
from multiprocessing import Process, Queue

# 限制 MKL 线程数，避免多进程下线程竞争
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable, **kwargs):
        return iterable


def segment_tongue(segmenter, img_path):
    """用 U-Net 分割舌体，返回裁剪图和 mask"""
    img = Image.open(img_path).convert('RGB')
    mask = segmenter.predict_mask(img)
    rows = np.any(mask > 0, axis=1)
    cols = np.any(mask > 0, axis=0)
    if not rows.any() or not cols.any():
        return None, None
    rmin, rmax = np.where(rows)[0][[0, -1]]
    cmin, cmax = np.where(cols)[0][[0, -1]]
    h, w = mask.shape
    ph = int((rmax - rmin) * 0.05)
    pw = int((cmax - cmin) * 0.05)
    rmin, rmax = max(0, rmin - ph), min(h - 1, rmax + ph)
    cmin, cmax = max(0, cmin - pw), min(w - 1, cmax + pw)
    cropped = img.crop((cmin, rmin, cmax + 1, rmax + 1))
    cropped_mask = Image.fromarray(mask).crop((cmin, rmin, cmax + 1, rmax + 1))
    return cropped, np.array(cropped_mask)


def detect_coating_regions(img_array, mask_array, n_clusters=3):
    """颜色聚类检测异常苔色区域 (优化: cv2.kmeans 替代 sklearn)"""
    mask_bool = mask_array > 0
    pixels = img_array[mask_bool]
    if len(pixels) < 100:
        return []

    # cv2.kmeans 需要 float32 输入
    pixels_f32 = np.float32(pixels)

    # 定义聚类终止条件: (type, max_iter, epsilon)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
    actual_k = min(n_clusters, len(np.unique(pixels, axis=0)))
    if actual_k < 2:
        return []

    _, labels, _ = cv2.kmeans(pixels_f32, actual_k, None, criteria, 3, cv2.KMEANS_PP_CENTERS)

    labels = labels.flatten()
    unique, counts = np.unique(labels, return_counts=True)
    normal_cluster = unique[np.argmax(counts)]

    # 向量化: numpy 替代逐像素循环
    abnormal_mask = np.zeros(mask_array.shape[:2], dtype=np.uint8)
    abnormal_mask[mask_bool] = (labels != normal_cluster).astype(np.uint8) * 255

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    abnormal_mask = cv2.morphologyEx(abnormal_mask, cv2.MORPH_OPEN, kernel)
    abnormal_mask = cv2.morphologyEx(abnormal_mask, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(abnormal_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 200:
            continue
        x, y, w, h = cv2.boundingRect(cnt)
        boxes.append((x, y, x + w, y + h, 3))
    return boxes


def detect_crack_regions(img_array, mask_array):
    """边缘检测识别裂纹候选区域"""
    gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
    gray = cv2.bitwise_and(gray, gray, mask=mask_array.astype(np.uint8))

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray = clahe.apply(gray)

    edges = cv2.Canny(gray, 30, 80)

    kernel_h = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 3))
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel_h)

    edges = cv2.bitwise_and(edges, edges, mask=mask_array.astype(np.uint8))

    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 100:
            continue
        x, y, w, h = cv2.boundingRect(cnt)
        if h > 0 and w / h > 2.0:
            boxes.append((x, y, x + w, y + h, 0))
    return boxes


def bbox_to_yolo(x1, y1, x2, y2, img_w, img_h, class_id):
    """转 YOLO 格式"""
    xc = (x1 + x2) / 2.0 / img_w
    yc = (y1 + y2) / 2.0 / img_h
    w = (x2 - x1) / img_w
    h = (y2 - y1) / img_h
    return f"{class_id} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}"


def worker_process(worker_id, task_queue, result_queue, output_dir):
    """工作进程: 加载模型, 处理分配的图片"""
    # 每个进程独立加载模型
    from src.segmentation.inference import TongueSegmenter
    segmenter = TongueSegmenter()

    while True:
        item = task_queue.get()
        if item is None:  # 毒丸, 结束信号
            break

        img_path, split = item
        img_path = Path(img_path)

        try:
            cropped, mask = segment_tongue(segmenter, str(img_path))
            if cropped is None or mask is None:
                result_queue.put(('skip', str(img_path)))
                continue

            img_array = np.array(cropped)
            h, w = img_array.shape[:2]

            all_boxes = []
            all_boxes.extend(detect_coating_regions(img_array, mask))
            all_boxes.extend(detect_crack_regions(img_array, mask))

            out_img = output_dir / 'images' / split / f"{img_path.stem}.jpg"
            cropped.save(out_img, quality=95)

            label_path = output_dir / 'labels' / split / f"{img_path.stem}.txt"
            with open(label_path, 'w') as f:
                for x1, y1, x2, y2, cls_id in all_boxes:
                    f.write(bbox_to_yolo(x1, y1, x2, y2, w, h, cls_id) + '\n')

            result_queue.put(('ok', len(all_boxes)))

        except Exception as e:
            result_queue.put(('error', str(e)))

    result_queue.put(('done', worker_id))


def process_directory(data_dir, output_dir, val_ratio=0.2, workers=3):
    """处理数据目录，生成 YOLO 格式数据集 (多进程版)"""
    data_dir = Path(data_dir)
    output_dir = Path(output_dir)

    for split in ['train', 'val']:
        (output_dir / 'images' / split).mkdir(parents=True, exist_ok=True)
        (output_dir / 'labels' / split).mkdir(parents=True, exist_ok=True)

    # 收集所有图片
    image_files = []
    for ext in ['*.jpg', '*.jpeg', '*.png']:
        image_files.extend(data_dir.rglob(ext))

    random.seed(42)
    random.shuffle(image_files)
    n_val = int(len(image_files) * val_ratio)
    val_files = set(image_files[:n_val])

    # 断点续传: 跳过已有标签的图片
    pending = []
    skipped = 0
    for img_path in image_files:
        split = 'val' if img_path in val_files else 'train'
        label_path = output_dir / 'labels' / split / f"{img_path.stem}.txt"
        if label_path.exists():
            skipped += 1
        else:
            pending.append((str(img_path), split))

    total = len(image_files)
    already = total - len(pending)
    print(f"[断点续传] 跳过已处理: {already}/{total}，待处理: {len(pending)}")

    if not pending:
        print("[完成] 所有图片已处理")
        _write_yaml(output_dir)
        return

    # 多进程处理
    task_queue = Queue(maxsize=workers * 4)
    result_queue = Queue()

    processes = []
    for i in range(workers):
        p = Process(target=worker_process, args=(i, task_queue, result_queue, output_dir))
        p.start()
        processes.append(p)

    # 投递任务
    for item in pending:
        task_queue.put(item)

    # 投递毒丸
    for _ in range(workers):
        task_queue.put(None)

    # 收集结果
    total_labels = already_labels = 0
    processed = 0
    errors = 0
    start_time = time.time()
    done_workers = 0

    with tqdm(total=len(pending), desc="生成伪标签(MP)", unit="img") as pbar:
        while done_workers < workers:
            result = result_queue.get()
            status, data = result

            if status == 'done':
                done_workers += 1
                continue

            pbar.update(1)
            processed += 1

            if status == 'ok':
                total_labels += data
            elif status == 'skip':
                pass
            elif status == 'error':
                errors += 1

            if processed % 1000 == 0:
                elapsed = time.time() - start_time
                rate = processed / elapsed
                eta = (len(pending) - processed) / rate
                print(f"\n  进度: {already + processed}/{total} "
                      f"({(already + processed)/total*100:.1f}%) | "
                      f"速度: {rate:.1f} img/s | "
                      f"ETA: {eta/60:.0f} min | "
                      f"标签: {total_labels}")

    for p in processes:
        p.join()

    elapsed = time.time() - start_time
    _write_yaml(output_dir)

    print(f"\n[完成] 本次处理 {processed} 张 (跳过 {already}, 错误 {errors})")
    print(f"本次生成 {total_labels} 个标签")
    print(f"本次耗时: {elapsed/60:.1f} 分钟 (平均 {processed/elapsed:.1f} img/s)")


def _write_yaml(output_dir):
    """写数据集配置文件"""
    yaml_path = output_dir / 'tongue_detect.yaml'
    yaml_content = f"""path: {output_dir.resolve()}
train: images/train
val: images/val

names:
  0: crack
  1: indent
  2: petechiae
  3: abnormal_coating
"""
    with open(yaml_path, 'w') as f:
        f.write(yaml_content)
    print(f"数据集配置: {yaml_path}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='生成 YOLO 检测伪标签 (多进程版)')
    parser.add_argument('--data-dir', default='data', help='源数据目录')
    parser.add_argument('--output-dir', default='datasets/tongue_detect', help='输出目录')
    parser.add_argument('--val-ratio', type=float, default=0.2, help='验证集比例')
    parser.add_argument('--workers', type=int, default=3, help='并行进程数 (GPU 显存限制)')
    args = parser.parse_args()

    process_directory(args.data_dir, args.output_dir, args.val_ratio, args.workers)
