# -*- coding: utf-8 -*-
"""
YOLO 检测模型训练脚本 (GPU 加速版 v3 — YOLOv11n + 舌诊专用数据增强)

针对 RTX 5060 Laptop (8GB VRAM, 32 Core CPU) 优化:
  - pretrained:     yolo11n.pt (YOLOv11-nano, C3k2+C2PSA, 2.6M params)
  - imgsz=640:       最大化 GPU 利用率 (~89%)
  - batch=16:        RTX 5060 8GB + imgsz=640 + multi_scale 安全上限
  - workers=2:       降低系统内存压力 (避免 LLVM OOM)
  - amp=True:        混合精度 (FP16), 显存减半, 速度 1.5-2x
  - cos_lr=True:     余弦学习率, 平滑衰减
  - patience=20:     早停, 20 epoch 无提升则停止 (放宽给后期更多空间)
  - dropout=0.1:     分类头随机失活, 抑制 precision 震荡
  - mixup=0.15:      混合样本增强, 帮助区分 crack/indent 等相似类
  - close_mosaic=10: 最后 10 epoch 关闭 mosaic, 提升最终精度

v3 数据增强调整 (基于 v2 训练结果分析):
  - copy_paste=0.0:    关闭 (YOLO copy_paste CPU 开销过大, 用离线增强替代)
  - multi_scale=0.5:  多尺度训练, 适应 126px~512px 图像尺寸跨度
  - hsv_h=0.005:      色调几乎不变 (舌色是核心诊断依据)
  - hsv_s=0.3:        饱和度轻度变化 (防止苔色失真)
  - hsv_v=0.3:        亮度适度变化 (模拟不同拍摄光照)
  - erasing=0.1:      降低随机擦除 (防止擦除 crack 小目标标注)
  - auto_augment=off: 关闭随机增强 (不适合医学舌诊图像)
  - degrees=5.0:      降低旋转角度 (保护裂纹方向特征)
  - scale=0.6:        增大缩放范围 (模拟不同拍摄距离)

用法:
    # 快速验证 (5 epoch, 10% 数据)
    python -m src.detection.train --epochs 5 --batch 16 --fraction 0.1

    # 完整训练 (150 epoch)
    python -m src.detection.train --epochs 150 --batch 16

训练完成后权重保存在 runs/detect/train_v11n_aug/weights/best.pt，
需手动复制到 weights/detection/best_detect.pt。
"""
import argparse
from pathlib import Path

def train(data_yaml, epochs=150, batch=16, imgsz=640, device='0',
          pretrained='yolo11n.pt', project='runs/detect', name='train_v11n_aug',
          fraction=1.0, workers=4):
    if not Path(data_yaml).is_file():
        raise FileNotFoundError(data_yaml)
    manifest_path = Path(data_yaml).with_name('detection.json')
    if not manifest_path.is_file():
        raise ValueError('Prepare a content-disjoint detection manifest before training')
    import hashlib
    import json
    import yaml
    from src.utils.training_manifest import read_manifest
    root = Path(__file__).resolve().parents[2]
    manifest, manifest_digest, _ = read_manifest(manifest_path, root)
    config = yaml.safe_load(Path(data_yaml).read_text(encoding='utf-8'))
    for split, rows in manifest['partitions'].items():
        expected = [str((root/row['path']).resolve()) for row in rows]
        actual = Path(config[split]).read_text(encoding='utf-8').splitlines()
        if expected != actual:
            raise ValueError('YOLO image list differs from frozen manifest')
        for row in rows:
            for field, digest in [('path','sha256'),('label_path','annotation_sha256')]:
                if hashlib.sha256((root/row[field]).read_bytes()).hexdigest() != row[digest]:
                    raise ValueError('Detection data changed after manifest freeze')
    from ultralytics import YOLO

    model = YOLO(pretrained)
    print(f"[Train] Loaded pretrained model: {pretrained}")
    print(f"[Train] Device: {device} (0=cuda:0)")
    print(f"[Train] Batch: {batch} (safe for RTX 5060 8GB + imgsz=640 + multi_scale)")
    print(f"[Train] Workers: {workers}")
    print(f"[Train] Image size: {imgsz} (640 for max GPU utilization)")
    print(f"[Train] Mixed precision (AMP): enabled")
    print(f"[Train] Fraction: {fraction}")
    print(f"[Train] Cosine LR: enabled (lr0=0.01, warmup=3)")
    print(f"[Train] Patience: 20 (relaxed for late-stage improvement)")
    print(f"[Train] Dropout: 0.1 (classification head regularization)")
    print(f"[Train] Mixup: 0.15 (sample mixing for similar-class boundary)")
    print(f"[Train] Close mosaic: last 10 epochs")
    print(f"[Train] === v3 数据增强 (舌诊专用) ===")
    print(f"[Train] copy_paste: 0.0 (关闭, 改用离线增强)")
    print(f"[Train] multi_scale: 0.5 (适应尺寸跨度)")
    print(f"[Train] HSV: h=0.005 s=0.3 v=0.3 (保护舌色语义)")
    print(f"[Train] erasing: 0.1 (降低, 保护小目标)")
    print(f"[Train] auto_augment: off (不适合医学图像)")
    print(f"[Train] degrees: 5.0 (保护裂纹方向)")
    print(f"[Train] scale: 0.6 (增大缩放范围)")

    results = model.train(
        data=data_yaml,
        epochs=epochs,
        batch=batch,
        imgsz=imgsz,
        device=device,
        project=project,
        name=name,
        exist_ok=False,
        # === GPU 加速 ===
        amp=True,           # 混合精度 (FP16, Tensor Core 加速)
        workers=workers,    # 数据加载线程
        cache=False,        # Do not consume stale .npy caches in corrected runs.

        # === 收敛加速 ===
        cos_lr=True,        # 余弦学习率调度器
        lr0=0.01,           # 初始学习率 (YOLO 默认)
        warmup_epochs=3,    # 预热阶段
        close_mosaic=10,    # 最后 10 epoch 关闭 mosaic
        patience=20,        # 早停 (放宽到 20)

        # === 正则化 ===
        dropout=0.1,        # 分类头 dropout, 抑制 precision 震荡
        weight_decay=0.0005,  # 权重衰减 (YOLO 默认)

        # === 数据增强 (v3: 舌诊专用) ===
        # 色彩增强 — 保护舌色诊断语义
        hsv_h=0.005,        # 色调几乎不变 (舌色是诊断依据)
        hsv_s=0.3,          # 饱和度轻度变化 (模拟不同光源)
        hsv_v=0.3,          # 亮度适度变化 (模拟拍摄环境)

        # 几何增强 — 保护裂纹方向特征
        degrees=5.0,        # 降低旋转 (保护裂纹走向)
        translate=0.1,      # 平移比例 (保持)
        scale=0.6,          # 增大缩放 (模拟不同拍摄距离)
        shear=0.0,          # 不做剪切 (保持)
        perspective=0.0,    # 不做透视变换 (保持)
        flipud=0.0,         # 不做上下翻转 (舌体有方向性)
        fliplr=0.5,         # 左右翻转

        # 高级增强 — 针对小目标和类别不平衡
        mosaic=1.0,         # Mosaic 拼接增强 (保持)
        mixup=0.15,         # 混合样本增强 (保持)
        copy_paste=0.0,      # Copy-paste: 关闭 (CPU 开销过大, 改用离线增强)
        copy_paste_mode='flip',  # 翻转粘贴模式
        multi_scale=0.5,    # 多尺度训练: 适应 126~512px 尺寸跨度

        # 关闭不适合医学图像的增强
        auto_augment='',    # 关闭 randaugment (不适合舌诊)
        erasing=0.1,        # 降低随机擦除 (保护小目标标注)

        # === 数据子集 (快速验证用) ===
        fraction=fraction,

        # === 保存 ===
        save=True,
        save_period=10,
        val=True,
        plots=True,
        verbose=True,
    )

    output_dir = Path(model.trainer.save_dir)
    (output_dir/'data_manifest_identity.json').write_text(json.dumps({
        'manifest_sha256':manifest_digest,'manifest_path':str(manifest_path.resolve())},indent=2),encoding='utf-8')
    print(f"\n[Train] 训练完成")
    print(f"最佳权重: {project}/{name}/weights/best.pt")
    print(f"请手动复制到 weights/detection/best_detect.pt:")
    print(f'  copy "{project}\\{name}\\weights\\best.pt" "weights\\detection\\best_detect.pt"')

    return results

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='YOLO 检测模型训练 (YOLOv11n + 舌诊专用增强 v3)')
    parser.add_argument('--data', default='outputs/training_data_v3/detection.yaml',
                        help='数据集配置文件')
    parser.add_argument('--epochs', type=int, default=150, help='训练轮数')
    parser.add_argument('--name', default='corrected_v3')
    parser.add_argument('--batch', type=int, default=16,
                        help='批次大小 (16 是 imgsz=640+multi_scale 下的安全上限)')
    parser.add_argument('--imgsz', type=int, default=640,
                        help='输入尺寸 (640 最大化GPU利用率)')
    parser.add_argument('--device', default='0', help='训练设备 (0=cuda:0/cpu)')
    parser.add_argument('--workers', type=int, default=4,
                        help='数据加载线程数 (4 在 batch=16 下安全)')
    parser.add_argument('--pretrained', default='yolo11n.pt',
                        help='预训练权重 (yolo11n.pt/yolov8n.pt/yolov8s.pt)')
    parser.add_argument('--fraction', type=float, default=1.0,
                        help='使用数据比例 (0.1=10% 快速验证, 1.0=全部)')
    args = parser.parse_args()

    train(
        data_yaml=args.data,
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        device=args.device,
        pretrained=args.pretrained,
        fraction=args.fraction,
        workers=args.workers,
        name=args.name,
    )
