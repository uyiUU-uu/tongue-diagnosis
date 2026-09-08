# -*- coding: utf-8 -*-
"""
Phase 2.4: 多任务训练脚本

用法:
    python -m src.multitask.train
    python -m src.multitask.train --epochs 100 --batch-size 16 --lr 0.001
    python -m src.multitask.train --no-uncertainty-weighting --label-smoothing 0.05
"""
import os
import math
import argparse
import random
import numpy as np
from collections import defaultdict

import torch
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torch.utils.tensorboard import SummaryWriter

from src.multitask.model import create_multitask_model
from src.multitask.dataset import MultiTaskTongueDataset, TASK_CONFIGS
from src.multitask.loss import MultiTaskLoss
from src.utils.augment import mixup_data, cutmix_data, mixup_criterion


def _source_key(fname):
    """提取源图标识（用于按源图分组划分，防同源增强副本跨 train/val 泄漏）

    命名约定:
      'sx_0001__aug1.jpg'  → 'sx_0001'   （新格式：增强副本带源图前缀）
      'sx_0001.jpg'        → 'sx_0001'   （原始图本身）
      'aug_123456.jpg'     → None        （旧格式：无源图信息，无法归组）
    """
    stem = os.path.splitext(fname)[0]
    if '__aug' in stem:
        return stem.split('__aug')[0]
    if stem.startswith('aug_'):
        return None  # 旧格式增强副本，无法识别源图
    return stem


def group_split(dataset, val_ratio, seed):
    """按「源图」分组划分 train/val（替代 random_split）

    random_split 按文件随机划分，会让同一张源图的增强副本同时落进
    train 和 val，导致验证集泄漏、准确率虚高。本函数保证：
      - 同源图（原始图 + 其所有增强副本）整体只进 train 或 val 之一
      - 旧格式 aug_ 副本（无法识别源图）一律归 train，保证 val 干净
      - 验证集按「源图组」抽样，占比约等于 val_ratio
    """
    file_list = dataset.get_file_list()
    groups = defaultdict(list)   # 源图 key -> [idx, ...]
    legacy_train = []            # 旧格式 aug_ 副本（无法归组，全进 train）

    for idx, fname in enumerate(file_list):
        key = _source_key(fname)
        if key is None:
            legacy_train.append(idx)
        else:
            groups[key].append(idx)

    keys = list(groups.keys())
    rng = random.Random(seed)
    rng.shuffle(keys)
    n_val = max(1, int(len(keys) * val_ratio))
    val_keys = set(keys[:n_val])

    train_idx = list(legacy_train)
    val_idx = []
    for k in keys:
        (val_idx if k in val_keys else train_idx).extend(groups[k])

    print("Group split: {} source groups -> {} train-groups / {} val-groups | "
          "{} train-samples / {} val-samples (legacy aug in train: {})".format(
              len(keys), len(keys) - n_val, n_val,
              len(train_idx), len(val_idx), len(legacy_train)))
    return Subset(dataset, train_idx), Subset(dataset, val_idx)


def _safe_torch_save(state, path, retries=4, delay=1.5):
    """带重试的权重保存（保存失败不中断训练）

    20MB 权重文件写入时可能被杀毒软件/系统索引短暂锁定，导致
    'open file failed with error code 5'（Windows 访问被拒绝）。
    原代码无容错，一次失败即崩溃退出、训练前功尽弃。
    """
    import time
    for i in range(retries):
        try:
            torch.save(state, path)
            return True
        except (OSError, RuntimeError) as e:
            if i == retries - 1:
                print("  [warn] 权重保存失败（重试 {} 次后放弃）: {}".format(retries, path))
                print("         {}".format(e))
                return False
            time.sleep(delay)
    return False


def evaluate(model, val_loader, device, task_names):
    """评估各任务准确率"""
    model.eval()
    correct = {name: 0 for name in task_names}
    total = {name: 0 for name in task_names}

    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(device)
            outputs = model(images)

            for name in task_names:
                if labels[name].sum() < 0:  # 全是 -1
                    continue
                mask = labels[name] >= 0
                if mask.sum() == 0:
                    continue
                pred = torch.argmax(outputs[name], dim=1)
                correct[name] += (pred[mask].cpu() == labels[name][mask]).sum().item()
                total[name] += mask.sum().item()

    accs = {}
    for name in task_names:
        accs[name] = correct[name] / max(total[name], 1)
    return accs


def train(args):
    if args.device == "auto":
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print("Device: {}".format(device))

    # GPU 加速优化
    if device.type == 'cuda':
        torch.backends.cudnn.benchmark = True
        print("cudnn.benchmark enabled")
    use_amp = device.type == 'cuda'
    scaler = torch.amp.GradScaler('cuda') if use_amp else None

    project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

    # 数据集
    full_dataset = MultiTaskTongueDataset(
        img_size=args.img_size,
        augment=True,
        project_root=project_root,
    )

    task_names = full_dataset.task_names
    print("Tasks: {}".format(task_names))

    if len(full_dataset) == 0:
        print("ERROR: No data found. Please check data directories.")
        return

    # 按源图分组划分 train/val（防同源增强副本泄漏，见 group_split 说明）
    train_dataset, val_dataset = group_split(full_dataset, args.val_ratio, seed=42)

    num_workers = args.num_workers if device.type == 'cuda' else 0
    pin_memory = device.type == 'cuda'
    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=pin_memory,
        persistent_workers=num_workers > 0,
        collate_fn=full_dataset.collate_fn
    )
    val_loader = DataLoader(
        val_dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=pin_memory,
        persistent_workers=num_workers > 0,
        collate_fn=full_dataset.collate_fn
    )

    print("Train: {} | Val: {}".format(len(train_dataset), len(val_dataset)))

    # 模型
    model = create_multitask_model(backbone_name=args.backbone).to(device)

    # 加载预训练权重（仅 B0 有预训练文件）
    if args.backbone == 'b0':
        pretrained_path = os.path.join(project_root, 'weights', 'pretrained', 'efficientnetb0.pth')
        if os.path.exists(pretrained_path):
            model.load_pretrained_backbone(pretrained_path, device=str(device))
    else:
        print("[Train] backbone={}, 跳过预训练权重加载（需从零训练或单独获取 B{} 预训练权重）".format(
            args.backbone, args.backbone.upper()))

    # 计算各类别的样本数，用于类别平衡
    class_weights = {}
    for name in task_names:
        cfg = full_dataset.task_configs[name]
        ci_path = os.path.join(project_root, cfg['class_indices'])
        class_indices = full_dataset.task_file_labels[name]
        num_classes = len(full_dataset.reverse_indices[name])
        counts = torch.zeros(num_classes, dtype=torch.float32)
        for label in class_indices.values():
            if label >= 0:
                counts[label] += 1
        # 逆频率权重: w = total / (num_classes * count)
        counts = counts.clamp(min=1)
        weights = counts.sum() / (num_classes * counts)
        # 限制权重范围避免极端值
        weights = weights.clamp(min=0.1, max=10.0)
        class_weights[name] = weights
        print("  {} class weights: {}".format(name, ["{:.2f}".format(w) for w in weights.tolist()]))

    # 损失函数（默认启用类别加权 + Focal Loss）
    use_class_weights = args.class_weighted_loss or args.focal_loss
    criterion = MultiTaskLoss(
        task_names=task_names,
        use_uncertainty_weighting=not args.no_uncertainty_weighting,
        label_smoothing=args.label_smoothing,
        class_weights=class_weights if use_class_weights else None,
        use_focal_loss=args.focal_loss,
        focal_alpha=args.focal_alpha,
        focal_gamma=args.focal_gamma,
    ).to(device)

    # 优化器: 模型参数 + 损失函数的可学习参数 (log_vars)
    all_params = list(model.parameters()) + list(criterion.parameters())
    optimizer = optim.AdamW(all_params, lr=args.lr, weight_decay=1e-4)
    # 学习率预热: 前 warmup_epochs 线性升温, 再余弦退火
    warmup_epochs = min(5, max(1, args.epochs // 10))
    warmup_scheduler = optim.lr_scheduler.LinearLR(
        optimizer, start_factor=0.01, total_iters=warmup_epochs)
    cosine_scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs - warmup_epochs, eta_min=args.lr * 0.01)
    scheduler = optim.lr_scheduler.SequentialLR(
        optimizer, [warmup_scheduler, cosine_scheduler], milestones=[warmup_epochs])

    # TensorBoard
    tb_dir = os.path.join('runs', 'multitask')
    os.makedirs(tb_dir, exist_ok=True)
    tb_writer = SummaryWriter(tb_dir)

    # 权重保存
    weights_dir = os.path.join(project_root, 'weights', 'multitask')
    os.makedirs(weights_dir, exist_ok=True)

    best_avg_acc = 0.0
    no_improve_count = 0
    patience = args.patience

    for epoch in range(args.epochs):
        # --- 训练 ---
        model.train()
        epoch_loss = 0.0
        n_batches = 0
        task_loss_sum = {name: 0.0 for name in task_names}

        for images, labels in train_loader:
            images = images.to(device, non_blocking=True)
            labels = {k: v.to(device, non_blocking=True) for k, v in labels.items()}

            optimizer.zero_grad()

            # Mixup / CutMix 增强
            use_mixup = False
            use_cutmix = False
            if args.mixup_alpha > 0 or args.cutmix_alpha > 0:
                r = np.random.random()
                if args.mixup_alpha > 0 and r < 0.5:
                    use_mixup = True
                elif args.cutmix_alpha > 0 and r >= 0.5:
                    use_cutmix = True

            if use_mixup:
                images, y_a, y_b, lam = mixup_data(images, labels, alpha=args.mixup_alpha)
                with torch.amp.autocast('cuda', enabled=use_amp):
                    outputs = model(images)
                    fa, fb, fo = {}, {}, {}
                    for name in task_names:
                        mask_a = y_a[name] >= 0
                        mask_b = y_b[name] >= 0
                        if mask_a.sum() > 0:
                            fa[name] = y_a[name][mask_a]
                            fo[name] = outputs[name][mask_a]
                        if mask_b.sum() > 0:
                            fb[name] = y_b[name][mask_b]
                    if fo:
                        loss, loss_dict = mixup_criterion(criterion, fo, fa, fb, lam)
                if fo:
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    scaler.step(optimizer)
                    scaler.update()
            elif use_cutmix:
                images, y_a, y_b, lam = cutmix_data(images, labels, alpha=args.cutmix_alpha)
                with torch.amp.autocast('cuda', enabled=use_amp):
                    outputs = model(images)
                    fa, fb, fo = {}, {}, {}
                    for name in task_names:
                        mask_a = y_a[name] >= 0
                        mask_b = y_b[name] >= 0
                        if mask_a.sum() > 0:
                            fa[name] = y_a[name][mask_a]
                            fo[name] = outputs[name][mask_a]
                        if mask_b.sum() > 0:
                            fb[name] = y_b[name][mask_b]
                    if fo:
                        loss, loss_dict = mixup_criterion(criterion, fo, fa, fb, lam)
                if fo:
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    scaler.step(optimizer)
                    scaler.update()
            else:
                with torch.amp.autocast('cuda', enabled=use_amp):
                    outputs = model(images)
                    filtered_targets = {}
                    filtered_outputs = {}
                    for name in task_names:
                        mask = labels[name] >= 0
                        if mask.sum() > 0:
                            filtered_targets[name] = labels[name][mask]
                            filtered_outputs[name] = outputs[name][mask]
                    if not filtered_outputs:
                        continue
                    loss, loss_dict = criterion(filtered_outputs, filtered_targets)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()

            epoch_loss += loss.item()
            n_batches += 1
            for name in task_names:
                if name in loss_dict:
                    task_loss_sum[name] += loss_dict[name]

        scheduler.step()

        avg_loss = epoch_loss / max(n_batches, 1)

        # --- 验证 ---
        accs = evaluate(model, val_loader, device, task_names)
        avg_acc = sum(accs.values()) / len(accs)

        # 打印
        acc_str = " | ".join(["{}: {:.1%}".format(name, accs[name]) for name in task_names])
        print("[Epoch {}/{}] Loss: {:.4f} | {}".format(
            epoch + 1, args.epochs, avg_loss, acc_str))

        # 打印任务权重（如果使用 uncertainty weighting）
        if not args.no_uncertainty_weighting:
            weights_str = " | ".join([
                "{}: {:.3f}".format(name, torch.exp(-criterion.log_vars[name]).item())
                for name in task_names
            ])
            print("  Task weights: {}".format(weights_str))

        # TensorBoard 记录
        tb_writer.add_scalar('train/total_loss', avg_loss, epoch)
        for name in task_names:
            tb_writer.add_scalar('train/loss_{}'.format(name), task_loss_sum[name] / max(n_batches, 1), epoch)
            tb_writer.add_scalar('val/acc_{}'.format(name), accs[name], epoch)
            if not args.no_uncertainty_weighting:
                tb_writer.add_scalar('weights/{}'.format(name), torch.exp(-criterion.log_vars[name]).item(), epoch)

        tb_writer.add_scalar('val/avg_acc', avg_acc, epoch)

        # 保存最优模型
        if avg_acc > best_avg_acc:
            best_avg_acc = avg_acc
            no_improve_count = 0
            _safe_torch_save({
                'model_state_dict': model.state_dict(),
                'epoch': epoch,
                'best_acc': best_avg_acc,
                'task_names': task_names,
            }, os.path.join(weights_dir, 'best_multitask.pth'))
            print("  -> New best avg acc: {:.1%}".format(best_avg_acc))
        else:
            no_improve_count += 1
            if no_improve_count >= patience:
                print("Early stopping at epoch {} (no improvement for {} epochs)".format(epoch + 1, patience))
                break

        # 定期保存
        if (epoch + 1) % 10 == 0:
            _safe_torch_save({
                'model_state_dict': model.state_dict(),
                'epoch': epoch,
                'task_names': task_names,
            }, os.path.join(weights_dir, 'multitask_epoch_{}.pth'.format(epoch + 1)))

    # 保存最终模型
    _safe_torch_save({
        'model_state_dict': model.state_dict(),
        'epoch': args.epochs,
        'task_names': task_names,
    }, os.path.join(weights_dir, 'final_multitask.pth'))

    print("\nTraining complete. Best avg acc: {:.1%}".format(best_avg_acc))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="多任务舌诊模型训练")
    parser.add_argument('--img-size', type=int, default=300)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--epochs', type=int, default=80)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--val-ratio', type=float, default=0.2)
    parser.add_argument('--label-smoothing', type=float, default=0.05)
    parser.add_argument('--no-uncertainty-weighting', action='store_true', help='禁用动态任务权重')
    parser.add_argument('--mixup-alpha', type=float, default=0.2, help='Mixup alpha (0=禁用)')
    parser.add_argument('--cutmix-alpha', type=float, default=0.0, help='CutMix alpha (0=禁用, 建议与mixup二选一)')
    parser.add_argument('--class-weighted-loss', action='store_true', default=True, help='启用类别加权损失（默认开启）')
    parser.add_argument('--focal-loss', action='store_true', default=True, help='启用 Focal Loss（默认开启，应对类别不平衡）')
    parser.add_argument('--focal-alpha', type=float, default=0.25, help='Focal Loss alpha')
    parser.add_argument('--focal-gamma', type=float, default=2.0, help='Focal Loss gamma')
    parser.add_argument('--backbone', type=str, default='b0', choices=['b0', 'b1', 'b2', 'b3'], help='EfficientNet backbone')
    parser.add_argument('--num-workers', type=int, default=4, help='DataLoader 工作进程数（GPU 建议 4-8）')
    parser.add_argument('--patience', type=int, default=15, help='早停耐心值（连续N轮无提升则停止）')
    parser.add_argument('--device', type=str, default='auto', help='训练设备: auto/cpu/cuda:0')
    args = parser.parse_args()
    train(args)
