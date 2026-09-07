# -*- coding: utf-8 -*-
"""
Phase 5: Mixup / CutMix 数据增强
替代 GAN，更简单更有效
"""
import numpy as np
import torch


def mixup_data(x, y_dict, alpha=0.2):
    """Mixup 增强

    Args:
        x: (B, C, H, W) 图片张量
        y_dict: {task_name: (B,)} 标签字典
        alpha: Beta 分布参数，0 表示不增强

    Returns:
        mixed_x, y_a_dict, y_b_dict, lam
    """
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1.0

    batch_size = x.size(0)
    index = torch.randperm(batch_size, device=x.device)

    mixed_x = lam * x + (1 - lam) * x[index]

    y_a_dict = {k: v for k, v in y_dict.items()}
    y_b_dict = {k: v[index] for k, v in y_dict.items()}

    return mixed_x, y_a_dict, y_b_dict, lam


def cutmix_data(x, y_dict, alpha=1.0):
    """CutMix 增强

    Args:
        x: (B, C, H, W) 图片张量
        y_dict: {task_name: (B,)} 标签字典
        alpha: Beta 分布参数

    Returns:
        mixed_x, y_a_dict, y_b_dict, lam
    """
    lam = np.random.beta(alpha, alpha) if alpha > 0 else 1.0
    batch_size = x.size(0)
    index = torch.randperm(batch_size, device=x.device)

    # 随机选择裁剪区域
    _, _, H, W = x.size()
    cut_rat = np.sqrt(1.0 - lam)
    cut_h = int(H * cut_rat)
    cut_w = int(W * cut_rat)

    cx = np.random.randint(W)
    cy = np.random.randint(H)

    x1 = np.clip(cx - cut_w // 2, 0, W)
    y1 = np.clip(cy - cut_h // 2, 0, H)
    x2 = np.clip(cx + cut_w // 2, 0, W)
    y2 = np.clip(cy + cut_h // 2, 0, H)

    mixed_x = x.clone()
    mixed_x[:, :, y1:y2, x1:x2] = x[index, :, y1:y2, x1:x2]

    # 调整 lambda 为实际裁剪比例
    lam = 1 - (x2 - x1) * (y2 - y1) / (H * W)

    y_a_dict = {k: v for k, v in y_dict.items()}
    y_b_dict = {k: v[index] for k, v in y_dict.items()}

    return mixed_x, y_a_dict, y_b_dict, lam


def mixup_criterion(criterion, outputs, y_a_dict, y_b_dict, lam):
    """Mixup/CutMix 损失计算

    L = lam * L(y_a) + (1 - lam) * L(y_b)
    """
    loss_a, dict_a = criterion(outputs, y_a_dict)
    loss_b, dict_b = criterion(outputs, y_b_dict)
    total_loss = lam * loss_a + (1 - lam) * loss_b

    merged_dict = {}
    for k in dict_a:
        merged_dict[k] = lam * dict_a.get(k, 0) + (1 - lam) * dict_b.get(k, 0)

    return total_loss, merged_dict
