# -*- coding: utf-8 -*-
"""
多任务分类模块（从 inference_service 抽取）

统一 4 任务（color/coated/crack/indent）的分类推理：
  classify(model, input_tensor, flipped_tensor=None)
    - flipped_tensor 为 None  → 单次前向（非 TTA）
    - flipped_tensor 提供     → TTA：原图 + 水平翻转 softmax 平均

消除原 _run_classification 与 _run_classification_tta 的重复实现。
"""
import torch
from src.multitask.prediction import (
    TASK_THRESHOLDS, classes_from_probabilities, probabilities_from_logits,
)

from api.schemas.responses import ClassificationResult


# ============================================================
#  任务标签映射（类别定义唯一真相源见 docs/DATASET.md）
# ============================================================

DISPLAY_MAP = {
    'color':  {'crimson': '深红舌', 'red': '淡红舌', 'white': '淡白舌'},
    'coated': {'nocoated': '无苔', 'white': '白苔', 'yellow': '黄苔'},
    'crack':  {'crack': '裂纹舌', 'normal': '无裂纹'},
    'indent': {'indentation': '齿痕舌', 'normal': '无齿痕'},
}

TASK_LABELS = {
    'color':  {0: 'crimson', 1: 'red', 2: 'white'},
    'coated': {0: 'nocoated', 1: 'white', 2: 'yellow'},
    'crack':  {0: 'crack', 1: 'normal'},
    'indent': {0: 'indentation', 1: 'normal'},
}

TASK_ORDER = ['color', 'coated', 'crack', 'indent']

# 二分类任务分类阈值（由 threshold_opt.py 扫描得到，最大化 F1）


# ============================================================
#  分类推理
# ============================================================

def predict_with_threshold(task_name, probs):
    """二分类任务使用优化阈值，多分类用 argmax"""
    return classes_from_probabilities(task_name, probs).item()


def classify(model, input_tensor, flipped_tensor=None, *, return_probabilities=False):
    """执行多任务分类

    Args:
        model: 多任务模型（返回 {task: logits}）
        input_tensor: 预处理后的输入
        flipped_tensor: 水平翻转输入。提供时做 TTA（softmax 平均 + 计算 tta_diff）
        return_probabilities: 返回原图/翻转概率供后处理复用，避免额外模型前向

    Returns:
        默认返回 {task: ClassificationResult}；return_probabilities=True 时返回
        (分类结果, 原图概率字典, 翻转概率字典)，概率已 detach 并转到 CPU。
    """
    with torch.no_grad():
        outputs_orig = model(input_tensor)
        outputs_flip = model(flipped_tensor) if flipped_tensor is not None else None

    results = {}
    original_probabilities = {}
    flipped_probabilities = {}
    for task_name in TASK_ORDER:
        if task_name not in outputs_orig:
            continue
        if outputs_flip is not None and task_name not in outputs_flip:
            continue

        logits_orig = outputs_orig[task_name].squeeze()
        probs_orig = probabilities_from_logits(logits_orig)
        if return_probabilities:
            original_probabilities[task_name] = probs_orig.detach().cpu()

        if outputs_flip is not None:
            # TTA：原图 + 翻转 softmax 平均
            logits_flip = outputs_flip[task_name].squeeze()
            probs_flip = probabilities_from_logits(logits_flip)
            probs = (probs_orig + probs_flip) / 2.0
            if return_probabilities:
                flipped_probabilities[task_name] = probs_flip.detach().cpu()
            tta_diff = round(float((probs_orig - probs_flip).abs().max().item()), 4)
        else:
            probs = probs_orig
            tta_diff = 0.0

        pred_class = predict_with_threshold(task_name, probs)
        raw_name = TASK_LABELS[task_name].get(pred_class, str(pred_class))
        display_name = DISPLAY_MAP[task_name].get(raw_name, raw_name)
        prob = probs[pred_class].item()

        cr = ClassificationResult(
            name=display_name,
            name_raw=raw_name,
            probability=prob,
            probs=[round(float(p), 4) for p in probs.cpu().tolist()],
            tta_diff=tta_diff,
        )
        results[task_name] = cr

    if return_probabilities:
        return results, original_probabilities, flipped_probabilities
    return results
