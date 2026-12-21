# -*- coding: utf-8 -*-
"""
多任务舌诊模型测试评估脚本

用最佳模型权重在验证集上进行全面评估：
  - 各任务准确率
  - Precision / Recall / F1-Score
  - 混淆矩阵
  - TTA (测试时增强) 对比

用法:
    python -m src.multitask.test_eval
    python -m src.multitask.test_eval --backbone b0 --img-size 300
"""
import os
import json
import argparse
import numpy as np
import torch
from torch.utils.data import DataLoader
from PIL import Image

from src.multitask.model import create_multitask_model
from src.multitask.dataset import MultiTaskTongueDataset, TASK_CONFIGS
from src.multitask.train import group_split
from src.utils.transforms import TONGUE_MEAN, TONGUE_STD
from src.multitask.prediction import (
    TASK_THRESHOLDS, probabilities_from_logits, classes_from_probabilities,
)


def evaluate_model(model, val_loader, device, task_names, use_tta=False,
                   use_thresholds=True, thresholds=None):
    """评估模型，返回各任务的预测和真实标签"""
    model.eval()
    results = {name: {'preds': [], 'labels': []} for name in task_names}

    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(device)

            if use_tta:
                outputs_orig = model(images)
                images_flip = torch.flip(images, dims=[3])
                outputs_flip = model(images_flip)
                outputs = {}
                for name in task_names:
                    outputs[name] = probabilities_from_logits(outputs_orig[name], outputs_flip[name])
            else:
                outputs = {name: probabilities_from_logits(logits)
                           for name, logits in model(images).items()}

            for name in task_names:
                # 原写法 `if labels[name].sum() < 0: continue` 会整批丢弃：
                # labels 中 -1 表示该图没有这个任务的标注，只要无效样本数超过有效标签之和，
                # 整批就不参与评估 —— 实测 color 只统计到 530/1381 张，评估集被严重偏置
                mask = labels[name] >= 0
                if mask.sum() == 0:
                    continue
                pred = classes_from_probabilities(name, outputs[name], use_thresholds=use_thresholds)
                if thresholds is not None and name in thresholds:
                    pred = torch.where(outputs[name][:, 0] > thresholds[name], 0, 1)
                results[name]['preds'].extend(pred[mask].cpu().numpy().tolist())
                results[name]['labels'].extend(labels[name][mask].numpy().tolist())

    return results


def compute_metrics(preds, labels, class_names):
    """计算准确率、Precision、Recall、F1"""
    preds = np.array(preds)
    labels = np.array(labels)
    n_classes = len(class_names)

    acc = (preds == labels).mean()

    per_class = {}
    for i in range(n_classes):
        tp = ((preds == i) & (labels == i)).sum()
        fp = ((preds == i) & (labels != i)).sum()
        fn = ((preds != i) & (labels == i)).sum()
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        per_class[i] = {
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'support': int((labels == i).sum()),
        }

    macro_p = np.mean([per_class[i]['precision'] for i in range(n_classes)])
    macro_r = np.mean([per_class[i]['recall'] for i in range(n_classes)])
    macro_f1 = np.mean([per_class[i]['f1'] for i in range(n_classes)])

    confusion = np.zeros((n_classes, n_classes), dtype=int)
    for p, l in zip(preds, labels):
        confusion[l][p] += 1

    return {
        'accuracy': acc,
        'per_class': per_class,
        'macro_precision': macro_p,
        'macro_recall': macro_r,
        'macro_f1': macro_f1,
        'confusion_matrix': confusion,
    }


def print_confusion_matrix(cm, class_names):
    """打印混淆矩阵"""
    n = len(class_names)
    header = "".join("{:>12}".format(n) for n in class_names)
    print("              Pred-> / True  " + header)
    for i in range(n):
        row = "{:<16}".format(class_names[i])
        for j in range(n):
            row += "{:>12}".format(cm[i][j])
        print(row)


def resolve_validation_seed(checkpoint, requested_seed=None):
    """New checkpoints record val_seed; old checkpoints used seed, then 42."""
    recorded_seed = checkpoint.get('val_seed', checkpoint.get('seed', 42))
    seed = recorded_seed if requested_seed is None else requested_seed
    if 'val_seed' in checkpoint and seed != checkpoint['val_seed']:
        raise ValueError('Evaluation val-seed differs from checkpoint training split')
    return seed


def main(args):
    device = torch.device(args.device if args.device != 'auto' else
                          ('cuda:0' if torch.cuda.is_available() else 'cpu'))
    print("Device: {}".format(device))

    project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

    weights_dir = os.path.join(project_root, 'weights', 'multitask')
    if args.weights:
        best_path = args.weights if os.path.isabs(args.weights) \
            else os.path.join(weights_dir, args.weights)
    else:
        best_path = os.path.join(weights_dir, 'best_multitask.pth')
    if not os.path.exists(best_path):
        print("ERROR: Best model not found at {}".format(best_path))
        return
    from src.utils.training_manifest import load_training_checkpoint
    checkpoint = load_training_checkpoint(best_path, map_location=device)
    val_seed = resolve_validation_seed(checkpoint, args.val_seed)

    full_dataset = MultiTaskTongueDataset(
        img_size=args.img_size,
        augment=False,
        project_root=project_root,
        manifest_path=getattr(args, 'manifest', None),
    )
    task_names = full_dataset.task_names

    # 必须与训练保持同一套源图分组划分，防止增强副本跨 train/val 泄漏。
    # 评估使用训练记录的 val_seed，与模型初始化 seed 独立；三种子实验固定 val_seed。
    # 旧检查点缺少 val_seed 时回退到记录的 seed；两者都缺失时回退到 42。
    thresholds = None
    split = getattr(args, 'split', 'val')
    if full_dataset.manifest_sha256:
        val_seed = full_dataset.manifest_seed
        args.val_ratio = full_dataset.manifest_val_ratio
        from src.utils.training_manifest import check_checkpoint_manifest
        check_checkpoint_manifest(checkpoint, full_dataset.manifest_sha256,
                                  img_size=args.img_size, backbone=args.backbone)
        from torch.utils.data import Subset
        val_dataset = Subset(full_dataset, full_dataset.split_indices[split])
    else:
        if split == 'test':
            raise ValueError('Independent test evaluation requires a frozen manifest')
        _, val_dataset = group_split(full_dataset, args.val_ratio, seed=val_seed)
    if getattr(args, 'thresholds', None):
        import hashlib
        calibration = json.loads(open(args.thresholds, encoding='utf-8').read())
        if calibration['manifest_sha256'] != full_dataset.manifest_sha256:
            raise ValueError('Threshold calibration manifest differs')
        with open(best_path, 'rb') as stream:
            weight_digest = hashlib.sha256(stream.read()).hexdigest()
        if calibration['weights_sha256'] != weight_digest:
            raise ValueError('Threshold calibration belongs to different weights')
        thresholds = calibration['thresholds']
    print("Test (val) set size: {} (group split, 同源不跨集)".format(len(val_dataset)))

    val_loader = DataLoader(
        val_dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers if device.type == 'cuda' else 0,
        pin_memory=device.type == 'cuda',
        collate_fn=full_dataset.collate_fn
    )

    model = create_multitask_model(backbone_name=args.backbone).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    best_epoch = checkpoint.get('epoch', -1)
    best_acc = checkpoint.get('best_acc', 0.0)
    print("Loaded best model: epoch={}, best_acc={:.1%}".format(best_epoch + 1, best_acc))

    class_name_map = {}
    for name in task_names:
        ci = full_dataset.reverse_indices[name]
        class_name_map[name] = {v: k for k, v in ci.items()}

    print("\n" + "=" * 60)
    print("Standard Evaluation (no TTA)")
    print("=" * 60)
    results = evaluate_model(model, val_loader, device, task_names, use_tta=False, thresholds=thresholds)

    all_metrics = {}
    all_accs = []
    for name in task_names:
        r = results[name]
        if len(r['preds']) == 0:
            print("\n[{}] No samples to evaluate".format(name))
            continue
        metrics = compute_metrics(r['preds'], r['labels'], list(class_name_map[name].values()))
        all_metrics[name] = metrics
        all_accs.append(metrics['accuracy'])
        print("\n[{}] Accuracy: {:.2%}".format(name, metrics['accuracy']))
        print("  Macro Precision: {:.2%} | Macro Recall: {:.2%} | Macro F1: {:.2%}".format(
            metrics['macro_precision'], metrics['macro_recall'], metrics['macro_f1']))
        for idx, cname in class_name_map[name].items():
            pc = metrics['per_class'][idx]
            print("    {}: P={:.2%} R={:.2%} F1={:.2%} (n={})".format(
                cname, pc['precision'], pc['recall'], pc['f1'], pc['support']))
        print("  Confusion Matrix:")
        print_confusion_matrix(metrics['confusion_matrix'], list(class_name_map[name].values()))

    avg_acc = np.mean(all_accs) if all_accs else 0.0
    print("\n>>> Average Accuracy: {:.2%} <<<".format(avg_acc))

    print("\n" + "=" * 60)
    print("TTA Evaluation (horizontal flip)")
    print("=" * 60)
    results_tta = evaluate_model(model, val_loader, device, task_names, use_tta=True, thresholds=thresholds)

    all_metrics_tta = {}
    all_accs_tta = []
    for name in task_names:
        r = results_tta[name]
        if len(r['preds']) == 0:
            continue
        metrics = compute_metrics(r['preds'], r['labels'], list(class_name_map[name].values()))
        all_metrics_tta[name] = metrics
        all_accs_tta.append(metrics['accuracy'])
        print("\n[{}] Accuracy: {:.2%} (TTA)".format(name, metrics['accuracy']))
        print("  Macro Precision: {:.2%} | Macro Recall: {:.2%} | Macro F1: {:.2%}".format(
            metrics['macro_precision'], metrics['macro_recall'], metrics['macro_f1']))
        for idx, cname in class_name_map[name].items():
            pc = metrics['per_class'][idx]
            print("    {}: P={:.2%} R={:.2%} F1={:.2%} (n={})".format(
                cname, pc['precision'], pc['recall'], pc['f1'], pc['support']))
        print("  Confusion Matrix:")
        print_confusion_matrix(metrics['confusion_matrix'], list(class_name_map[name].values()))

    avg_acc_tta = np.mean(all_accs_tta) if all_accs_tta else 0.0
    print("\n>>> TTA Average Accuracy: {:.2%} <<<".format(avg_acc_tta))

    print("\n" + "=" * 60)
    print("Comparison Summary")
    print("=" * 60)
    print("{:<12} {:>12} {:>12} {:>12}".format("Task", "Standard", "TTA", "Delta"))
    for name in task_names:
        std_acc = all_metrics.get(name, {}).get('accuracy', 0.0)
        tta_acc = all_metrics_tta.get(name, {}).get('accuracy', 0.0)
        delta = tta_acc - std_acc
        print("{:<12} {:>12.2%} {:>12.2%} {:>12.2%}".format(name, std_acc, tta_acc, delta))
    print("{:<12} {:>12.2%} {:>12.2%} {:>12.2%}".format(
        "Average", avg_acc, avg_acc_tta, avg_acc_tta - avg_acc))

    # 报告里带上 per-class 指标与混淆矩阵，便于定位弱类别（旧版只存了 accuracy/macro_f1）
    def _pack(metrics, cm=None):
        d = {'accuracy': metrics['accuracy'], 'macro_f1': metrics['macro_f1'],
             'macro_precision': metrics['macro_precision'],
             'macro_recall': metrics['macro_recall'],
             'per_class': {str(k): v for k, v in metrics['per_class'].items()}}
        if cm is not None:
            d['confusion_matrix'] = cm
        return d

    report = {
        'manifest_sha256': full_dataset.manifest_sha256,
        'evaluation_partition': split,
        'independent_test': bool(full_dataset.manifest_sha256 and split == 'test'),
        'best_epoch': best_epoch + 1,
        'best_val_acc': best_acc,
        'split': 'frozen_manifest' if full_dataset.manifest_sha256 else 'group_split(seed={})'.format(val_seed),
        'val_seed': val_seed,
        'val_ratio': args.val_ratio,
        'decision_rules': 'softmax_tta_thresholds_v1',
        'thresholds': thresholds if thresholds is not None else TASK_THRESHOLDS,
        'weights': os.path.abspath(best_path),
        'training_seed': checkpoint.get('seed'),
        'class_names': {n: class_name_map[n] for n in task_names},
        'standard': {name: _pack(m, np.array(m['confusion_matrix']).tolist())
                     for name, m in all_metrics.items()},
        'tta': {name: _pack(m, np.array(m['confusion_matrix']).tolist())
                for name, m in all_metrics_tta.items()},
        'standard_avg_acc': avg_acc,
        'tta_avg_acc': avg_acc_tta,
    }
    report_path = os.path.join(project_root, 'weights', 'multitask', args.out)
    with open(report_path, 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print("\nReport saved: {}".format(report_path))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Multi-task tongue diagnosis model evaluation")
    parser.add_argument('--manifest')
    parser.add_argument('--split', choices=['val', 'test'], default='val')
    parser.add_argument('--thresholds', help='Validation-only calibration JSON bound to these weights')
    parser.add_argument('--backbone', type=str, default='b0', choices=['b0', 'b1', 'b2', 'b3'])
    parser.add_argument('--device', type=str, default='auto')
    parser.add_argument('--num-workers', type=int, default=0)
    parser.add_argument('--img-size', type=int, default=300)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--val-ratio', type=float, default=0.2)
    parser.add_argument('--out', type=str, default='test_report_clean.json',
                        help='报告输出文件名（默认不覆盖旧的 test_report.json）')
    parser.add_argument('--val-seed', type=int, default=None,
                        help='验证划分种子，需与训练的 val_seed 一致；默认读取权重记录，旧权重回退 seed 或 42')
    parser.add_argument('--weights', type=str, default='',
                        help='指定要评估的权重文件名（相对 weights/multitask），默认 best_multitask.pth')
    args = parser.parse_args()
    main(args)
