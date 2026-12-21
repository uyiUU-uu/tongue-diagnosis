# -*- coding: utf-8 -*-
"""
齿痕任务阈值优化脚本

在验证集上搜索最佳分类阈值，平衡 Precision 和 Recall。
将 softmax 概率阈值从 0.3 到 0.7 逐步扫描，找到使 F1 最大的阈值。

用法:
    python -m src.multitask.threshold_opt --backbone b0 --img-size 300
"""
import os
import json
import argparse
import numpy as np
import torch
from torch.utils.data import DataLoader

from src.multitask.model import create_multitask_model
from src.multitask.dataset import MultiTaskTongueDataset
from src.multitask.train import group_split
from src.utils.transforms import TONGUE_MEAN, TONGUE_STD
from src.multitask.prediction import probabilities_from_logits


def collect_predictions(model, val_loader, device, task_names, use_tta=False):
    """收集模型在验证集上的所有预测概率和真实标签"""
    model.eval()
    all_probs = {name: [] for name in task_names}
    all_labels = {name: [] for name in task_names}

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
                probs = outputs[name]
                all_probs[name].append(probs.cpu().numpy())
                all_labels[name].append(labels[name].numpy())

    for name in task_names:
        all_probs[name] = np.concatenate(all_probs[name], axis=0)
        all_labels[name] = np.concatenate(all_labels[name], axis=0)

    return all_probs, all_labels


def evaluate_threshold_binary(probs, labels, positive_class=0, threshold=0.5):
    """
    二分类阈值评估
    positive_class: 关注的正例类别索引
    threshold: 当 P(positive_class) > threshold 时预测为正例
    """
    mask = labels >= 0
    labels = labels[mask]
    probs_pos = probs[mask, positive_class]

    pred_pos = (probs_pos > threshold).astype(int)
    true_pos = (labels == positive_class).astype(int)

    tp = ((pred_pos == 1) & (true_pos == 1)).sum()
    fp = ((pred_pos == 1) & (true_pos == 0)).sum()
    fn = ((pred_pos == 0) & (true_pos == 1)).sum()
    tn = ((pred_pos == 0) & (true_pos == 0)).sum()

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    acc = (tp + tn) / (tp + fp + fn + tn)

    return {
        'threshold': threshold,
        'accuracy': acc,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'tp': int(tp), 'fp': int(fp), 'fn': int(fn), 'tn': int(tn),
    }


def sweep_threshold(probs, labels, positive_class=0, th_range=(0.30, 0.70), steps=41):
    """扫描阈值范围，找到使 F1 最大的阈值"""
    results = []
    for threshold in np.linspace(th_range[0], th_range[1], steps):
        r = evaluate_threshold_binary(probs, labels, positive_class, threshold)
        results.append(r)
    return results


def print_table(results, highlight_idx=None):
    """打印阈值扫描结果表"""
    print("{:>8} {:>8} {:>10} {:>10} {:>10} {:>10}  {:>5} {:>5} {:>5} {:>5}".format(
        "Thresh", "Acc", "Precision", "Recall", "F1", "F1_norm", "TP", "FP", "FN", "TN"))
    for i, r in enumerate(results):
        marker = " <<<" if i == highlight_idx else ""
        print("{:>8.2f} {:>8.2%} {:>10.2%} {:>10.2%} {:>10.2%}  {:>5} {:>5} {:>5} {:>5}{}".format(
            r['threshold'], r['accuracy'], r['precision'], r['recall'], r['f1'],
            "", r['tp'], r['fp'], r['fn'], r['tn'], marker))


def main(args):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print("Device: {}".format(device))

    project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

    full_dataset = MultiTaskTongueDataset(
        img_size=args.img_size,
        augment=False,
        project_root=project_root,
    )
    task_names = full_dataset.task_names

    # 与 train.py:176 保持一致：random_split 会让同源增强副本跨 train/val，阈值会在泄漏集上被调歪
    _, val_dataset = group_split(full_dataset, args.val_ratio, seed=args.val_seed)
    print("Test set size: {} (group split, 同源不跨集)".format(len(val_dataset)))

    val_loader = DataLoader(
        val_dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=4 if device.type == 'cuda' else 0,
        pin_memory=device.type == 'cuda',
        collate_fn=full_dataset.collate_fn
    )

    weights_dir = os.path.join(project_root, 'weights', 'multitask')
    best_path = os.path.join(weights_dir, 'best_multitask.pth')
    checkpoint = torch.load(best_path, map_location=device)
    if checkpoint.get('val_seed', args.val_seed) != args.val_seed:
        raise ValueError('Threshold search val-seed differs from checkpoint training split')
    model = create_multitask_model(backbone_name=args.backbone).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    print("Loaded best model: epoch={}, best_acc={:.1%}".format(
        checkpoint.get('epoch', -1) + 1, checkpoint.get('best_acc', 0.0)))

    class_name_map = {}
    for name in task_names:
        ci = full_dataset.reverse_indices[name]
        class_name_map[name] = {v: k for k, v in ci.items()}

    for use_tta in [False, True]:
        tag = "TTA" if use_tta else "Standard"
        print("\n" + "=" * 70)
        print("Threshold Optimization for indent task ({})".format(tag))
        print("=" * 70)

        all_probs, all_labels = collect_predictions(
            model, val_loader, device, task_names, use_tta=use_tta)

        # indent task: positive_class=0 (indentation)
        indent_probs = all_probs['indent']
        indent_labels = all_labels['indent']

        # 原始阈值 (0.5) 的结果
        baseline = evaluate_threshold_binary(indent_probs, indent_labels, 0, 0.5)
        print("\nBaseline (threshold=0.50):")
        print("  Accuracy={:.2%} P={:.2%} R={:.2%} F1={:.2%}".format(
            baseline['accuracy'], baseline['precision'], baseline['recall'], baseline['f1']))
        print("  TP={} FP={} FN={} TN={}".format(
            baseline['tp'], baseline['fp'], baseline['fn'], baseline['tn']))

        # 扫描阈值
        results = sweep_threshold(indent_probs, indent_labels, 0, (0.30, 0.70), 41)

        # 找到 F1 最大的阈值
        best_f1_idx = max(range(len(results)), key=lambda i: results[i]['f1'])
        best_f1_r = results[best_f1_idx]

        # 找到 Accuracy 最大的阈值
        best_acc_idx = max(range(len(results)), key=lambda i: results[i]['accuracy'])
        best_acc_r = results[best_acc_idx]

        # 找到 F1 和 Accuracy 的平衡点 (最大化 min(F1, Acc_normalized))
        # 这里用 F1 * Acc 作为综合指标
        best_combined_idx = max(range(len(results)),
                               key=lambda i: results[i]['f1'] * results[i]['accuracy'])
        best_combined_r = results[best_combined_idx]

        print("\n--- Full threshold sweep ---")
        print_table(results, best_f1_idx)

        print("\n--- Best thresholds ---")
        print("Best F1:        threshold={:.2f} -> Acc={:.2%} P={:.2%} R={:.2%} F1={:.2%}".format(
            best_f1_r['threshold'], best_f1_r['accuracy'], best_f1_r['precision'],
            best_f1_r['recall'], best_f1_r['f1']))
        print("Best Accuracy:  threshold={:.2f} -> Acc={:.2%} P={:.2%} R={:.2%} F1={:.2%}".format(
            best_acc_r['threshold'], best_acc_r['accuracy'], best_acc_r['precision'],
            best_acc_r['recall'], best_acc_r['f1']))
        print("Best Combined:  threshold={:.2f} -> Acc={:.2%} P={:.2%} R={:.2%} F1={:.2%}".format(
            best_combined_r['threshold'], best_combined_r['accuracy'], best_combined_r['precision'],
            best_combined_r['recall'], best_combined_r['f1']))

        # 也对其他任务做阈值优化（对比参考）
        print("\n--- Other tasks threshold optimization (for reference) ---")
        for name in ['color', 'coated', 'crack']:
            if name not in all_probs:
                continue
            task_probs = all_probs[name]
            task_labels = all_labels[name]
            n_classes = task_probs.shape[1]

            best_t = 0.5
            best_f1 = 0.0
            best_r = None
            # 对多类别，尝试调整每个正例类的阈值
            # 这里简化：对每个类别独立扫描，取 F1 平均
            task_best_f1 = 0
            task_best_thresh = 0.5
            task_best_metrics = None

            for threshold in np.linspace(0.30, 0.70, 41):
                # 用此阈值重新计算每个类的 P/R/F1
                # 对多分类，用 argmax 但调整概率偏置
                # 简化方案：直接评估整体准确率随阈值变化（针对关注类别）
                # 这里只对2分类的 crack 做详细分析
                pass

            # crack 是二分类
            if n_classes == 2:
                crack_results = sweep_threshold(task_probs, task_labels, 0, (0.30, 0.70), 41)
                crack_best_idx = max(range(len(crack_results)),
                                     key=lambda i: crack_results[i]['f1'])
                crack_best = crack_results[crack_best_idx]
                print("[{}] Best F1 threshold={:.2f}: Acc={:.2%} P={:.2%} R={:.2%} F1={:.2%}".format(
                    name, crack_best['threshold'], crack_best['accuracy'],
                    crack_best['precision'], crack_best['recall'], crack_best['f1']))

        # 保存最优阈值结果
        if not use_tta:
            report = {
                'task': 'indent',
                'baseline_threshold': 0.5,
                'baseline': {'accuracy': float(baseline['accuracy']),
                            'precision': float(baseline['precision']),
                            'recall': float(baseline['recall']),
                            'f1': float(baseline['f1'])},
                'best_f1': {'threshold': float(best_f1_r['threshold']),
                           'accuracy': float(best_f1_r['accuracy']),
                           'precision': float(best_f1_r['precision']),
                           'recall': float(best_f1_r['recall']),
                           'f1': float(best_f1_r['f1'])},
                'best_accuracy': {'threshold': float(best_acc_r['threshold']),
                                 'accuracy': float(best_acc_r['accuracy']),
                                 'precision': float(best_acc_r['precision']),
                                 'recall': float(best_acc_r['recall']),
                                 'f1': float(best_acc_r['f1'])},
                'best_combined': {'threshold': float(best_combined_r['threshold']),
                                 'accuracy': float(best_combined_r['accuracy']),
                                 'precision': float(best_combined_r['precision']),
                                 'recall': float(best_combined_r['recall']),
                                 'f1': float(best_combined_r['f1'])},
            }
            report_path = os.path.join(weights_dir, args.out)
            with open(report_path, 'w', encoding='utf-8') as f:
                json.dump(report, f, indent=2, ensure_ascii=False)
            print("\nReport saved: {}".format(report_path))

    print("\n" + "=" * 70)
    print("Summary")
    print("=" * 70)
    print("Recommended threshold for indent task: see Best Combined above")
    print("This threshold balances accuracy and F1 score.")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Threshold optimization for indent task")
    parser.add_argument('--val-seed', type=int, default=42)
    parser.add_argument('--backbone', type=str, default='b0', choices=['b0', 'b1', 'b2', 'b3'])
    parser.add_argument('--img-size', type=int, default=300)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--val-ratio', type=float, default=0.2)
    parser.add_argument('--out', type=str, default='threshold_report_clean.json',
                        help='报告输出文件名（默认不覆盖旧的 threshold_report.json）')
    args = parser.parse_args()
    main(args)
