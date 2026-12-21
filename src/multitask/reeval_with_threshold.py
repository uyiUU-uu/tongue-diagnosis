# -*- coding: utf-8 -*-
"""
阈值优化后的重新评估脚本

使用优化后的齿痕阈值 (0.37) 和裂纹阈值 (0.58)，
在验证集上重新评估所有任务的指标。

用法:
    python -m src.multitask.reeval_with_threshold --backbone b0 --img-size 300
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
from src.multitask.prediction import TASK_THRESHOLDS, probabilities_from_logits


TASK_LABELS = {
    'color':  {0: 'crimson', 1: 'red', 2: 'white'},
    'coated': {0: 'nocoated', 1: 'white', 2: 'yellow'},
    'crack':  {0: 'crack', 1: 'normal'},
    'indent': {0: 'indentation', 1: 'normal'},
}

INDENT_THRESHOLD = TASK_THRESHOLDS['indent']
CRACK_THRESHOLD = TASK_THRESHOLDS['crack']


def collect_predictions(model, val_loader, device, task_names, use_tta=False):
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


def predict_with_threshold(probs, task_name, threshold=None):
    """
    根据任务类型选择预测策略：
    - 二分类任务 (crack, indent): 如果提供了阈值，用阈值判断正例
    - 多分类任务: argmax
    """
    n_classes = probs.shape[1]

    if threshold is not None and n_classes == 2:
        positive_class = 0
        probs_pos = probs[:, positive_class]
        preds = np.where(probs_pos > threshold, positive_class, 1 - positive_class)
        return preds
    else:
        return np.argmax(probs, axis=1)


def compute_metrics(preds, labels, class_names):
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
    n = len(class_names)
    header = "".join("{:>12}".format(n) for n in class_names)
    print("              Pred-> / True  " + header)
    for i in range(n):
        row = "{:<16}".format(class_names[i])
        for j in range(n):
            row += "{:>12}".format(cm[i][j])
        print(row)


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

    _, val_dataset = group_split(full_dataset, args.val_ratio, seed=args.val_seed)
    print("Test set size: {} (group split)".format(len(val_dataset)))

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
        raise ValueError('Re-evaluation val-seed differs from checkpoint training split')
    model = create_multitask_model(backbone_name=args.backbone).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    print("Loaded best model: epoch={}, best_acc={:.1%}".format(
        checkpoint.get('epoch', -1) + 1, checkpoint.get('best_acc', 0.0)))

    class_name_map = {}
    for name in task_names:
        ci = full_dataset.reverse_indices[name]
        class_name_map[name] = {v: k for k, v in ci.items()}

    # 阈值配置
    threshold_config = {
        'indent': INDENT_THRESHOLD,
        'crack': CRACK_THRESHOLD,
        'color': None,
        'coated': None,
    }

    print("\nThreshold config:")
    for name, t in threshold_config.items():
        if t is not None:
            print("  {}: threshold={:.2f} (optimized)".format(name, t))
        else:
            print("  {}: argmax (default)".format(name))

    for use_tta in [True]:
        tag = "TTA" if use_tta else "Standard"
        print("\n" + "=" * 70)
        print("Re-evaluation with optimized thresholds ({})".format(tag))
        print("=" * 70)

        all_probs, all_labels = collect_predictions(
            model, val_loader, device, task_names, use_tta=use_tta)

        all_metrics_old = {}
        all_metrics_new = {}
        all_accs_old = []
        all_accs_new = []

        for name in task_names:
            task_probs = all_probs[name]
            task_labels = all_labels[name]
            mask = task_labels >= 0
            task_probs = task_probs[mask]
            task_labels = task_labels[mask]

            if len(task_labels) == 0:
                continue

            class_names = list(class_name_map[name].values())

            # 原始 (argmax, threshold=0.5)
            preds_old = np.argmax(task_probs, axis=1)
            metrics_old = compute_metrics(preds_old, task_labels, class_names)
            all_metrics_old[name] = metrics_old
            all_accs_old.append(metrics_old['accuracy'])

            # 优化后 (自定义阈值)
            preds_new = predict_with_threshold(
                task_probs, name, threshold_config.get(name))
            metrics_new = compute_metrics(preds_new, task_labels, class_names)
            all_metrics_new[name] = metrics_new
            all_accs_new.append(metrics_new['accuracy'])

            changed = threshold_config.get(name) is not None
            label = "OPTIMIZED" if changed else "same"

            print("\n[{}] {} (threshold={})".format(
                name, label,
                "{:.2f}".format(threshold_config[name]) if changed else "0.50 (argmax)"))

            print("  Before -> Acc={:.2%} P={:.2%} R={:.2%} F1={:.2%}".format(
                metrics_old['accuracy'], metrics_old['macro_precision'],
                metrics_old['macro_recall'], metrics_old['macro_f1']))
            print("  After  -> Acc={:.2%} P={:.2%} R={:.2%} F1={:.2%}".format(
                metrics_new['accuracy'], metrics_new['macro_precision'],
                metrics_new['macro_recall'], metrics_new['macro_f1']))

            for idx, cname in class_name_map[name].items():
                pc_old = metrics_old['per_class'][idx]
                pc_new = metrics_new['per_class'][idx]
                print("    {}: P={:.2%}->{:.2%} R={:.2%}->{:.2%} F1={:.2%}->{:.2%} (n={})".format(
                    cname, pc_old['precision'], pc_new['precision'],
                    pc_old['recall'], pc_new['recall'],
                    pc_old['f1'], pc_new['f1'], pc_new['support']))

            print("  Confusion Matrix (after):")
            print_confusion_matrix(metrics_new['confusion_matrix'], class_names)

        avg_old = np.mean(all_accs_old) if all_accs_old else 0.0
        avg_new = np.mean(all_accs_new) if all_accs_new else 0.0

        print("\n" + "-" * 70)
        print("Comparison Summary")
        print("-" * 70)
        print("{:<12} {:>10} {:>10} {:>10} {:>10} {:>10}".format(
            "Task", "Old Acc", "New Acc", "Old F1", "New F1", "Delta Acc"))
        for name in task_names:
            if name not in all_metrics_old:
                continue
            o = all_metrics_old[name]
            n = all_metrics_new[name]
            print("{:<12} {:>10.2%} {:>10.2%} {:>10.2%} {:>10.2%} {:>10.2%}".format(
                name, o['accuracy'], n['accuracy'],
                o['macro_f1'], n['macro_f1'],
                n['accuracy'] - o['accuracy']))
        print("{:<12} {:>10.2%} {:>10.2%} {:>10.2%} {:>10.2%} {:>10.2%}".format(
            "Average", avg_old, avg_new,
            np.mean([m['macro_f1'] for m in all_metrics_old.values()]),
            np.mean([m['macro_f1'] for m in all_metrics_new.values()]),
            avg_new - avg_old))

        # 保存报告
        report = {
            'thresholds': {k: v for k, v in threshold_config.items() if v is not None},
            'results': {
                name: {
                    'before': {'accuracy': float(m_old['accuracy']),
                               'macro_f1': float(m_old['macro_f1'])},
                    'after': {'accuracy': float(m_new['accuracy']),
                             'macro_f1': float(m_new['macro_f1'])},
                }
                for name, (m_old, m_new) in zip(
                    task_names,
                    [(all_metrics_old[n], all_metrics_new[n]) for n in task_names
                     if n in all_metrics_old])
            },
            'avg_before': float(avg_old),
            'avg_after': float(avg_new),
        }
        report_path = os.path.join(weights_dir, 'reeval_report.json')
        with open(report_path, 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        print("\nReport saved: {}".format(report_path))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Re-evaluate with optimized thresholds")
    parser.add_argument('--val-seed', type=int, default=42)
    parser.add_argument('--backbone', type=str, default='b0', choices=['b0', 'b1', 'b2', 'b3'])
    parser.add_argument('--img-size', type=int, default=300)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--val-ratio', type=float, default=0.2)
    args = parser.parse_args()
    main(args)
