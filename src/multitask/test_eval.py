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
from torch.utils.data import DataLoader, random_split
from torchvision import transforms
from PIL import Image

from src.multitask.model import create_multitask_model
from src.multitask.dataset import MultiTaskTongueDataset, TASK_CONFIGS
from src.utils.transforms import TONGUE_MEAN, TONGUE_STD


def evaluate_model(model, val_loader, device, task_names, use_tta=False):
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
                    outputs[name] = (outputs_orig[name] + outputs_flip[name]) / 2.0
            else:
                outputs = model(images)

            for name in task_names:
                if labels[name].sum() < 0:
                    continue
                mask = labels[name] >= 0
                if mask.sum() == 0:
                    continue
                pred = torch.argmax(outputs[name], dim=1)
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

    val_size = int(len(full_dataset) * args.val_ratio)
    train_size = len(full_dataset) - val_size
    _, val_dataset = random_split(
        full_dataset, [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )
    print("Test (val) set size: {}".format(val_size))

    val_loader = DataLoader(
        val_dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=4 if device.type == 'cuda' else 0,
        pin_memory=device.type == 'cuda',
        collate_fn=full_dataset.collate_fn
    )

    weights_dir = os.path.join(project_root, 'weights', 'multitask')
    best_path = os.path.join(weights_dir, 'best_multitask.pth')
    if not os.path.exists(best_path):
        print("ERROR: Best model not found at {}".format(best_path))
        return

    checkpoint = torch.load(best_path, map_location=device)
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
    results = evaluate_model(model, val_loader, device, task_names, use_tta=False)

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
    results_tta = evaluate_model(model, val_loader, device, task_names, use_tta=True)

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

    report = {
        'best_epoch': best_epoch + 1,
        'best_val_acc': best_acc,
        'standard': {name: {'accuracy': m['accuracy'], 'macro_f1': m['macro_f1']}
                     for name, m in all_metrics.items()},
        'tta': {name: {'accuracy': m['accuracy'], 'macro_f1': m['macro_f1']}
                for name, m in all_metrics_tta.items()},
        'standard_avg_acc': avg_acc,
        'tta_avg_acc': avg_acc_tta,
    }
    report_path = os.path.join(project_root, 'weights', 'multitask', 'test_report.json')
    with open(report_path, 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print("\nReport saved: {}".format(report_path))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Multi-task tongue diagnosis model evaluation")
    parser.add_argument('--backbone', type=str, default='b0', choices=['b0', 'b1', 'b2', 'b3'])
    parser.add_argument('--img-size', type=int, default=300)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--val-ratio', type=float, default=0.2)
    args = parser.parse_args()
    main(args)
