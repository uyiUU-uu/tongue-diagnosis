"""Prepare, explicitly run, or aggregate three-seed experiments on one holdout.

Default action writes a reviewable plan without starting training. --run starts
the commands; --aggregate reads only completed evaluation reports. Every run uses
tagged weights and a separate report, never the default deployment checkpoint.
"""
import argparse
import json
from pathlib import Path
import re
import subprocess
import sys

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def build_plan(name, seeds, *, val_seed=42, val_ratio=.2, epochs=20, img_size=300,
               backbone='b0', output_dir=None, extra_train_args=None):
    if not re.fullmatch(r'[a-zA-Z0-9_-]+', name):
        raise ValueError('name must contain only letters, numbers, underscores or hyphens')
    if len(set(seeds)) != len(seeds) or len(seeds) < 3:
        raise ValueError('Use at least three distinct training seeds')
    protected = {'--tag', '--seed', '--val-seed', '--val-ratio', '--backbone', '--img-size'}
    extras = extra_train_args or []
    if any(argument.split('=', 1)[0] in protected for argument in extras):
        raise ValueError('Extra arguments cannot override experiment identity or holdout settings')
    output_dir = Path(output_dir) if output_dir else PROJECT_ROOT / 'outputs' / 'multiseed' / name
    runs = []
    for seed in seeds:
        tag = '{}_s{}'.format(name, seed)
        report = (output_dir / 'report_{}.json'.format(seed)).resolve()
        common = ['--val-seed', str(val_seed), '--val-ratio', str(val_ratio),
                  '--img-size', str(img_size), '--backbone', backbone]
        runs.append({'seed': seed, 'tag': tag, 'report': str(report),
                     'train_command': [sys.executable, '-m', 'src.multitask.train',
                                       '--seed', str(seed), '--tag', tag,
                                       '--epochs', str(epochs), *common, *extras],
                     'evaluate_command': [sys.executable, '-m', 'src.multitask.test_eval',
                                          '--weights', 'best_multitask_{}.pth'.format(tag),
                                          '--out', str(report), *common]})
    return {'name': name, 'val_seed': val_seed, 'val_ratio': val_ratio,
            'img_size': img_size, 'backbone': backbone,
            'decision_rules': 'softmax_tta_thresholds_v1', 'runs': runs}


def aggregate(plan):
    reports = []
    for run in plan['runs']:
        report = json.loads(Path(run['report']).read_text(encoding='utf-8'))
        for key in ('val_seed', 'val_ratio', 'decision_rules'):
            if report.get(key) != plan[key]:
                raise ValueError('Evaluation report has different {}: {}'.format(key, run['report']))
        if report.get('training_seed') != run['seed']:
            raise ValueError('Report training_seed does not match planned seed')
        reports.append(report)
    if any(report['class_names'] != reports[0]['class_names'] for report in reports[1:]):
        raise ValueError('Class definitions differ between reports')

    def summarize(values):
        return {'mean': float(np.mean(values)), 'std': float(np.std(values, ddof=1))}
    summary = {'name': plan['name'], 'seeds': [run['seed'] for run in plan['runs']],
               'val_seed': plan['val_seed'], 'val_ratio': plan['val_ratio'],
               'decision_rules': plan['decision_rules'], 'class_names': reports[0]['class_names']}
    for mode in ('standard', 'tta'):
        summary[mode] = {}
        for task in reports[0][mode]:
            metrics = [report[mode][task] for report in reports]
            task_summary = {key: summarize([metric[key] for metric in metrics])
                            for key in ('accuracy', 'macro_f1', 'macro_precision', 'macro_recall')}
            task_summary['per_class'] = {}
            for class_id in metrics[0]['per_class']:
                per_class = [metric['per_class'][class_id] for metric in metrics]
                supports = {metric['support'] for metric in per_class}
                if len(supports) != 1:
                    raise ValueError('Holdout class support differs across seeds')
                task_summary['per_class'][class_id] = {
                    key: summarize([metric[key] for metric in per_class])
                    for key in ('precision', 'recall', 'f1')}
                task_summary['per_class'][class_id]['support_per_run'] = supports.pop()
            task_summary['confusion_matrix_sum_over_runs'] = np.sum(
                [metric['confusion_matrix'] for metric in metrics], axis=0).tolist()
            summary[mode][task] = task_summary
    return summary


def main():
    parser = argparse.ArgumentParser(description='Fixed-holdout multi-seed comparison')
    parser.add_argument('--name', required=True)
    parser.add_argument('--seeds', nargs='+', type=int, default=[7, 42, 2024])
    parser.add_argument('--val-seed', type=int, default=42)
    parser.add_argument('--val-ratio', type=float, default=.2)
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--img-size', type=int, default=300)
    parser.add_argument('--backbone', choices=['b0', 'b1', 'b2', 'b3'], default='b0')
    parser.add_argument('--output-dir')
    action = parser.add_mutually_exclusive_group()
    action.add_argument('--run', action='store_true')
    action.add_argument('--aggregate', action='store_true')
    parser.add_argument('--extra-train-args', nargs=argparse.REMAINDER, default=[])
    args = parser.parse_args()
    try:
        plan = build_plan(args.name, args.seeds, val_seed=args.val_seed,
                          val_ratio=args.val_ratio, epochs=args.epochs, img_size=args.img_size,
                          backbone=args.backbone, output_dir=args.output_dir,
                          extra_train_args=args.extra_train_args)
    except ValueError as exc:
        parser.error(str(exc))
    directory = Path(plan['runs'][0]['report']).parent
    directory.mkdir(parents=True, exist_ok=True)
    (directory / 'plan.json').write_text(json.dumps(plan, indent=2), encoding='utf-8')
    if args.run:
        for run in plan['runs']:
            for key in ('train_command', 'evaluate_command'):
                subprocess.run(run[key], cwd=PROJECT_ROOT, check=True)
    if args.run or args.aggregate:
        summary = aggregate(plan)
        output = directory / 'summary.json'
        output.write_text(json.dumps(summary, indent=2), encoding='utf-8')
        print('Summary:', output)
    else:
        print('Plan only; training has not started:', directory / 'plan.json')
        for run in plan['runs']:
            print(subprocess.list2cmdline(run['train_command']))
            print(subprocess.list2cmdline(run['evaluate_command']))


if __name__ == '__main__':
    main()
