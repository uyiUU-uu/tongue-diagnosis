# -*- coding: utf-8 -*-
"""
弱类误差诊断：舌色（color）任务错分样本可视化

加载干净权重 best_multitask.pth，在 group_split(seed=42) 的验证集上推理，
收集 color 任务全部错分样本，复制到 outputs/error_analysis_color/ 并按真实类别分组，
生成 HTML 报告（缩略图 + true/pred/confidence），用于定性判断 crimson<->red 等
邻近类别混淆是边界难例还是标注噪声。

用法:
    python scripts/error_analysis_color.py
    python scripts/error_analysis_color.py --weights best_multitask_cw_s7.pth --val-seed 7
"""
import os
import sys
import json
import shutil
import argparse

import torch
import numpy as np
from torch.utils.data import DataLoader

# 项目根 = 本脚本两级上级目录 (scripts/ -> Tongue_diagnosis)
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from src.multitask.model import create_multitask_model
from src.multitask.dataset import MultiTaskTongueDataset
from src.multitask.train import group_split


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--weights', default='best_multitask.pth')
    ap.add_argument('--val-seed', type=int, default=42)
    ap.add_argument('--val-ratio', type=float, default=0.2)
    ap.add_argument('--img-size', type=int, default=300)
    ap.add_argument('--batch-size', type=int, default=8)
    ap.add_argument('--out-dir', default=os.path.join(PROJECT_ROOT, 'outputs', 'error_analysis_color'))
    args = ap.parse_args()

    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    print('Device:', device)

    ds = MultiTaskTongueDataset(img_size=args.img_size, augment=False, project_root=PROJECT_ROOT)
    _, val_ds = group_split(ds, args.val_ratio, seed=args.val_seed)
    print('Val samples:', len(val_ds))

    loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=0, collate_fn=ds.collate_fn)

    wpath = args.weights if os.path.isabs(args.weights) else os.path.join(PROJECT_ROOT, 'weights', 'multitask', args.weights)
    ckpt = torch.load(wpath, map_location=device)
    model = create_multitask_model(backbone_name='b0').to(device)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()
    print('Loaded:', os.path.basename(wpath), '| epoch', ckpt.get('epoch', -1) + 1)

    idx2name = {v: k for k, v in ds.reverse_indices['color'].items()}  # {0:crimson,1:red,2:white}
    print('color classes:', idx2name)

    records = []
    offset = 0
    with torch.no_grad():
        for imgs, labels in loader:
            imgs = imgs.to(device)
            out = model(imgs)
            logits = out['color']
            probs = torch.softmax(logits, dim=1)
            pred = logits.argmax(dim=1).cpu().numpy()
            true = labels['color'].numpy()
            conf = probs.max(dim=1).values.cpu().numpy()
            for j in range(len(true)):
                t = int(true[j]); p = int(pred[j])
                if t >= 0 and t != p:
                    orig = val_ds.indices[offset + j]
                    fname = ds.file_list[orig]
                    img = ds.img_paths.get(fname, '')
                    records.append({'fname': fname, 'true': t, 'pred': p,
                                    'conf': float(conf[j]), 'img': img})
            offset += len(true)

    print('\nTotal color misclassified:', len(records))
    # 统计错分去向
    from collections import defaultdict
    dist = defaultdict(lambda: defaultdict(int))
    for r in records:
        dist[idx2name[r['true']]][idx2name[r['pred']]] += 1
    print('\n错分去向 (true -> pred : count):')
    for t, d in dist.items():
        total = sum(d.values())
        parts = ', '.join(f'{p}={c}' for p, c in d.items())
        print(f'  {t} (n={total}): {parts}')

    # 复制图片 + 生成 HTML
    os.makedirs(args.out_dir, exist_ok=True)
    by_true = defaultdict(list)
    for r in records:
        tn = idx2name[r['true']]; pn = idx2name[r['pred']]
        dst_dir = os.path.join(args.out_dir, tn)
        os.makedirs(dst_dir, exist_ok=True)
        dst = os.path.join(dst_dir, os.path.basename(r['img']))
        if r['img'] and os.path.exists(r['img']) and not os.path.exists(dst):
            shutil.copy(r['img'], dst)
        rel = os.path.join(tn, os.path.basename(r['img']))
        by_true[tn].append((rel, pn, r['conf']))

    html = ['<html><head><meta charset="utf-8"><title>舌色错分可视化</title>']
    html.append('<style>body{font-family:system-ui,sans-serif;background:#f5f5f0;margin:0;padding:20px}'
                'h1{color:#a33}h2{color:#333;border-bottom:2px solid #ccc;margin-top:30px}'
                '.grid{display:flex;flex-wrap:wrap;gap:10px}.card{width:150px;background:#fff;border:1px solid #ddd;'
                'border-radius:6px;overflow:hidden;font-size:12px}.card img{width:100%;height:120px;object-fit:cover;'
                'display:block}.card .meta{padding:4px 6px}.pred-bad{color:#c00;font-weight:bold}'
                '.summary{background:#fff;border:1px solid #ddd;border-radius:6px;padding:12px;white-space:pre-line}</style></head><body>')
    html.append('<h1>舌色(color)任务错分可视化</h1>')
    html.append(f'<div class="summary">权重: {os.path.basename(wpath)} | val-seed={args.val_seed} | 错分总数: {len(records)}\n')
    for t, d in dist.items():
        total = sum(d.values())
        parts = ', '.join(f'{p}={c}' for p, c in d.items())
        html.append(f'{t} (n={total}): {parts}')
    html.append('</div>')

    for tn in sorted(by_true):
        items = by_true[tn]
        html.append(f'<h2>{tn} 真实类 · 错分 {len(items)} 张</h2>')
        html.append('<div class="grid">')
        for rel, pn, conf in sorted(items, key=lambda x: -x[2]):
            cls = 'pred-bad' if True else ''
            html.append(f'<div class="card"><img src="{rel}">'
                        f'<div class="meta">真实:<b>{tn}</b><br>预测:<span class="{cls}">{pn}</span>'
                        f'<br>置信:{conf:.2f}</div></div>')
        html.append('</div>')

    html.append('</body></html>')
    html_path = os.path.join(args.out_dir, 'index.html')
    with open(html_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(html))
    print('\nHTML report:', html_path)
    print('Images copied to:', args.out_dir)

    # 落盘 JSON 统计
    stat = {'weights': os.path.basename(wpath), 'val_seed': args.val_seed,
            'total_misclassified': len(records),
            'distribution': {t: dict(d) for t, d in dist.items()},
            'records': records}
    with open(os.path.join(args.out_dir, 'misclassified.json'), 'w', encoding='utf-8') as f:
        json.dump(stat, f, ensure_ascii=False, indent=2)
    print('Stats JSON:', os.path.join(args.out_dir, 'misclassified.json'))


if __name__ == '__main__':
    main()
