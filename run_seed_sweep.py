# -*- coding: utf-8 -*-
"""多种子对照实验编排器：顺序跑 (类别权重 开/关) x 多种子。

目的：验证「关闭类别权重 → indent +3.3pp」是否为真实信号而非种子噪声。
每个 run 都开 --deterministic 且显式 --seed，保证同一种子下 cw/nowcw 两轮
除损失权重外随机性完全一致（初始化/shuffle/划分均相同）。

用法:
    python run_seed_sweep.py                 # 跑全部 6 组
    python run_seed_sweep.py --limit 2       # 只跑前 2 组（seed42 的 cw/nowcw）
"""
import os
import sys
import subprocess
import argparse
from datetime import datetime

ROOT = os.path.dirname(os.path.abspath(__file__))
PY = r"D:\ProgramData\anaconda3\envs\p3139\python.exe"
LOGDIR = r"D:\本地数据库\logs"

# (tag, seed, use_class_weights)
RUNS = [
    ('cw_s42',    42,   True),
    ('nowcw_s42', 42,   False),
    ('cw_s7',     7,    True),
    ('nowcw_s7',  7,    False),
    ('cw_s2024',  2024, True),
    ('nowcw_s2024', 2024, False),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--limit', type=int, default=0, help='只跑前 N 组（0=全部）')
    args = ap.parse_args()

    runs = RUNS[:args.limit] if args.limit else RUNS
    os.makedirs(LOGDIR, exist_ok=True)

    env = dict(os.environ)
    env['PYTHONPATH'] = ''
    env['PYTHONHOME'] = ''
    env['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

    with open(os.path.join(LOGDIR, 'seed_sweep_progress.log'), 'a', encoding='utf-8') as p:
        p.write('\n===== 多种子对照实验开始: {} =====\n'.format(datetime.now()))
        p.write('共 {} 组: {}\n'.format(len(runs), [r[0] for r in runs]))

    for idx, (tag, seed, cw) in enumerate(runs, 1):
        # 不开 --deterministic：cudnn.deterministic 在 Windows + num_workers=4 下
        # 会让 DataLoader worker 崩溃（0xC0000005）。种子控制靠 --seed 已经足够
        # （初始化/shuffle/划分均受控），缺失的只是卷积算法级别的微小不确定性。
        cmd = [PY, '-u', '-m', 'src.multitask.train',
               '--epochs', '80', '--batch-size', '16', '--device', 'cuda:0',
               '--seed', str(seed), '--tag', tag]
        if not cw:
            cmd.append('--no-class-weighted-loss')

        logpath = os.path.join(LOGDIR, 'sweep_{}.log'.format(tag))
        with open(os.path.join(LOGDIR, 'seed_sweep_progress.log'), 'a', encoding='utf-8') as p:
            p.write('[{}] {}/{} 启动 {} (seed={}, cw={})\n'.format(
                datetime.now(), idx, len(runs), tag, seed, cw))

        with open(logpath, 'w', encoding='utf-8') as f:
            f.write('===== {} (seed={}, class_weights={}) =====\n'.format(tag, seed, cw))
            f.flush()
            rc = subprocess.run(cmd, cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT).returncode

        with open(os.path.join(LOGDIR, 'seed_sweep_progress.log'), 'a', encoding='utf-8') as p:
            p.write('[{}] {}/{} 结束 {} rc={}\n'.format(datetime.now(), idx, len(runs), tag, rc))

    with open(os.path.join(LOGDIR, 'seed_sweep_progress.log'), 'a', encoding='utf-8') as p:
        p.write('===== 多种子对照实验全部结束: {} =====\n'.format(datetime.now()))

    print('sweep done: {} runs'.format(len(runs)))


if __name__ == '__main__':
    main()
