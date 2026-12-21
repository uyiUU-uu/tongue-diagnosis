# -*- coding: utf-8 -*-
"""以脱离当前会话的方式启动舌象多任务训练。

Windows 下用 DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP 让训练进程
脱离父进程树，避免 AI 会话/父任务被回收时训练被连带杀掉。

用法:
    python run_train_detached.py
    python run_train_detached.py --epochs 80 --batch-size 16
"""
import os
import sys
import subprocess
import argparse
from datetime import datetime

ROOT = os.path.dirname(os.path.abspath(__file__))
LOG = r"D:\本地数据库\logs\train_run.log"
PY = r"D:\ProgramData\anaconda3\envs\p3139\python.exe"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--epochs', type=int, default=80)
    ap.add_argument('--batch-size', type=int, default=16)
    ap.add_argument('--device', type=str, default='cuda:0')
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--extra', nargs=argparse.REMAINDER, default=[],
                    help='透传给 train.py 的额外参数，如: --extra --no-class-weighted-loss --tag nowcw')
    args = ap.parse_args()

    os.makedirs(os.path.dirname(LOG), exist_ok=True)

    cmd = [
        PY, '-u', '-m', 'src.multitask.train',
        '--epochs', str(args.epochs),
        '--batch-size', str(args.batch_size),
        '--device', args.device,
        '--lr', str(args.lr),
    ] + list(args.extra)

    env = dict(os.environ)
    env['PYTHONPATH'] = ''
    env['PYTHONHOME'] = ''
    env['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

    with open(LOG, 'a', encoding='utf-8', errors='replace') as f:
        f.write('\n' + '=' * 50 + '\n')
        f.write('===== 训练启动 (detached): {} =====\n'.format(datetime.now()))
        f.write('cmd: {}\n'.format(' '.join(cmd)))
        f.write('=' * 50 + '\n')
        f.flush()

        logf = open(LOG, 'a', encoding='utf-8', errors='replace')
        proc = subprocess.Popen(
            cmd,
            cwd=ROOT,
            env=env,
            stdout=logf,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            creationflags=subprocess.DETACHED_PROCESS
                          | subprocess.CREATE_NEW_PROCESS_GROUP,
            close_fds=True,
        )

    with open(os.path.join(ROOT, 'train_pid.txt'), 'w', encoding='utf-8') as pf:
        pf.write(str(proc.pid))

    print('训练已启动 (detached)')
    print('  PID :', proc.pid)
    print('  日志:', LOG)
    print('  命令:', ' '.join(cmd))


if __name__ == '__main__':
    main()
