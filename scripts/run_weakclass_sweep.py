"""第 1 条「最弱类驱动」对照流水线（分片可续训：训练 -> 干净评估 -> 汇总）。

背景（2026-09-19 三方对照结论）：
  base2      color 75.24% / crimson recall 64.64%
  metric2    SupCon 对称对比损失：color 78.86%(+3.62) 但 crimson recall 54.70%(-9.94)，
             边界整体移向 red 侧（crimson→red 错分 73→107）——对比损失提升整体可分性，
             却不保护最弱类。
  coloraug2  强色彩增强：四任务平均 -5.77pp，全面拖累（污染 coated/crack/indent 输入）。

=> 结论：需要一个**显式把决策边界推回 crimson 侧**的旋钮。本轮测两类机制：
  1) weak_class_boost：在逆频率权重（color=[1.33,0.67,1.33]）之上再放大 crimson 的
     CE/focal 权重 -> 直接扩大 crimson 决策区域、提 recall。测两档剂量（×2 / ×5）。
  2) 非对称 SupCon：把对称对比损失的锚点按类加权（crimson 锚点 ×3），抵消"样本多的
     red 主导梯度"的问题，让 crimson 簇更紧、边界推回 crimson 侧。

三配置与 base2 同基座（类权重ON/ focal / mixup0.2 / label_smoothing0.05 / b0 /
seed42 / deterministic / 15 轮 / patience5），唯一变量见 SUMMARY 表「说明」列。

== 环境硬约束（同 run_breakthrough_sweep.py）==
任何由工具调用启动的进程都会在该次调用结束时被作业对象回收，schtasks 被禁用
=> 长训必须「分片前台执行 + 断点续训」。train.py 已支持 --resume/--max-minutes。

用法:
    python scripts/run_weakclass_sweep.py --status-only
    python scripts/run_weakclass_sweep.py --budget-minutes 35 --chunk-minutes 20
"""

import argparse
import datetime as _dt
import json
import os
import subprocess
import sys
import time

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOG_DIR = os.path.join(PROJECT_ROOT, 'logs')
STATUS_PATH = os.path.join(LOG_DIR, 'weakclass_status.json')
SUMMARY_PATH = os.path.join(LOG_DIR, 'weakclass_compare.md')
WEIGHTS_DIR = os.path.join(PROJECT_ROOT, 'weights', 'multitask')

BASE_ARGS = [
    '--deterministic',
    '--seed', '42',
    '--batch-size', '8',
    '--val-ratio', '0.2',
    '--mixup-alpha', '0.2',
    '--label-smoothing', '0.05',
    '--class-weighted-loss',
    '--focal-loss',
    '--backbone', 'b0',
    '--num-workers', '4',
]

CONFIGS = [
    ('weakboost_lo2', ['--weak-class-boost', 'color:0:2.0'],
     '基座 + crimson 损失权重 ×2（最弱类驱动·轻档）'),
    ('weakboost_hi2', ['--weak-class-boost', 'color:0:5.0'],
     '基座 + crimson 损失权重 ×5（最弱类驱动·重档，看剂量效应）'),
    ('paircon2', ['--color-contrast-loss', '0.1', '--color-contrast-focus', '01',
                  '--color-contrast-temp', '0.07', '--color-contrast-anchor-weights', '0:3.0'],
     '基座 + 非对称 SupCon（crimson 锚点 ×3，仅难分对）'),
]

# 参照基线（已存在的干净评估报告）
REFERENCE_TAG = 'base2'


def _now():
    return _dt.datetime.now().strftime('%Y-%m-%d %H:%M:%S')


def touch(status):
    status['updated_at'] = _now()
    tmp = STATUS_PATH + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(status, f, ensure_ascii=False, indent=2)
    os.replace(tmp, STATUS_PATH)


def read_run_status(tag):
    p = os.path.join(WEIGHTS_DIR, 'status_%s.json' % tag)
    if not os.path.exists(p):
        return None
    try:
        with open(p, encoding='utf-8') as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def _child_env():
    env = dict(os.environ)
    env.pop('PYTHONPATH', None)
    env.pop('PYTHONHOME', None)
    env['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
    env['PYTHONUNBUFFERED'] = '1'
    return env


def run_cmd(cmd, log_path):
    t0 = time.time()
    os.makedirs(LOG_DIR, exist_ok=True)
    with open(log_path, 'ab') as f:
        f.write(('\n' + '=' * 78 + '\n[%s] $ %s\n' % (_now(), ' '.join(cmd)) + '=' * 78 + '\n').encode('utf-8'))
        proc = subprocess.run(cmd, cwd=PROJECT_ROOT, env=_child_env(),
                              stdout=f, stderr=subprocess.STDOUT)
    return proc.returncode, round(time.time() - t0, 1)


def init_status(args):
    return {
        'pipeline': 'weakclass_sweep',
        'started_at': _now(),
        'updated_at': _now(),
        'epochs': args.epochs,
        'patience': args.patience,
        'chunk_minutes': args.chunk_minutes,
        'invocations': 0,
        'base_args': BASE_ARGS,
        'reference_tag': REFERENCE_TAG,
        'runs': [
            {'tag': tag, 'desc': desc, 'state': 'pending',
             'last_epoch': -1, 'target_epochs': args.epochs,
             'train_exit': None, 'eval_exit': None,
             'finished_at': None, 'train_log': 'logs/weakclass_%s.log' % tag}
            for tag, extra, desc in CONFIGS
        ],
        'summary': None,
    }


def load_status(args):
    if os.path.exists(STATUS_PATH):
        try:
            with open(STATUS_PATH, encoding='utf-8') as f:
                st = json.load(f)
            st['epochs'] = args.epochs
            st['patience'] = args.patience
            st['chunk_minutes'] = args.chunk_minutes
            if len(st.get('runs', [])) != len(CONFIGS):
                return init_status(args)
            return st
        except (OSError, ValueError):
            pass
    return init_status(args)


def eval_done(tag):
    rep = os.path.join(WEIGHTS_DIR, 'test_report_%s.json' % tag)
    w = os.path.join(WEIGHTS_DIR, 'best_multitask_%s.pth' % tag)
    if not (os.path.exists(rep) and os.path.exists(w)):
        return False
    return os.path.getmtime(rep) >= os.path.getmtime(w)


# --------------------------------------------------------------------------- #
# 汇总
# --------------------------------------------------------------------------- #
def _color_metrics(tag):
    """返回 color 任务的 {acc, per_class{name:{P,R,F1,support}}, cm}，缺报告返回 None。"""
    p = os.path.join(WEIGHTS_DIR, 'test_report_%s.json' % tag)
    if not os.path.exists(p):
        return None
    with open(p, encoding='utf-8') as f:
        rep = json.load(f)
    blk = (rep.get('standard') or {}).get('color') or {}
    cn = (rep.get('class_names') or {}).get('color') or {}
    per = {}
    for k, m in (blk.get('per_class') or {}).items():
        if isinstance(m, dict):
            per[cn.get(k, k)] = m
    return {'acc': blk.get('accuracy'), 'macro_f1': blk.get('macro_f1'),
            'per_class': per, 'cm': blk.get('confusion_matrix')}


def _pct(v):
    return '%.2f%%' % (v * 100) if isinstance(v, (int, float)) else '—'


def _delta(v, base):
    if isinstance(v, (int, float)) and isinstance(base, (int, float)):
        d = (v - base) * 100
        return '%+.2f' % d
    return '—'


def _cm_cell(m, true_name, pred_name):
    """从混淆矩阵取 (true→pred) 计数。行=真实、列=预测，顺序由 class_names 决定。"""
    if not m or not m.get('cm'):
        return None
    names = ['crimson', 'red', 'white']
    try:
        i, j = names.index(true_name), names.index(pred_name)
        return m['cm'][i][j]
    except (ValueError, IndexError):
        return None


def build_summary(status):
    ref = _color_metrics(REFERENCE_TAG)

    lines = ['# 最弱类驱动（第 1 条）对照实验汇总', '',
             '生成时间：%s' % _now(), '',
             '口径：`group_split` 无泄漏划分 + `test_eval --val-seed 42`；四配置**同一超参基座**',
             '（类权重ON / focal / mixup0.2 / label_smoothing0.05 / b0 / seed42 / deterministic，',
             '排期 %d 轮 / patience %d）。' % (status['epochs'], status['patience']),
             '参照基线 = `%s`（已存在的干净评估，非本轮训练）。' % REFERENCE_TAG, '',
             '## color 任务总览', '',
             '| 配置 | 说明 | color 精度 | macro_F1 | crimson R | red R | white R |',
             '|---|---|---|---|---|---|---|']

    def row(tag, desc, m):
        pc = (m or {}).get('per_class') or {}
        return '| `%s` | %s | %s | %s | %s | %s | %s |' % (
            tag, desc, _pct((m or {}).get('acc')),
            ('%.4f' % m['macro_f1']) if m and isinstance(m.get('macro_f1'), (int, float)) else '—',
            _pct(pc.get('crimson', {}).get('recall')),
            _pct(pc.get('red', {}).get('recall')),
            _pct(pc.get('white', {}).get('recall')))

    lines.append(row(REFERENCE_TAG, '基座：无增强、无度量（参照）', ref))

    results = {}
    for run in status['runs']:
        tag = run['tag']
        m = _color_metrics(tag)
        results[tag] = m
        lines.append(row(tag, run.get('desc', ''), m))

    # ---- 关键指标相对基线变化 ----
    lines += ['', '## 相对基线 `%s` 的变化（pp）' % REFERENCE_TAG, '',
              '| 配置 | Δcolor 精度 | Δcrimson recall | Δcrimson precision | Δred recall | crimson→red 错分 | crimson→white 错分 |',
              '|---|---|---|---|---|---|---|']
    ref_pc = (ref or {}).get('per_class') or {}
    ref_cm_c2r = _cm_cell(ref, 'crimson', 'red')
    ref_cm_c2w = _cm_cell(ref, 'crimson', 'white')
    for run in status['runs']:
        tag = run['tag']
        m = results.get(tag)
        pc = (m or {}).get('per_class') or {}
        c2r = _cm_cell(m, 'crimson', 'red')
        c2w = _cm_cell(m, 'crimson', 'white')
        lines.append('| `%s` | %s | %s | %s | %s | %s | %s |' % (
            tag,
            _delta((m or {}).get('acc'), (ref or {}).get('acc')),
            _delta(pc.get('crimson', {}).get('recall'), ref_pc.get('crimson', {}).get('recall')),
            _delta(pc.get('crimson', {}).get('precision'), ref_pc.get('crimson', {}).get('precision')),
            _delta(pc.get('red', {}).get('recall'), ref_pc.get('red', {}).get('recall')),
            ('%d→%d' % (ref_cm_c2r, c2r)) if (ref_cm_c2r is not None and c2r is not None) else '—',
            ('%d→%d' % (ref_cm_c2w, c2w)) if (ref_cm_c2w is not None and c2w is not None) else '—'))

    lines += ['', '## 判读口径', '',
              '- 目标：**crimson recall 相对基线上升**，且 color 精度不塌、red/white recall 不明显受损。',
              '- `weakboost_lo2` / `weakboost_hi2`：唯一变量 = crimson CE/focal 权重放大倍数'
              '（逆频率 1.33 之上再 ×2 / ×5）→ 判「损失重加权」是否把边界推回 crimson 侧、剂量是否敏感。',
              '- `paircon2` vs `metric2`(旧)：唯一变量 = 对比损失锚点是否按类加权 → 判「非对称 SupCon」'
              '能否修掉旧对称 SupCon「吃掉 crimson」的副作用。',
              '- 若弱类 recall 涨、但 red recall 大跌 → 只是把错误搬了个家（边界平移），不算突破。', '',
              '## 进度', '', '```']
    for run in status['runs']:
        lines.append('%-14s state=%-11s last_epoch=%s/%s' % (
            run['tag'], run['state'], run.get('last_epoch'), status['epochs']))
    lines += ['```', '']
    with open(SUMMARY_PATH, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    return SUMMARY_PATH


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #
def print_progress(status):
    print('[weakclass] %s | invocation #%d' % (_now(), status['invocations']))
    for run in status['runs']:
        rs = read_run_status(run['tag']) or {}
        fin = 'DONE' if rs.get('finished') else 'running'
        print('   %-14s %-11s epoch %s/%s  best=%s  %s' % (
            run['tag'], run['state'],
            (rs.get('last_epoch', -1) + 1) if rs else 0, status['epochs'],
            ('%.1f%%' % (rs['best_avg_acc'] * 100)) if rs.get('best_avg_acc') else '—', fin))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--epochs', type=int, default=15)
    ap.add_argument('--patience', type=int, default=5)
    ap.add_argument('--chunk-minutes', type=float, default=20.0,
                    help='单次 train 子进程的时间预算（纯训练分钟，不含启动开销）')
    ap.add_argument('--budget-minutes', type=float, default=35.0,
                    help='本次调用总预算（分钟）。小于 chunk+启动开销 时只跑一个分片后退出')
    ap.add_argument('--status-only', action='store_true')
    args = ap.parse_args()

    os.makedirs(LOG_DIR, exist_ok=True)
    status = load_status(args)

    if args.status_only:
        print_progress(status)
        return 0

    status['invocations'] = status.get('invocations', 0) + 1
    status['last_invocation_at'] = _now()
    touch(status)

    t0 = time.time()
    deadline = t0 + args.budget_minutes * 60
    STARTUP_ALLOW = 150  # dataset 扫描 + 预训练权重加载 + 首个 epoch 预热

    for idx, (tag, extra, _desc) in enumerate(CONFIGS):
        run = status['runs'][idx]
        rs = read_run_status(tag) or {}

        while not rs.get('finished'):
            need = args.chunk_minutes * 60 + STARTUP_ALLOW
            if time.time() + need > deadline:
                run['state'] = 'training'
                touch(status)
                print_progress(status)
                print('[weakclass] 本次预算用尽（还需 %.1f 分钟才能再跑一个分片），已保存进度；'
                      '再次调用本脚本即可续跑。' % (need / 60.0))
                return 0
            run['state'] = 'training'
            run['last_epoch'] = rs.get('last_epoch', -1)
            run['target_epochs'] = args.epochs
            touch(status)

            cmd = [sys.executable, '-u', '-m', 'src.multitask.train',
                   '--tag', tag, '--epochs', str(args.epochs), '--patience', str(args.patience),
                   '--resume', '--max-minutes', str(args.chunk_minutes)] + BASE_ARGS + extra
            rc, secs = run_cmd(cmd, os.path.join(LOG_DIR, 'weakclass_%s.log' % tag))
            run['train_exit'] = rc
            run['train_last_seconds'] = secs
            touch(status)
            print('[weakclass] %s 分片结束 rc=%d 用时 %.1f 分钟' % (tag, rc, secs / 60.0))
            rs_new = read_run_status(tag)
            if rs_new is None and rc != 0:
                run['state'] = 'train_failed'
                touch(status)
                print('[weakclass] %s 训练异常退出且无进度文件，停止（详见 logs/weakclass_%s.log）' % (tag, tag))
                return 1
            rs = rs_new or rs

        if not eval_done(tag):
            if time.time() + 180 > deadline:
                run['state'] = 'eval_pending'
                touch(status)
                print('[weakclass] 训练已完成，评估待下次调用执行。')
                return 0
            run['state'] = 'evaluating'
            touch(status)
            eval_cmd = [sys.executable, '-u', '-m', 'src.multitask.test_eval',
                        '--weights', 'best_multitask_%s.pth' % tag,
                        '--val-seed', '42', '--out', 'test_report_%s.json' % tag]
            rc, secs = run_cmd(eval_cmd, os.path.join(LOG_DIR, 'weakclass_%s.log' % tag))
            run['eval_exit'] = rc
            touch(status)
            print('[weakclass] %s 评估 rc=%d 用时 %.1f 分钟' % (tag, rc, secs / 60.0))
            if rc != 0:
                run['state'] = 'eval_failed'
                touch(status)
                return 1

        run['state'] = 'done'
        run['finished_at'] = _now()
        touch(status)

    build_summary(status)
    status['summary'] = SUMMARY_PATH
    status['state'] = 'all_done'
    status['pipeline_finished_at'] = _now()
    touch(status)
    print_progress(status)
    print('[weakclass] 全部完成，汇总：%s（总调用 %d 次，本轮 %.1f 分钟）' % (
        SUMMARY_PATH, status['invocations'], (time.time() - t0) / 60.0))
    return 0


if __name__ == '__main__':
    sys.exit(main())
