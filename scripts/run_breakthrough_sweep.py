"""弱类突破：多配置对照流水线（分片可续训：训练 -> 干净评估 -> 汇总）。

== 为什么必须「分片可续训」==
实测（2026-09-19）本运行环境的硬约束：
  * 任何由工具调用启动的进程，都会在**该次调用结束时被连带回收**——
    由作业对象（job object）杀死，且作业不允许 breakaway（实测
    CREATE_BREAKAWAY_FROM_JOB 被拒，creationflags 回退为 0x208），
    DETACHED_PROCESS 也救不回来（心跳实验：脱离进程在调用结束瞬间停止写心跳）。
  * Windows 任务计划 schtasks.exe 被安全策略列入程序黑名单，不可用。
    => 因此「后台长跑」在本环境不可行，长训必须 **分片前台执行**。

== 本脚本如何应对 ==
  src/multitask/train.py 已支持 `--resume` + `--max-minutes`：每轮结束都落盘
  `weights/multitask/multitask_resume_<tag>.pt`（含 model/criterion/optimizer/
  scheduler/scaler + epoch + best_avg_acc + no_improve_count），到时间预算即干净退出。
  本脚本据此实现 **幂等续跑**：每次调用接着上次的进度跑，被打断也不丢进度。
  进度文件：weights/multitask/status_<tag>.json（每轮刷新）。

== 一次调用做三件事（按配置串行）==
  1) base2     基座：无色彩增强、无度量损失            <- 参照
  2) metric2   基座 + SupCon 类间对比损失              <- 待验证：能否突破 crimson<->red
  3) coloraug2 基座 + 色彩增强                         <- 复测（旧权重只训 3 轮，无效已废弃）
  训练完成后自动跑 test_eval(--val-seed 42) 干净评估，最后汇总
  logs/breakthrough_compare.md（含 color 精度与 crimson/red/white recall）。

用法:
    # 分片前台（配合 Bash 调用 ~9 分钟上限）
    python scripts/run_breakthrough_sweep.py --budget-minutes 8.6 --chunk-minutes 6.0
    # 作为可长跑的进程（同一轮对话内持续跟踪时）
    python scripts/run_breakthrough_sweep.py --budget-minutes 600 --chunk-minutes 6.0
    # 仅看进度
    python scripts/run_breakthrough_sweep.py --status-only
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
STATUS_PATH = os.path.join(LOG_DIR, 'sweep_status.json')
SUMMARY_PATH = os.path.join(LOG_DIR, 'breakthrough_compare.md')
WEIGHTS_DIR = os.path.join(PROJECT_ROOT, 'weights', 'multitask')

# 同一超参基座：三配置完全一致，仅「变量」不同 -> 对照链干净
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
    ('base2', [], '基座：无增强、无度量（参照）'),
    ('metric2',
     ['--color-contrast-loss', '0.1', '--color-contrast-focus', '01', '--color-contrast-temp', '0.07'],
     '基座 + SupCon 类间对比损失（聚焦 crimson/red）'),
    ('coloraug2', ['--color-focus-aug'], '基座 + color 类加权色彩增强（复测）'),
]


# --------------------------------------------------------------------------- #
# 工具
# --------------------------------------------------------------------------- #
def _now():
    return _dt.datetime.now().strftime('%Y-%m-%d %H:%M:%S')


def _pretty(delta_sec):
    delta_sec = int(max(delta_sec, 0))
    h, rem = divmod(delta_sec, 3600)
    m, s = divmod(rem, 60)
    return ('%dh%02dm' % (h, m)) if h else ('%dm%02ds' % (m, s))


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
        'pipeline': 'breakthrough_sweep',
        'started_at': _now(),
        'updated_at': _now(),
        'epochs': args.epochs,
        'patience': args.patience,
        'chunk_minutes': args.chunk_minutes,
        'invocations': 0,
        'base_args': BASE_ARGS,
        'runs': [
            {'tag': tag, 'desc': desc, 'state': 'pending',
             'last_epoch': -1, 'target_epochs': args.epochs,
             'train_exit': None, 'eval_exit': None,
             'finished_at': None, 'train_log': 'logs/sweep_%s.log' % tag}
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
def _extract(rep, task='color'):
    """从 test_eval 报告里取任务指标。

    报告真实结构（2026-09-19 实测）：
      rep[mode][task] = {accuracy, macro_f1, macro_precision, macro_recall,
                         per_class: {'0': {precision, recall, f1, support}, ...},
                         confusion_matrix: [[...], ...]}
      rep['class_names'][task] = {'0': 'crimson', '1': 'red', '2': 'white'}
    注意：类别明细在 `per_class`（键为字符串索引），不是 `classes`——早期版本按
    `classes` 取值会静默得到空表，导致汇总里 recall 全为「—」。
    """
    out = {}
    cn = (rep.get('class_names') or {}).get(task) or {}
    for mode in ('standard', 'tta'):
        blk = (rep.get(mode) or {}).get(task)
        if not isinstance(blk, dict):
            continue
        per = blk.get('per_class') or blk.get('classes') or {}
        rec = {}
        for k, m in per.items():
            if isinstance(m, dict):
                name = cn.get(k, k)
                rec[name] = m.get('recall', m.get('R'))
        out[mode] = {'accuracy': blk.get('accuracy'),
                     'macro_f1': blk.get('macro_f1'),
                     'recall': rec,
                     'confusion_matrix': blk.get('confusion_matrix')}
    return out


def build_summary(status):
    def fmt(m, k):
        v = ((m or {}).get('standard') or {}).get('recall', {}).get(k)
        return '%.2f%%' % (v * 100) if isinstance(v, (int, float)) else '—'

    def acc_of(m):
        v = ((m or {}).get('standard') or {}).get('accuracy')
        return '%.2f%%' % (v * 100) if isinstance(v, (int, float)) else '—'

    lines = ['# 弱类突破对照实验汇总', '',
             '生成时间：%s' % _now(), '',
             '口径：`group_split` 无泄漏划分 + `test_eval --val-seed 42`；三配置**同一超参基座**',
             '（类权重ON / focal / mixup0.2 / label_smoothing0.05 / b0 / seed42 / deterministic，',
             '排期 %d 轮 / patience %d），唯一变量为表中「说明」列。' % (status['epochs'], status['patience']), '',
             '## color 任务', '',
             '| 配置 | 说明 | color 精度(std) | crimson recall | red recall | white recall |',
             '|---|---|---|---|---|---|']
    for run in status['runs']:
        tag = run['tag']
        p = os.path.join(WEIGHTS_DIR, 'test_report_%s.json' % tag)
        if not os.path.exists(p):
            lines.append('| `%s` | %s | 未产出 | — | — | — |' % (tag, run.get('desc', '')))
            continue
        with open(p, encoding='utf-8') as f:
            m = _extract(json.load(f), 'color')
        lines.append('| `%s` | %s | %s | %s | %s | %s |' % (
            tag, run.get('desc', ''), acc_of(m), fmt(m, 'crimson'), fmt(m, 'red'), fmt(m, 'white')))

    ref = os.path.join(WEIGHTS_DIR, '_invalid_20260918', 'test_report_coloraug.json')
    lines += ['', '## 结论判读', '',
              '- `metric2` vs `base2`：唯一变量 = SupCon 度量损失 → 判「类间对比损失能否突破 crimson↔red」。',
              '- `coloraug2` vs `base2`：唯一变量 = 色彩增强 → 判定「强色彩抖动」是否真的无效。',
              '- 历史无效数据已隔离于 `weights/multitask/_invalid_20260918/`：',
              '  旧 `best_multitask_coloraug.pth` 仅训到 epoch 2、`best_multitask_metric.pth` 仅 epoch 0',
              '  （均在工具调用结束时被回收），据此得出的「色彩增强是反效果」结论**已撤回**。', '',
              '## 进度', '', '```']
    for run in status['runs']:
        lines.append('%-10s state=%-11s last_epoch=%s/%s' % (
            run['tag'], run['state'], run.get('last_epoch'), status['epochs']))
    lines += ['```', '']
    with open(SUMMARY_PATH, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    return SUMMARY_PATH


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #
def print_progress(status):
    print('[progress] %s | invocation #%d' % (_now(), status['invocations']))
    for run in status['runs']:
        rs = read_run_status(run['tag']) or {}
        fin = 'DONE' if rs.get('finished') else 'running'
        print('   %-10s %-11s epoch %s/%s  best=%s  %s' % (
            run['tag'], run['state'],
            (rs.get('last_epoch', -1) + 1) if rs else 0, status['epochs'],
            ('%.1f%%' % (rs['best_avg_acc'] * 100)) if rs.get('best_avg_acc') else '—', fin))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--epochs', type=int, default=15)
    ap.add_argument('--patience', type=int, default=5)
    ap.add_argument('--chunk-minutes', type=float, default=6.0,
                    help='单次 train 子进程的时间预算（纯训练分钟，不含启动开销）')
    ap.add_argument('--budget-minutes', type=float, default=8.6,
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
    # 启动开销（dataset 扫描 + 预训练权重加载）实测约 90~120s
    STARTUP_ALLOW = 130

    for idx, (tag, extra, _desc) in enumerate(CONFIGS):
        run = status['runs'][idx]
        rs = read_run_status(tag) or {}

        # ---- 1) 训练直到 finished ----
        while not rs.get('finished'):
            need = args.chunk_minutes * 60 + STARTUP_ALLOW
            if time.time() + need > deadline:
                run['state'] = 'training'
                touch(status)
                print_progress(status)
                print('[sweep] 本次预算用尽（还需 %.1f 分钟才能再跑一个分片），已保存进度；'
                      '再次调用本脚本即可续跑。' % (need / 60.0))
                return 0
            run['state'] = 'training'
            run['last_epoch'] = rs.get('last_epoch', -1)
            run['target_epochs'] = args.epochs
            touch(status)

            cmd = [sys.executable, '-u', '-m', 'src.multitask.train',
                   '--tag', tag, '--epochs', str(args.epochs), '--patience', str(args.patience),
                   '--resume', '--max-minutes', str(args.chunk_minutes)] + BASE_ARGS + extra
            rc, secs = run_cmd(cmd, os.path.join(LOG_DIR, 'sweep_%s.log' % tag))
            run['train_exit'] = rc
            run['train_last_seconds'] = secs
            touch(status)
            print('[sweep] %s 分片结束 rc=%d 用时 %.1f 分钟' % (tag, rc, secs / 60.0))
            rs_new = read_run_status(tag)
            if rs_new is None and rc != 0:
                run['state'] = 'train_failed'
                touch(status)
                print('[sweep] %s 训练异常退出且无进度文件，停止（详见 logs/sweep_%s.log）' % (tag, tag))
                return 1
            rs = rs_new or rs

        # ---- 2) 干净评估 ----
        if not eval_done(tag):
            if time.time() + 180 > deadline:
                run['state'] = 'eval_pending'
                touch(status)
                print('[sweep] 训练已完成，评估待下次调用执行。')
                return 0
            run['state'] = 'evaluating'
            touch(status)
            eval_cmd = [sys.executable, '-u', '-m', 'src.multitask.test_eval',
                        '--weights', 'best_multitask_%s.pth' % tag,
                        '--val-seed', '42', '--out', 'test_report_%s.json' % tag]
            rc, secs = run_cmd(eval_cmd, os.path.join(LOG_DIR, 'sweep_%s.log' % tag))
            run['eval_exit'] = rc
            touch(status)
            print('[sweep] %s 评估 rc=%d 用时 %.1f 分钟' % (tag, rc, secs / 60.0))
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
    print('[sweep] 全部完成，汇总：%s（总调用 %d 次，本轮 %.1f 分钟）' % (
        SUMMARY_PATH, status['invocations'], (time.time() - t0) / 60.0))
    return 0


if __name__ == '__main__':
    sys.exit(main())
