# -*- coding: utf-8 -*-
"""
Phase 2.4: 多任务训练脚本

用法:
    python -m src.multitask.train
    python -m src.multitask.train --epochs 100 --batch-size 16 --lr 0.001
    python -m src.multitask.train --no-uncertainty-weighting --label-smoothing 0.05
"""
import os
import time
import math
import argparse
import random
import numpy as np
from collections import defaultdict

import torch
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torch.utils.tensorboard import SummaryWriter

from src.multitask.model import create_multitask_model
from src.multitask.dataset import MultiTaskTongueDataset, TASK_CONFIGS
from src.multitask.loss import MultiTaskLoss, SupervisedContrastiveLoss, LOSS_VERSION
from src.utils.augment import mixup_data, cutmix_data
from src.multitask.prediction import (
    probabilities_from_logits, classes_from_probabilities,
)


def _parse_task_class_factor(spec):
    """解析 "task:class:factor"（可用逗号分隔多条）→ {task: {class_idx: factor}}

    例：'color:0:3.0' → {'color': {0: 3.0}}
        'color:0:3.0,coated:1:2.0' → {'color': {0: 3.0}, 'coated': {1: 2.0}}
    非法片段直接报错，避免"静默不生效"——对照实验最怕旋钮没拧上却以为拧上了。
    """
    out = {}
    for item in str(spec).split(','):
        item = item.strip()
        if not item:
            continue
        parts = item.split(':')
        if len(parts) != 3:
            raise ValueError("格式应为 task:class:factor，收到：%r" % item)
        task, cls_s, fac_s = parts
        out.setdefault(task.strip(), {})[int(cls_s)] = float(fac_s)
    return out


def _parse_class_factor_map(spec):
    """解析 "class:factor"（逗号分隔）→ {class_idx: factor}，用于 SupCon 锚点加权。"""
    out = {}
    for item in str(spec).split(','):
        item = item.strip()
        if not item:
            continue
        parts = item.split(':')
        if len(parts) != 2:
            raise ValueError("格式应为 class:factor，收到：%r" % item)
        out[int(parts[0])] = float(parts[1])
    return out


def _source_key(fname):
    """提取源图标识（用于按源图分组划分，防同源增强副本跨 train/val 泄漏）

    命名约定:
      'sx_0001__aug1.jpg'  → 'sx_0001'   （新格式：增强副本带源图前缀）
      'sx_0001.jpg'        → 'sx_0001'   （原始图本身）
      'aug_123456.jpg'     → None        （旧格式：无源图信息，无法归组）
    """
    stem = os.path.splitext(fname)[0]
    if '__aug' in stem:
        return stem.split('__aug')[0]
    if stem.startswith('aug_'):
        return None  # 旧格式增强副本，无法识别源图
    return stem


def group_split(dataset, val_ratio, seed, validation_dataset=None):
    """按「源图」分组划分 train/val（替代 random_split）

    random_split 按文件随机划分，会让同一张源图的增强副本同时落进
    train 和 val，导致验证集泄漏、准确率虚高。本函数保证：
      - 同源图（原始图 + 其所有增强副本）整体只进 train 或 val 之一
      - 旧格式 aug_ 副本（无法识别源图）一律归 train，保证 val 干净
      - 验证集按「源图组」抽样，占比约等于 val_ratio
    """
    if getattr(dataset, 'manifest_sha256', None):
        if seed != dataset.manifest_seed or val_ratio != dataset.manifest_val_ratio:
            raise ValueError('Requested split differs from frozen manifest')
        return Subset(dataset, dataset.split_indices['train']), Subset(
            validation_dataset if validation_dataset is not None else dataset,
            dataset.split_indices['val'])
    file_list = dataset.get_file_list()
    if validation_dataset is not None and validation_dataset.get_file_list() != file_list:
        raise ValueError('Training and validation views must have identical sample order')
    groups = defaultdict(list)   # 源图 key -> [idx, ...]
    legacy_train = []            # 旧格式 aug_ 副本（无法归组，全进 train）

    for idx, fname in enumerate(file_list):
        key = _source_key(fname)
        if key is None:
            legacy_train.append(idx)
        else:
            groups[key].append(idx)

    keys = list(groups.keys())
    rng = random.Random(seed)
    rng.shuffle(keys)
    n_val = max(1, int(len(keys) * val_ratio))
    val_keys = set(keys[:n_val])

    train_idx = list(legacy_train)
    val_idx = []
    for k in keys:
        (val_idx if k in val_keys else train_idx).extend(groups[k])

    print("Group split: {} source groups -> {} train-groups / {} val-groups | "
          "{} train-samples / {} val-samples (legacy aug in train: {})".format(
              len(keys), len(keys) - n_val, n_val,
              len(train_idx), len(val_idx), len(legacy_train)))
    return Subset(dataset, train_idx), Subset(
        validation_dataset if validation_dataset is not None else dataset, val_idx
    )


def masked_mixup_loss(criterion, outputs, targets_a, targets_b, lam):
    """Each side of Mixup must select its own outputs for missing labels."""
    losses, details = [], []
    for targets in (targets_a, targets_b):
        filtered_outputs, filtered_targets = {}, {}
        for name, labels in targets.items():
            mask = labels >= 0
            if name in outputs and mask.any():
                filtered_outputs[name] = outputs[name][mask]
                filtered_targets[name] = labels[mask]
        if not filtered_outputs:
            return None, {}
        loss, detail = criterion(filtered_outputs, filtered_targets)
        losses.append(loss)
        details.append(detail)
    return lam * losses[0] + (1 - lam) * losses[1], {
        name: lam * details[0].get(name, 0) + (1 - lam) * details[1].get(name, 0)
        for name in details[0].keys() | details[1].keys()
    }


def _safe_torch_save(state, path, retries=6, delay=2.0):
    """带重试 + 原子替换的权重保存（保存失败不中断训练）

    20MB 权重文件写入时可能被杀毒软件/系统索引短暂锁定，导致
    'open file failed with error code 5'（Windows 访问被拒绝）。
    原代码无容错，一次失败即崩溃退出、训练前功尽弃。

    两道保险:
    1. 先写 .tmp 临时文件，写成功后再 os.replace 原子替换。
       避免直接覆盖时写一半失败，把已有的 best_multitask.pth 写坏。
    2. 失败自动重试；最终仍失败则告警并继续训练，不中断。
    """
    import time
    tmp = path + '.tmp'
    for i in range(retries):
        try:
            torch.save(state, tmp)
            os.replace(tmp, path)
            return True
        except (OSError, RuntimeError) as e:
            # 清理可能残留的半截临时文件，避免下次 torch.save 撞上脏数据
            try:
                if os.path.exists(tmp):
                    os.remove(tmp)
            except OSError:
                pass
            if i == retries - 1:
                print("  [warn] 权重保存失败（重试 {} 次后放弃）: {}".format(retries, path))
                print("         {}".format(e))
                return False
            print("  [warn] 权重保存失败，{}s 后重试 ({}/{}): {}".format(
                delay, i + 1, retries, e))
            time.sleep(delay)
    return False


def _write_run_status(weights_dir, tag, finished, epoch, best_avg_acc, extra=None,
                      selection_metric='accuracy'):
    """写出该配置的运行状态（供外部驱动/进度跟踪读取，避免依赖 torch 加载检查点）。"""
    import json as _json
    import datetime as _dt
    name = 'status_{}.json'.format(tag) if tag else 'status_default.json'
    payload = {
        'tag': tag,
        'finished': bool(finished),
        'last_epoch': int(epoch),
        'best_avg_acc': float(best_avg_acc),
        'best_selection_score': float(best_avg_acc),
        'selection_metric': selection_metric,
        'updated_at': _dt.datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
    }
    if extra:
        payload.update(extra)
    tmp = os.path.join(weights_dir, name + '.tmp')
    try:
        with open(tmp, 'w', encoding='utf-8') as f:
            _json.dump(payload, f, ensure_ascii=False, indent=2)
        os.replace(tmp, os.path.join(weights_dir, name))
    except OSError:
        pass


def evaluate(model, val_loader, device, task_names, *, use_tta=False, return_metrics=False):
    """评估各任务准确率"""
    model.eval()
    correct = {name: 0 for name in task_names}
    total = {name: 0 for name in task_names}
    predictions = {name: [] for name in task_names}
    targets = {name: [] for name in task_names}

    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(device)
            outputs = model(images)
            outputs_flip = model(torch.flip(images, dims=[3])) if use_tta else None

            for name in task_names:
                mask = labels[name] >= 0
                if mask.sum() == 0:
                    continue
                probs = probabilities_from_logits(
                    outputs[name], outputs_flip[name] if outputs_flip is not None else None
                )
                pred = classes_from_probabilities(name, probs, use_thresholds=not return_metrics)
                correct[name] += (pred[mask].cpu() == labels[name][mask]).sum().item()
                total[name] += mask.sum().item()
                if return_metrics:
                    predictions[name].extend(pred[mask].cpu().tolist())
                    targets[name].extend(labels[name][mask].tolist())

    accs = {}
    for name in task_names:
        accs[name] = correct[name] / max(total[name], 1)
    if return_metrics:
        from src.multitask.test_eval import compute_metrics
        metrics = {name:compute_metrics(predictions[name], targets[name],
                                       range(model_num_classes(name))) for name in task_names}
        return accs, float(sum(m['macro_f1'] for m in metrics.values()) / len(metrics))
    return accs


def model_num_classes(task):
    return 3 if task in ('color', 'coated') else 2


def train(args):
    selection_metric = getattr(args, 'selection_metric', 'accuracy')
    training_config = {key:value for key,value in vars(args).items()
                       if key not in {'resume','max_minutes','num_workers','device'}}
    if args.device == "auto":
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print("Device: {}".format(device))

    # 全局种子（对照实验必需）：同一种子下，cw/nowcw 两轮除损失权重外随机性完全一致，
    # 否则模型初始化、数据 shuffle 的随机差异会污染 A/B 对比
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    if args.deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        print("deterministic mode (cudnn.deterministic=True)")

    # GPU 加速优化（非 deterministic 时才开 benchmark）
    if device.type == 'cuda' and not args.deterministic:
        torch.backends.cudnn.benchmark = True
        print("cudnn.benchmark enabled")
    use_amp = device.type == 'cuda'
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp)

    project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

    # 数据集
    full_dataset = MultiTaskTongueDataset(
        img_size=args.img_size,
        augment=True,
        project_root=project_root,
        color_focus_aug=args.color_focus_aug,
        manifest_path=getattr(args, 'manifest', None),
    )
    print("[Aug] color_focus_aug={}".format('ON' if args.color_focus_aug else 'OFF'))

    task_names = full_dataset.task_names
    manifest_metadata = {'manifest_sha256': full_dataset.manifest_sha256,
                         'manifest_path': full_dataset.manifest_path,
                         'selection_metric':getattr(args, 'selection_metric', 'accuracy')} if getattr(full_dataset, 'manifest_sha256', None) else {}
    if manifest_metadata and not args.tag:
        raise ValueError('Manifest training requires a nonempty --tag to protect deployment weights')
    manifest_metadata['loss_version'] = LOSS_VERSION
    manifest_metadata['training_config'] = training_config
    from src.utils.transforms import MULTITASK_INPUT_PROFILE
    manifest_metadata['classifier_input_profile'] = MULTITASK_INPUT_PROFILE
    print("Tasks: {}".format(task_names))

    if len(full_dataset) == 0:
        print("ERROR: No data found. Please check data directories.")
        return

    # 按源图分组划分 train/val（防同源增强副本泄漏，见 group_split 说明）
    val_seed = getattr(args, 'val_seed', None)
    val_seed = args.seed if val_seed is None else val_seed
    train_dataset, val_dataset = group_split(
        full_dataset, args.val_ratio, seed=val_seed,
        validation_dataset=full_dataset.with_augmentation(False),
    )

    num_workers = args.num_workers if device.type == 'cuda' else 0
    pin_memory = device.type == 'cuda'
    train_loader = DataLoader(
        # 不传 generator：DataLoader 默认使用全局 torch RNG，已被 torch.manual_seed(args.seed) 固定。
        # 实测显式传 generator 在 Windows spawn + num_workers>0 下会让 worker 崩溃（0xC0000005）
        train_dataset, batch_size=args.batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=pin_memory,
        persistent_workers=num_workers > 0,
        collate_fn=full_dataset.collate_fn
    )
    val_loader = DataLoader(
        val_dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=pin_memory,
        persistent_workers=num_workers > 0,
        collate_fn=full_dataset.collate_fn
    )

    print("Train: {} | Val: {}".format(len(train_dataset), len(val_dataset)))

    # 模型
    model = create_multitask_model(backbone_name=args.backbone).to(device)

    # 加载预训练权重（仅 B0 有预训练文件）
    if args.backbone == 'b0':
        pretrained_path = os.path.join(project_root, 'weights', 'pretrained', 'efficientnetb0.pth')
        if os.path.exists(pretrained_path):
            model.load_pretrained_backbone(pretrained_path, device=str(device))
    else:
        print("[Train] backbone={}, 跳过预训练权重加载（需从零训练或单独获取 B{} 预训练权重）".format(
            args.backbone, args.backbone.upper()))

    # 计算各类别的样本数，用于类别平衡
    class_weights = {}
    for name in task_names:
        cfg = full_dataset.task_configs[name]
        ci_path = os.path.join(project_root, cfg['class_indices'])
        class_indices = full_dataset.task_file_labels[name]
        num_classes = len(full_dataset.reverse_indices[name])
        counts = torch.zeros(num_classes, dtype=torch.float32)
        train_names = full_dataset.get_file_list()
        for index in train_dataset.indices:
            label = class_indices.get(train_names[index], -1)
            if label >= 0:
                counts[label] += 1
        # 逆频率权重: w = total / (num_classes * count)
        counts = counts.clamp(min=1)
        weights = counts.sum() / (num_classes * counts)
        # 限制权重范围避免极端值
        weights = weights.clamp(min=0.1, max=10.0)
        class_weights[name] = weights
        print("  {} class weights: {}".format(name, ["{:.2f}".format(w) for w in weights.tolist()]))

    # 损失函数（默认启用类别加权 + Focal Loss）
    # 注意：类别权重与 Focal Loss 是两套独立机制，Focal 有自己的 alpha
    # 不应因为开了 Focal 就强制启用类别权重（否则 --no-class-weighted-loss 形同虚设）
    use_class_weights = args.class_weighted_loss
    weak_class_boost = _parse_task_class_factor(args.weak_class_boost) if args.weak_class_boost else {}
    print("[Loss] class_weights={} | focal={} | tag={}".format(
        'ON' if use_class_weights else 'OFF',
        'ON' if args.focal_loss else 'OFF',
        args.tag or '(none)'))
    if weak_class_boost:
        print("[Loss] weak_class_boost={} (在逆频率权重之上额外放大，用于保护最弱类)"
              .format(weak_class_boost))
    criterion = MultiTaskLoss(
        task_names=task_names,
        use_uncertainty_weighting=not args.no_uncertainty_weighting,
        label_smoothing=args.label_smoothing,
        class_weights=class_weights if use_class_weights else None,
        use_focal_loss=args.focal_loss,
        focal_alpha=args.focal_alpha,
        focal_gamma=args.focal_gamma,
        weak_class_boost=weak_class_boost or None,
    ).to(device)

    # 类间对比损失（度量学习）：在 color 分支 embedding 上拉近同类、推远异类，
    # 用于突破 crimson↔red「类间可分性不足」瓶颈。默认关闭（权重 0）→ 不改变原有行为。
    use_contrast = args.color_contrast_loss > 0
    contrast_criterion = None
    if use_contrast:
        focus = None if str(args.color_contrast_focus).lower() == 'all' \
            else {int(c) for c in str(args.color_contrast_focus) if c.isdigit()}
        anchor_weights = _parse_class_factor_map(args.color_contrast_anchor_weights) \
            if args.color_contrast_anchor_weights else None
        contrast_criterion = SupervisedContrastiveLoss(
            temperature=args.color_contrast_temp,
            focus_classes=focus,
            anchor_weights=anchor_weights,
        )
        print("[Loss] color_contrast=ON | weight={} | temp={} | focus={} | anchor_weights={}".format(
            args.color_contrast_loss, args.color_contrast_temp,
            sorted(focus) if focus else 'all', anchor_weights or 'equal'))

    # 优化器: 模型参数 + 损失函数的可学习参数 (log_vars)
    all_params = list(model.parameters()) + list(criterion.parameters())
    optimizer = optim.AdamW(all_params, lr=args.lr, weight_decay=1e-4)
    # 学习率预热: 前 warmup_epochs 线性升温, 再余弦退火
    warmup_epochs = min(5, max(1, args.epochs // 10))
    warmup_scheduler = optim.lr_scheduler.LinearLR(
        optimizer, start_factor=0.01, total_iters=warmup_epochs)
    cosine_scheduler = optim.lr_scheduler.CosineAnnealingLR(
        # T_max 必须 >0，否则 epochs<=warmup_epochs 时 CosineAnnealingLR 会 ZeroDivisionError
        optimizer, T_max=max(1, args.epochs - warmup_epochs), eta_min=args.lr * 0.01)
    scheduler = optim.lr_scheduler.SequentialLR(
        optimizer, [warmup_scheduler, cosine_scheduler], milestones=[warmup_epochs])

    # TensorBoard
    tb_dir = os.path.join('runs', 'multitask')
    os.makedirs(tb_dir, exist_ok=True)
    tb_writer = SummaryWriter(tb_dir)

    # 权重保存
    weights_dir = os.path.join(project_root, 'weights', 'multitask')
    os.makedirs(weights_dir, exist_ok=True)
    # --tag 用于对照实验：本次产出的权重写到独立文件名，避免覆盖基线 best_multitask.pth
    tag_suffix = '_{}'.format(args.tag) if getattr(args, 'tag', '') else ''

    best_avg_acc = 0.0
    no_improve_count = 0
    patience = args.patience

    # ---- 断点续训（--resume / --max-minutes）----
    # 本环境限制：任何由工具调用启动的进程都会在**该次调用结束时被连带回收**（作业对象杀死，
    # 且不允许 breakaway；schtasks 亦被安全策略禁用）。因此长训必须「分片前台跑 + 可续训」：
    # 每次调用跑 max_minutes 分钟就干净退出并存检查点，下次 --resume 从该轮接着跑。
    res_path = os.path.join(weights_dir, 'multitask_resume{}.pt'.format(tag_suffix))
    start_epoch = 0
    if args.resume and os.path.exists(res_path):
        ck_identity = torch.load(res_path, map_location='cpu', weights_only=False)
        if ck_identity.get('loss_version') != LOSS_VERSION:
            raise ValueError('Cannot resume a checkpoint with a different or unrecorded loss version')
        if ck_identity.get('classifier_input_profile') != MULTITASK_INPUT_PROFILE:
            raise ValueError('Cannot resume with a different or unrecorded classifier input profile')
        if ck_identity.get('training_config') != training_config:
            raise ValueError('Cannot resume with a different training configuration')
        if ck_identity.get('manifest_sha256') != manifest_metadata.get('manifest_sha256'):
            raise ValueError('Cannot resume a checkpoint with a different training manifest')
        if ck_identity.get('selection_metric', 'accuracy') != getattr(args, 'selection_metric', 'accuracy'):
            raise ValueError('Cannot resume with a different model selection metric')
        try:
            ck = torch.load(res_path, map_location=device, weights_only=False)
            model.load_state_dict(ck['model_state_dict'])
            if ck.get('criterion_state_dict'):
                criterion.load_state_dict(ck['criterion_state_dict'])
            optimizer.load_state_dict(ck['optimizer_state_dict'])
            if ck.get('scheduler_state_dict'):
                scheduler.load_state_dict(ck['scheduler_state_dict'])
            if scaler is not None and ck.get('scaler_state_dict'):
                scaler.load_state_dict(ck['scaler_state_dict'])
        except Exception as e:                                   # noqa: BLE001
            print('[Resume] 检查点恢复失败，改为从头训练: {}'.format(e))
        else:
            start_epoch = int(ck.get('epoch', -1)) + 1
            best_avg_acc = float(ck.get('best_avg_acc', 0.0))
            no_improve_count = int(ck.get('no_improve_count', 0))
            if bool(ck.get('finished', False)):
                print('[Resume] 该配置已完成全部 {} 轮，无需再跑'.format(args.epochs))
                _write_run_status(weights_dir, args.tag, True, int(ck.get('epoch', -1)), best_avg_acc, selection_metric=selection_metric)
                return
            print('[Resume] 从 epoch {}/{} 继续 | best {}={:.1%} | no_improve={}'.format(
                start_epoch + 1, args.epochs, selection_metric, best_avg_acc, no_improve_count))
    if start_epoch >= args.epochs:
        print('[Resume] 起始轮次 {} 已达总轮次 {}，无需再跑'.format(start_epoch, args.epochs))
        _write_run_status(weights_dir, args.tag, True, args.epochs - 1, best_avg_acc, selection_metric=selection_metric)
        return

    t_start = time.time()
    _write_run_status(weights_dir, args.tag, False, start_epoch - 1, best_avg_acc,
                      {'phase': 'training', 'target_epochs': args.epochs}, selection_metric=selection_metric)

    for epoch in range(start_epoch, args.epochs):
        # --- 训练 ---
        model.train()
        epoch_loss = 0.0
        n_batches = 0
        task_loss_sum = {name: 0.0 for name in task_names}

        for images, labels in train_loader:
            images = images.to(device, non_blocking=True)
            labels = {k: v.to(device, non_blocking=True) for k, v in labels.items()}

            optimizer.zero_grad()

            # Mixup / CutMix 增强
            use_mixup = False
            use_cutmix = False
            if args.mixup_alpha > 0 or args.cutmix_alpha > 0:
                r = np.random.random()
                if args.mixup_alpha > 0 and r < 0.5:
                    use_mixup = True
                elif args.cutmix_alpha > 0 and r >= 0.5:
                    use_cutmix = True

            if use_mixup:
                images, y_a, y_b, lam = mixup_data(images, labels, alpha=args.mixup_alpha)
                with torch.amp.autocast('cuda', enabled=use_amp):
                    outputs = model(images)
                    loss, loss_dict = masked_mixup_loss(criterion, outputs, y_a, y_b, lam)
                if loss is not None:
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    continue
            elif use_cutmix:
                images, y_a, y_b, lam = cutmix_data(images, labels, alpha=args.cutmix_alpha)
                with torch.amp.autocast('cuda', enabled=use_amp):
                    outputs = model(images)
                    loss, loss_dict = masked_mixup_loss(criterion, outputs, y_a, y_b, lam)
                if loss is not None:
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    continue
            else:
                with torch.amp.autocast('cuda', enabled=use_amp):
                    outputs = model(images, return_color_embed=use_contrast)
                    filtered_targets = {}
                    filtered_outputs = {}
                    for name in task_names:
                        mask = labels[name] >= 0
                        if mask.sum() > 0:
                            filtered_targets[name] = labels[name][mask]
                            filtered_outputs[name] = outputs[name][mask]
                    if not filtered_outputs:
                        continue
                    loss, loss_dict = criterion(filtered_outputs, filtered_targets)
                    # 类间对比损失（度量学习）：在 color embedding 上拉近同类、推远异类，
                    # 直接攻击 crimson↔red 类间可分性。仅在非 mixup/cutmix 的干净 batch
                    # 上计算——mixup 产出的是软标签，不能作为对比损失的硬标签。
                    if use_contrast and 'color_embed' in outputs and 'color' in filtered_targets:
                        cmask = labels['color'] >= 0
                        con_loss = contrast_criterion(
                            outputs['color_embed'][cmask], labels['color'][cmask])
                        if con_loss is not None:
                            loss = loss + args.color_contrast_loss * con_loss
                            loss_dict['color_contrast'] = con_loss.item()
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()

            epoch_loss += loss.item()
            n_batches += 1
            for name in task_names:
                if name in loss_dict:
                    task_loss_sum[name] += loss_dict[name]

        scheduler.step()

        avg_loss = epoch_loss / max(n_batches, 1)

        # --- 验证 ---
        if getattr(args, 'selection_metric', 'accuracy') == 'macro_f1':
            accs, selection_score = evaluate(model, val_loader, device, task_names, return_metrics=True)
        else:
            accs = evaluate(model, val_loader, device, task_names)
            selection_score = sum(accs.values()) / len(accs)
        avg_acc = sum(accs.values()) / len(accs)

        # 打印
        acc_str = " | ".join(["{}: {:.1%}".format(name, accs[name]) for name in task_names])
        print("[Epoch {}/{}] Loss: {:.4f} | {}".format(
            epoch + 1, args.epochs, avg_loss, acc_str))

        # 打印任务权重（如果使用 uncertainty weighting）
        if not args.no_uncertainty_weighting:
            weights_str = " | ".join([
                "{}: {:.3f}".format(name, torch.exp(-criterion.log_vars[name]).item())
                for name in task_names
            ])
            print("  Task weights: {}".format(weights_str))

        # TensorBoard 记录
        tb_writer.add_scalar('train/total_loss', avg_loss, epoch)
        for name in task_names:
            tb_writer.add_scalar('train/loss_{}'.format(name), task_loss_sum[name] / max(n_batches, 1), epoch)
            tb_writer.add_scalar('val/acc_{}'.format(name), accs[name], epoch)
            if not args.no_uncertainty_weighting:
                tb_writer.add_scalar('weights/{}'.format(name), torch.exp(-criterion.log_vars[name]).item(), epoch)

        tb_writer.add_scalar('val/avg_acc', avg_acc, epoch)

        # 保存最优模型
        if selection_score > best_avg_acc:
            best_avg_acc = selection_score
            no_improve_count = 0
            _safe_torch_save({
                **manifest_metadata,
                'model_state_dict': model.state_dict(),
                'epoch': epoch,
                'best_acc': avg_acc,
                'selection_metric': getattr(args, 'selection_metric', 'accuracy'),
                'selection_score': selection_score,
                'task_names': task_names,
                'seed': args.seed, 'val_seed': val_seed,
                'val_ratio': args.val_ratio, 'img_size': args.img_size,
                'backbone': args.backbone, 'decision_rules': 'softmax_tta_thresholds_v1',
            }, os.path.join(weights_dir, 'best_multitask{}.pth'.format(tag_suffix)))
            print("  -> New best validation {}: {:.1%}".format(selection_metric, best_avg_acc))
        else:
            no_improve_count += 1
            if no_improve_count >= patience:
                print("Early stopping at epoch {} (no improvement for {} epochs)".format(epoch + 1, patience))
                break

        # 定期保存
        if (epoch + 1) % 10 == 0:
            _safe_torch_save({
                **manifest_metadata,
                'model_state_dict': model.state_dict(),
                'epoch': epoch,
                'task_names': task_names,
            }, os.path.join(weights_dir, 'multitask_epoch_{}{}.pth'.format(epoch + 1, tag_suffix)))

        # ---- 断点检查点：每轮落盘，保证任何时刻被打断都能续跑 ----
        _safe_torch_save({
            **manifest_metadata,
            'model_state_dict': model.state_dict(),
            'criterion_state_dict': criterion.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'scaler_state_dict': scaler.state_dict() if scaler is not None else None,
            'epoch': epoch,
            'best_avg_acc': best_avg_acc,
            'no_improve_count': no_improve_count,
            'task_names': task_names,
            'finished': False,
            'seed': args.seed, 'val_seed': val_seed,
            'val_ratio': args.val_ratio, 'img_size': args.img_size,
            'backbone': args.backbone, 'decision_rules': 'softmax_tta_thresholds_v1',
        }, res_path)
        _write_run_status(weights_dir, args.tag, False, epoch, best_avg_acc,
                          {'phase': 'training', 'target_epochs': args.epochs}, selection_metric=selection_metric)

        # ---- 时间预算：单次工具调用约 10 分钟上限，到点干净退出，下次 --resume 继续 ----
        if args.max_minutes and (time.time() - t_start) > args.max_minutes * 60:
            print('[Budget] 已达 {:.1f} 分钟预算，于 epoch {}/{} 保存并暂停（--resume 可继续）'.format(
                args.max_minutes, epoch + 1, args.epochs))
            return

    # 保存最终模型
    _safe_torch_save({
        **manifest_metadata,
        'model_state_dict': model.state_dict(),
        'epoch': epoch,
        'task_names': task_names,
    }, os.path.join(weights_dir, 'final_multitask{}.pth'.format(tag_suffix)))

    # 标记完成：--resume 时据此判断无需再跑（同时供外部驱动/进度跟踪读取）
    _safe_torch_save({
        **manifest_metadata,
        'model_state_dict': model.state_dict(),
        'criterion_state_dict': criterion.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict(),
        'scaler_state_dict': scaler.state_dict() if scaler is not None else None,
        'epoch': epoch,
        'best_avg_acc': best_avg_acc,
        'no_improve_count': no_improve_count,
        'task_names': task_names,
        'finished': True,
        'seed': args.seed, 'val_seed': val_seed,
        'val_ratio': args.val_ratio, 'img_size': args.img_size,
        'backbone': args.backbone, 'decision_rules': 'softmax_tta_thresholds_v1',
    }, res_path)
    _write_run_status(weights_dir, args.tag, True, epoch, best_avg_acc,
                      {'phase': 'done', 'target_epochs': args.epochs,
                       'selection_metric':selection_metric}, selection_metric=selection_metric)

    print("\nTraining complete. Best validation {}: {:.1%}".format(selection_metric, best_avg_acc))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="多任务舌诊模型训练")
    parser.add_argument('--manifest', default='outputs/training_data_v3/classification.json', help='Frozen classification manifest from prepare_training_data.py')
    parser.add_argument('--selection-metric', choices=['accuracy','macro_f1'], default='accuracy')
    parser.add_argument('--img-size', type=int, default=300)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--epochs', type=int, default=80)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--val-ratio', type=float, default=0.15)
    parser.add_argument('--label-smoothing', type=float, default=0.05)
    parser.add_argument('--no-uncertainty-weighting', action='store_true', help='禁用动态任务权重')
    parser.add_argument('--mixup-alpha', type=float, default=0.2, help='Mixup alpha (0=禁用)')
    parser.add_argument('--cutmix-alpha', type=float, default=0.0, help='CutMix alpha (0=禁用, 建议与mixup二选一)')
    parser.add_argument('--class-weighted-loss', action='store_true', default=True, help='启用类别加权损失（默认开启）')
    parser.add_argument('--no-class-weighted-loss', dest='class_weighted_loss', action='store_false',
                        help='关闭类别加权损失。注意：数据已过采样平衡过，再叠逆频率权重属二次校正，'
                             '会把少数类（如 crimson）推向过预测')
    parser.add_argument('--tag', type=str, default='',
                        help='对照实验标签。非空时权重保存为 best_multitask_<tag>.pth 等，不覆盖基线模型')
    parser.add_argument('--focal-loss', action='store_true', default=True, help='启用 Focal Loss（默认开启，应对类别不平衡）')
    parser.add_argument('--no-focal-loss', dest='focal_loss', action='store_false', help='关闭 Focal Loss，使用交叉熵对照')
    parser.add_argument('--focal-alpha', type=float, default=0.25, help='Focal Loss alpha')
    parser.add_argument('--focal-gamma', type=float, default=2.0, help='Focal Loss gamma')
    parser.add_argument('--backbone', type=str, default='b0', choices=['b0', 'b1', 'b2', 'b3'], help='EfficientNet backbone')
    parser.add_argument('--num-workers', type=int, default=4, help='DataLoader 工作进程数（GPU 建议 4-8）')
    parser.add_argument('--patience', type=int, default=15, help='早停耐心值（连续N轮无提升则停止）')
    parser.add_argument('--device', type=str, default='auto', help='训练设备: auto/cpu/cuda:0')
    parser.add_argument('--seed', type=int, default=42, help='随机种子（控制初始化/划分/shuffle，用于多种子对照）')
    parser.add_argument('--val-seed', type=int, default=42,
                        help='独立验证划分种子；对照实验固定此项。默认沿用训练 seed')
    parser.add_argument('--deterministic', action='store_true', default=False,
                        help='启用 cudnn 确定性（对照实验建议开，会略慢）')
    parser.add_argument('--color-focus-aug', action='store_true', default=False,
                        help='color 类加权色彩增强：对 crimson/red 样本施加更强的色彩/白平衡抖动，'
                             '针对 color 任务最弱类 crimson 的邻近色彩混淆（对照实验用，建议 --deterministic）')
    parser.add_argument('--color-contrast-loss', type=float, default=0.0,
                        help='color 类间对比损失(SupCon)权重，0=关闭（默认，不改变原有行为）。'
                             '在 color embedding 上拉近同类/推远异类，攻 crimson↔red 类间可分性')
    parser.add_argument('--color-contrast-temp', type=float, default=0.07,
                        help='SupCon 温度系数，越小类间推得越开（常用 0.05~0.1）')
    parser.add_argument('--color-contrast-focus', type=str, default='01',
                        help='参与对比的类别下标："01"=仅 crimson/red（默认，聚焦难分对），"all"=全部类')
    parser.add_argument('--weak-class-boost', type=str, default='',
                        help='最弱类损失重加权，格式 "task:class:factor"（逗号分隔多条）。'
                             '例 "color:0:3.0" = 把 color 任务 crimson(0) 的损失权重再放大 3 倍。'
                             '直接扩大该类决策区域、提 recall，攻 crimson recall 偏低。默认空=关闭')
    parser.add_argument('--color-contrast-anchor-weights', type=str, default='',
                        help='SupCon 锚点按类加权，格式 "class:factor"（逗号分隔）。'
                             '例 "0:3.0" = crimson 锚点的对比损失权重 ×3，把对称对比损失改成'
                             '非对称、抵消 red 样本量主导。默认空=等权（原行为）')
    parser.add_argument('--resume', action='store_true', default=False,
                        help='从 multitask_resume_<tag>.pt 断点续训（长训分片执行用；默认关闭，不改变原有行为）')
    parser.add_argument('--max-minutes', type=float, default=0.0,
                        help='本次运行的时间预算（分钟），到点保存检查点并干净退出，下次 --resume 继续；0=不限')
    args = parser.parse_args()
    train(args)
