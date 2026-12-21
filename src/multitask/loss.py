# -*- coding: utf-8 -*-
"""
Phase 2.2: 多任务损失函数
- 支持固定权重和动态权重（Uncertainty Weighting, Kendall et al. 2018）
- 支持标签平滑
- 支持 Focal Loss（Lin et al., ICCV 2017）应对类别不平衡
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

LOSS_VERSION = 'focal_v2_true_probability_alpha'


def focal_loss(logits, targets, alpha=0.25, gamma=2.0, label_smoothing=0.0, weight=None):
    """Focal Loss

    FL(p_t) = -alpha * (1 - p_t)^gamma * log(p_t)

    对难分类样本（低置信度）给予更高权重，
    对易分类样本（高置信度）降权，
    类别平衡由 weight 控制；标量 alpha 统一缩放所有样本。

    Args:
        alpha: 全局损失缩放系数；类别平衡由 weight 控制
        gamma: 聚焦参数，>0 时降低易分类样本权重
        weight: 各类别权重（可选）
    """
    # Compute p_t from the unweighted prediction, never exp(-weighted CE).
    # Keep the existing target-class weighting convention for smoothed labels.
    ce = F.cross_entropy(logits, targets, reduction='none', label_smoothing=label_smoothing)
    pt = F.softmax(logits, dim=-1).gather(1, targets.unsqueeze(1)).squeeze(1)
    if weight is not None:
        ce = ce * weight[targets]
    return (alpha * (1 - pt) ** gamma * ce).mean()


class MultiTaskLoss(nn.Module):
    """多任务损失: 自动学习各任务权重 + 类别不平衡处理

    使用 Uncertainty Weighting (Kendall et al., CVPR 2018):
    L = sum_i (1 / (2 * sigma_i^2)) * L_i + log(sigma_i)

    sigma_i 是可学习参数，代表任务 i 的不确定性。
    不确定性高的任务会自动降权。

    同时支持 class_weight 和 Focal Loss 来处理类内不平衡。
    """

    def __init__(self, task_names, use_uncertainty_weighting=True, label_smoothing=0.1,
                 class_weights=None, use_focal_loss=False, focal_alpha=0.25, focal_gamma=2.0,
                 weak_class_boost=None):
        """
        Args:
            task_names: 任务名称列表
            use_uncertainty_weighting: 是否使用动态任务权重
            label_smoothing: 标签平滑系数
            class_weights: dict of {task_name: tensor(num_classes)} 各任务的类别权重
            use_focal_loss: 是否使用 Focal Loss 替代 CrossEntropy
            focal_alpha: Focal Loss 的 alpha 参数
            focal_gamma: Focal Loss 的 gamma 参数
            weak_class_boost: dict of {task_name: {class_idx: factor}}，在 class_weights
                之上再对**最弱类**额外放大损失权重（默认 None=不改变原有行为）。
                动机：逆频率权重只能把各类"拉平"，无法让模型偏向保护某个特定弱类；
                crimson recall 78.86%→54.70% 的教训是「边界往 red 侧移动会直接吃掉 crimson」，
                因此需要一个显式把边界推回 crimson 侧的旋钮。仅放大权重、不引入新参数。
        """
        super().__init__()
        self.task_names = task_names
        self.use_uw = use_uncertainty_weighting
        self.label_smoothing = label_smoothing
        self.class_weights = class_weights
        self.use_focal_loss = use_focal_loss
        self.focal_alpha = focal_alpha
        self.focal_gamma = focal_gamma
        self.weak_class_boost = weak_class_boost or {}

        if use_uncertainty_weighting:
            self.log_vars = nn.ParameterDict({
                name: nn.Parameter(torch.zeros(1)) for name in task_names
            })

    def forward(self, outputs, targets):
        total_loss = 0.0
        loss_dict = {}

        for name in self.task_names:
            if name not in outputs or name not in targets:
                continue

            logits = outputs[name]
            labels = targets[name]

            weight = None
            if self.class_weights is not None and name in self.class_weights:
                weight = self.class_weights[name].to(logits.device).float()

            # 最弱类驱动：在（逆频率）类别权重之上，对指定类别再乘一个 boost。
            # 效果 = 扩大该类的决策区域 → 提升 recall（代价是 precision 可能下降）。
            wb = self.weak_class_boost.get(name)
            if wb:
                num_cls = logits.size(-1)
                if weight is None:
                    weight = torch.ones(num_cls, device=logits.device)
                else:
                    weight = weight.clone()
                for ci, factor in wb.items():
                    if 0 <= int(ci) < num_cls:
                        weight[int(ci)] = weight[int(ci)] * float(factor)

            if self.use_focal_loss:
                task_loss = focal_loss(
                    logits, labels,
                    alpha=self.focal_alpha,
                    gamma=self.focal_gamma,
                    label_smoothing=self.label_smoothing,
                    weight=weight,
                )
            else:
                task_loss = F.cross_entropy(
                    logits, labels,
                    label_smoothing=self.label_smoothing,
                    weight=weight,
                )

            if self.use_uw:
                precision = torch.exp(-self.log_vars[name])
                weighted_loss = precision * task_loss + self.log_vars[name]
                total_loss = total_loss + weighted_loss
                loss_dict[name] = task_loss.item()
                loss_dict[name + '_weight'] = precision.item()
            else:
                total_loss = total_loss + task_loss
                loss_dict[name] = task_loss.item()

        loss_dict['total'] = total_loss.item() if isinstance(total_loss, torch.Tensor) else total_loss
        return total_loss, loss_dict


class FixedWeightLoss(nn.Module):
    """固定权重多任务损失"""

    def __init__(self, task_names, weights=None, label_smoothing=0.1):
        super().__init__()
        self.task_names = task_names
        self.label_smoothing = label_smoothing

        if weights is None:
            weights = {name: 1.0 for name in task_names}
        self.weights = weights

    def forward(self, outputs, targets):
        total_loss = 0.0
        loss_dict = {}

        for name in self.task_names:
            if name not in outputs or name not in targets:
                continue

            logits = outputs[name]
            labels = targets[name]
            ce_loss = F.cross_entropy(logits, labels, label_smoothing=self.label_smoothing)
            total_loss = total_loss + self.weights[name] * ce_loss
            loss_dict[name] = ce_loss.item()

        loss_dict['total'] = total_loss.item() if isinstance(total_loss, torch.Tensor) else total_loss
        return total_loss, loss_dict


class SupervisedContrastiveLoss(nn.Module):
    """有监督对比损失（SupCon, Khosla et al. 2020）——用于度量学习

    动机：crimson(深红)↔red(淡红) 的瓶颈是「邻近色彩类间可分性不足」。
    交叉熵只优化分类边界，并不显式约束特征空间里的类间距离，因此两色在
    特征空间中仍然挨得很近。本损失在 color 分支的 embedding 上显式做：
        同类样本互相拉近（类内紧凑） + 异类样本互相推远（类间分离）
    从而直接攻击该瓶颈。

    Args:
        temperature: 温度系数。越小 → 对难负样本惩罚越重、类间推得越开
                     （常用 0.05~0.1）
        focus_classes: 只让指定类别参与对比，如 {0, 1} 表示仅 crimson/red。
                       这样损失全部集中在这对难分上，不扰动 white。
                       None → 全部类别参与
        anchor_weights: dict {class_idx: factor}，按**锚点类别**给每个样本的对比损失
                       加权（默认 None=等权）。用于把「对称」对比损失改成**非对称**：
                       2026-09-19 实测对称 SupCon(focus={0,1}) 虽把 color 精度推高
                       +3.62pp，却让 crimson recall 掉 9.94pp（crimson→red 错分 73→107，
                       边界整体移向 red 侧）。原因是 red 样本更多、在梯度里更占主导。
                       把 crimson(0) 锚点权重调高，可让 crimson 簇更紧、边界推回 crimson 侧。

    Returns:
        loss tensor；若该 batch 无法构成有效正样本对（样本不足/单一类别），
        返回 None，由调用方跳过（避免产生无意义的梯度）。
    """

    def __init__(self, temperature=0.07, focus_classes=None, anchor_weights=None):
        super().__init__()
        self.temperature = temperature
        self.focus_classes = set(focus_classes) if focus_classes else None
        self.anchor_weights = {int(k): float(v) for k, v in anchor_weights.items()} \
            if anchor_weights else None

    def forward(self, features, labels):
        if features is None:
            return None
        if not isinstance(features, torch.Tensor) or features.dim() != 2:
            return None

        # 聚焦子集：只保留 focus_classes 内的样本参与对比
        if self.focus_classes is not None:
            keep = torch.zeros_like(labels, dtype=torch.bool)
            for c in self.focus_classes:
                keep = keep | (labels == c)
            if int(keep.sum()) < 2:
                return None
            features = features[keep]
            labels = labels[keep]

        n = features.size(0)
        if n < 2:
            return None

        # fp32 计算：AMP 下 embedding 可能是 fp16，normalize/matmul 用 fp32 更稳
        f = F.normalize(features.float(), dim=1)
        sim = torch.matmul(f, f.t()) / self.temperature

        self_mask = torch.eye(n, dtype=torch.bool, device=f.device)
        pos_mask = (labels.unsqueeze(0) == labels.unsqueeze(1)) & ~self_mask

        # 没有任何正样本对（例如 batch 内全是不同类）→ 该项无意义
        if int(pos_mask.sum()) == 0:
            return None

        sim = sim.masked_fill(self_mask, float('-inf'))
        log_prob = F.log_softmax(sim, dim=1)
        # 坑：对角被置为 -inf 后，log_softmax 在该位置仍是 -inf；
        # 若直接写 (-inf) * 0 会得到 nan，必须用 torch.where 只在正样本位置取值。
        pos_logprob = torch.where(pos_mask, log_prob, torch.zeros_like(log_prob))
        pos_count = pos_mask.sum(dim=1).clamp(min=1)
        loss = -pos_logprob.sum(dim=1) / pos_count

        # 按锚点类别做非对称加权：crimson 锚点权重调高 → crimson 簇更紧、
        # 边界推回 crimson 侧（对抗"样本多的 red 主导梯度"）。
        if self.anchor_weights:
            w = torch.ones_like(loss)
            for c, factor in self.anchor_weights.items():
                w = torch.where(labels == c, torch.full_like(w, factor), w)
            denom = w.sum().clamp(min=1e-6)
            return (loss * w).sum() / denom
        return loss.mean()
