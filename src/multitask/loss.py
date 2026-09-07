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


def focal_loss(logits, targets, alpha=0.25, gamma=2.0, label_smoothing=0.0, weight=None):
    """Focal Loss

    FL(p_t) = -alpha * (1 - p_t)^gamma * log(p_t)

    对难分类样本（低置信度）给予更高权重，
    对易分类样本（高置信度）降权，
    配合 alpha 平衡正负样本。

    Args:
        alpha: 类别平衡因子，0.25 关注难分类的正样本
        gamma: 聚焦参数，>0 时降低易分类样本权重
        weight: 各类别权重（可选）
    """
    if label_smoothing > 0:
        num_classes = logits.size(-1)
        soft_targets = F.one_hot(targets, num_classes).float()
        soft_targets = soft_targets * (1 - label_smoothing) + label_smoothing / num_classes
        log_probs = F.log_softmax(logits, dim=-1)
        loss = -(soft_targets * log_probs).sum(dim=-1)
        probs = F.softmax(logits, dim=-1)
        pt = probs.gather(1, targets.unsqueeze(1)).squeeze(1)
        focal_weight = (1 - pt) ** gamma
        loss = loss * focal_weight
        if weight is not None:
            sample_weight = weight[targets]
            loss = loss * sample_weight
        return loss.mean()
    else:
        ce = F.cross_entropy(logits, targets, reduction='none', weight=weight)
        pt = torch.exp(-ce)
        loss = alpha * (1 - pt) ** gamma * ce
        return loss.mean()


class MultiTaskLoss(nn.Module):
    """多任务损失: 自动学习各任务权重 + 类别不平衡处理

    使用 Uncertainty Weighting (Kendall et al., CVPR 2018):
    L = sum_i (1 / (2 * sigma_i^2)) * L_i + log(sigma_i)

    sigma_i 是可学习参数，代表任务 i 的不确定性。
    不确定性高的任务会自动降权。

    同时支持 class_weight 和 Focal Loss 来处理类内不平衡。
    """

    def __init__(self, task_names, use_uncertainty_weighting=True, label_smoothing=0.1,
                 class_weights=None, use_focal_loss=False, focal_alpha=0.25, focal_gamma=2.0):
        """
        Args:
            task_names: 任务名称列表
            use_uncertainty_weighting: 是否使用动态任务权重
            label_smoothing: 标签平滑系数
            class_weights: dict of {task_name: tensor(num_classes)} 各任务的类别权重
            use_focal_loss: 是否使用 Focal Loss 替代 CrossEntropy
            focal_alpha: Focal Loss 的 alpha 参数
            focal_gamma: Focal Loss 的 gamma 参数
        """
        super().__init__()
        self.task_names = task_names
        self.use_uw = use_uncertainty_weighting
        self.label_smoothing = label_smoothing
        self.class_weights = class_weights
        self.use_focal_loss = use_focal_loss
        self.focal_alpha = focal_alpha
        self.focal_gamma = focal_gamma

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
                weight = self.class_weights[name].to(logits.device)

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
