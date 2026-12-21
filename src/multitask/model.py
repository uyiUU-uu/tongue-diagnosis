# -*- coding: utf-8 -*-
"""
Phase 2.1: 多任务舌诊模型
共享 EfficientNet backbone + 4 个任务专属分类头

支持 B0/B2/B3 三种 backbone 规格，默认 B0（兼容已有权重）。

输出:
  - color:  3 类 (crimson/red/white)
  - coated: 3 类 (nocoated/white/yellow)
  - crack:  2 类 (crack/normal)
  - indent: 2 类 (indentation/normal)
"""
import torch
import torch.nn as nn

from src.models.efficientnet import EfficientNet


# EfficientNet 各规格参数
BACKBONE_CONFIGS = {
    'b0': {'width': 1.0, 'depth': 1.0, 'feature_dim': 1280},
    'b1': {'width': 1.0, 'depth': 1.1, 'feature_dim': 1280},
    'b2': {'width': 1.1, 'depth': 1.2, 'feature_dim': 1408},
    'b3': {'width': 1.2, 'depth': 1.4, 'feature_dim': 1536},
}


class MultiTaskTongueNet(nn.Module):
    """多任务舌诊模型: 1 个共享 backbone + 4 个 task head"""

    def __init__(self, backbone=None, num_color=3, num_coated=3, num_crack=2, num_indent=2,
                 dropout_rate=0.2, feature_dim=1280, backbone_name='b0'):
        super().__init__()

        self.backbone_name = backbone_name

        # 共享特征提取器
        if backbone is None:
            cfg = BACKBONE_CONFIGS.get(backbone_name, BACKBONE_CONFIGS['b0'])
            backbone = EfficientNet(
                width_coefficient=cfg['width'],
                depth_coefficient=cfg['depth'],
                dropout_rate=dropout_rate,
                num_classes=cfg['feature_dim'],
            )
            feature_dim = cfg['feature_dim']
        self.features = backbone.features
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.feature_dim = feature_dim

        # 共享的 dropout
        self.dropout = nn.Dropout(p=dropout_rate, inplace=True)

        # 4 个任务专属分类头（带 BatchNorm 增强泛化）
        self.head_color = nn.Sequential(
            nn.Linear(feature_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.2),
            nn.Linear(256, num_color),
        )
        self.head_coated = nn.Sequential(
            nn.Linear(feature_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.2),
            nn.Linear(256, num_coated),
        )
        self.head_crack = nn.Sequential(
            nn.Linear(feature_dim, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.2),
            nn.Linear(128, num_crack),
        )
        self.head_indent = nn.Sequential(
            nn.Linear(feature_dim, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.2),
            nn.Linear(128, num_indent),
        )

    def extract_features(self, x):
        """提取共享特征"""
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.dropout(x)
        return x

    def color_embed(self, feat):
        """取 color head 的 256 维中间 embedding（Linear→BN→ReLU→Dropout）

        用于度量学习/类间对比损失：在 color 任务的特征子空间里直接优化类间可分性。
        复用 head_color 的前 4 层，不新增参数 → state_dict 键名不变，兼容已有权重。
        """
        h = self.head_color[0](feat)
        h = self.head_color[1](h)
        h = self.head_color[2](h)
        h = self.head_color[3](h)
        return h

    def forward(self, x, return_color_embed=False):
        """前向传播，返回 4 个任务的 logits

        Args:
            return_color_embed: 为 True 时额外返回 'color_embed'（color 分支 256 维特征，
                                供类间对比损失使用）。默认 False → 行为与原来完全一致。
        """
        feat = self.extract_features(x)
        out = {
            'color':  self.head_color(feat),
            'coated': self.head_coated(feat),
            'crack':  self.head_crack(feat),
            'indent': self.head_indent(feat),
        }
        if return_color_embed:
            out['color_embed'] = self.color_embed(feat)
        return out

    def load_pretrained_backbone(self, weight_path, device='cpu'):
        """加载 ImageNet 预训练权重到 backbone"""
        weights_dict = torch.load(weight_path, map_location=device)
        own_state = self.state_dict()

        loaded = 0
        for k, v in weights_dict.items():
            if k in own_state and own_state[k].shape == v.shape:
                own_state[k].copy_(v)
                loaded += 1

        print("[MultiTask] Loaded {}/{} params from pretrained weights".format(loaded, len(weights_dict)))
        return loaded


def create_multitask_model(
    num_color=3, num_coated=3, num_crack=2, num_indent=2,
    backbone_name='b0',
):
    """创建多任务模型实例

    Args:
        backbone_name: 'b0' / 'b2' / 'b3'，默认 'b0' 兼容已有权重
    """
    return MultiTaskTongueNet(
        num_color=num_color,
        num_coated=num_coated,
        num_crack=num_crack,
        num_indent=num_indent,
        backbone_name=backbone_name,
    )
