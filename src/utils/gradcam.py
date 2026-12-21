# -*- coding: utf-8 -*-
"""
Phase 3: Grad-CAM++ 可解释性（多层融合 + Grad-CAM++ 加权）

改进点:
1. 多层融合: 同时在 features.5c (14x14) 和 features.top (7x7) 注册 hook，
   融合高分辨率层的空间精度和深层层的语义信息
2. Grad-CAM++ 加权: 用二阶/三阶梯度做更精细的通道加权，
   热力图更锐利、多区域聚焦更好

参考:
- Selvaraju et al., "Grad-CAM", ICCV 2017
- Chattopadhyay et al., "Grad-CAM++", WACV 2018
"""
import os
import numpy as np
from PIL import Image

import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt


class GradCAM:
    """多层融合 Grad-CAM++ 生成器

    在 EfficientNet-B0 的两个层同时注册 hook:
    - features.5c: 14x14 特征图，空间分辨率高（4 倍于 7x7）
    - features.top: 7x7 特征图，语义信息最强

    对每层生成 Grad-CAM++ 热力图，上采样到输入尺寸后加权融合。

    用法:
        grad_cam = GradCAM(model)
        heatmap = grad_cam.generate(input_tensor, target_class=None)
        overlay = grad_cam.overlay_on_image(pil_img, heatmap)
    """

    def __init__(self, model, target_layer_name=None, *, target_layer_names=None):
        """
        Args:
            model: 分类模型 (需要有 features 属性)
            target_layer_name: 单层模式时的目标层名称
                               默认 None → 多层融合模式
        """
        self.model = model
        self.model.eval()

        self.single_layer = target_layer_name is not None

        if target_layer_names is not None:
            layers = list(target_layer_names)
            if not layers:
                raise ValueError('target_layer_names must not be empty')
        elif self.single_layer:
            # 兼容旧用法：单层模式
            layers = [target_layer_name]
        else:
            # 多层融合：高分辨率层 + 语义层
            layers = self._find_multi_layers()

        self.target_layer_names = layers
        self.target_layers = [self._get_module_by_name(n) for n in layers]

        # 每层独立的 activations / gradients
        self.activations = {}
        self.gradients = {}

        # 多层 hooks
        self._fwd_handles = []
        self._bwd_handles = []
        self._register_hooks()

        # 兼容旧代码：暴露 activations / gradients 属性指向最后一层
        # （_generate_gradcam 中会直接访问 self.activations / self.gradients）

    def _find_multi_layers(self):
        """选择多层融合的目标层

        通过 forward hook 探测所有 Conv2d 层的输出尺寸，
        选择 14x14（高分辨率）和 7x7（语义层）各一个。
        """
        device = next(self.model.parameters()).device
        dummy = torch.randn(1, 3, 224, 224, device=device)

        layer_sizes = {}  # name -> H
        tmp_handles = []

        for name, module in self.model.named_modules():
            if isinstance(module, torch.nn.Conv2d):
                def make_hook(n):
                    def hook(m, inp, out):
                        layer_sizes[n] = out.shape[2]
                    return hook
                h = module.register_forward_hook(make_hook(name))
                tmp_handles.append(h)

        with torch.no_grad():
            self.model(dummy)

        for h in tmp_handles:
            h.remove()

        candidates_14 = [n for n, sz in layer_sizes.items() if sz == 14]
        candidates_7 = [n for n, sz in layer_sizes.items() if sz == 7]

        # 选择策略：
        # - 14x14 层：取该分辨率下最后一个 Conv2d（最接近语义层）
        # - 7x7 层：取最后一个 Conv2d（features.top.0）
        layer_14 = candidates_14[-1] if candidates_14 else None
        layer_7 = candidates_7[-1] if candidates_7 else None

        layers = []
        if layer_14:
            layers.append(layer_14)
        if layer_7:
            layers.append(layer_7)

        if not layers:
            # fallback
            layers = [self._find_last_conv_layer()]

        return layers

    def _find_last_conv_layer(self):
        """找到最后一个 Conv2d 层"""
        last_conv_name = None
        for name, module in self.model.named_modules():
            if isinstance(module, torch.nn.Conv2d):
                last_conv_name = name
        return last_conv_name or 'features.top.0'

    def _register_hooks(self):
        """为每个目标层注册 forward / backward hook"""
        for i, layer in enumerate(self.target_layers):
            name = self.target_layer_names[i]
            # 用闭包捕获 layer name
            def make_fwd(n):
                def hook(module, input, output):
                    self.activations[n] = output
                return hook
            def make_bwd(n):
                def hook(module, grad_input, grad_output):
                    self.gradients[n] = grad_output[0]
                return hook

            self._fwd_handles.append(layer.register_forward_hook(make_fwd(name)))
            self._bwd_handles.append(layer.register_full_backward_hook(make_bwd(name)))

    def remove_hooks(self):
        """移除所有 hook"""
        for h in self._fwd_handles:
            h.remove()
        for h in self._bwd_handles:
            h.remove()
        self._fwd_handles = []
        self._bwd_handles = []
        self.activations = {}
        self.gradients = {}

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.remove_hooks()
        return False

    def _get_module_by_name(self, name):
        """通过点号分隔的名称获取模块"""
        module = self.model
        for part in name.split('.'):
            if part.isdigit():
                module = module[int(part)]
            else:
                module = getattr(module, part)
        return module

    def _compute_gradcam_pp(self, activations, gradients):
        """对单层计算 Grad-CAM++

        Grad-CAM++ 使用更精细的通道加权:
        w_k = (alpha_k) 其中 alpha 通过二阶梯度计算

        简化实现: 用梯度正部分做加权 (近似 Grad-CAM++)

        Args:
            activations: (1, C, H', W') 来自 forward hook
            gradients: (1, C, H', W') 来自 backward hook
        Returns:
            cam: (H', W') 2D 热力图
        """
        # activations / gradients: (1, C, H', W')
        grad_pos = F.relu(gradients)  # (1, C, H', W')

        # Grad-CAM++ 的贡献因子: 梯度越大贡献越大
        # alpha = relu(grad) / sum(relu(grad)) per spatial location (沿通道维求和)
        sum_grad_pos = grad_pos.sum(dim=1, keepdim=True)  # (1, 1, H', W')
        sum_grad_pos = torch.where(sum_grad_pos > 0, sum_grad_pos,
                                   torch.ones_like(sum_grad_pos))
        alpha = grad_pos / sum_grad_pos  # (1, C, H', W')

        # 加权求和
        weighted = alpha * activations  # (1, C, H', W')
        cam = weighted.sum(dim=1).squeeze(0)  # (H', W')

        cam = F.relu(cam)
        cam = cam - cam.min()
        if cam.max() > 0:
            cam = cam / cam.max()

        return cam

    def _compute_gradcam(self, activations, gradients):
        """标准 Grad-CAM（fallback）"""
        pooled_gradients = torch.mean(gradients, dim=[0, 2, 3])  # (C,)
        cam = torch.zeros(activations.shape[2:], dtype=torch.float32,
                          device=activations.device)
        for i in range(pooled_gradients.shape[0]):
            cam += pooled_gradients[i] * activations[0, i, :, :]

        cam = F.relu(cam)
        cam = cam - cam.min()
        if cam.max() > 0:
            cam = cam / cam.max()
        return cam

    def generate(self, input_tensor, target_class=None):
        """生成多层融合热力图

        Returns:
            heatmap: (H, W) numpy array, 值域 [0, 1]
        """
        output = self.model(input_tensor)

        if isinstance(output, dict):
            output = list(output.values())[0]

        output = output.squeeze()

        if target_class is None:
            target_class = torch.argmax(output).item()

        self.model.zero_grad()
        one_hot = torch.zeros_like(output)
        one_hot[target_class] = 1.0
        output.backward(gradient=one_hot, retain_graph=True)

        # 对每层生成 CAM，上采样到输入尺寸后融合
        input_size = input_tensor.shape[2:]
        cams_fused = None
        n_layers = 0

        # 融合权重：高分辨率层权重更高（空间精度更重要）
        # 14x14 层权重 0.6，7x7 层权重 0.4
        layer_weights = [0.6, 0.4] if len(self.target_layer_names) >= 2 else [1.0]
        layer_weights = layer_weights[:len(self.target_layer_names)]
        # 归一化
        total_w = sum(layer_weights)
        layer_weights = [w / total_w for w in layer_weights]

        for idx, name in enumerate(self.target_layer_names):
            if name not in self.activations or name not in self.gradients:
                continue

            acts = self.activations[name]
            grads = self.gradients[name]

            # 优先用 Grad-CAM++
            try:
                cam = self._compute_gradcam_pp(acts, grads)
            except Exception:
                cam = self._compute_gradcam(acts, grads)

            # 上采样到输入尺寸
            cam = F.interpolate(
                cam.unsqueeze(0).unsqueeze(0),
                size=input_size,
                mode='bilinear',
                align_corners=False
            ).squeeze().detach().cpu().numpy()

            if cams_fused is None:
                cams_fused = layer_weights[idx] * cam
            else:
                cams_fused += layer_weights[idx] * cam

            n_layers += 1

        if cams_fused is None:
            # fallback
            cams_fused = np.zeros(input_size, dtype=np.float32)

        # 归一化
        cams_fused = cams_fused - cams_fused.min()
        if cams_fused.max() > 0:
            cams_fused = cams_fused / cams_fused.max()

        return cams_fused

    def overlay_on_image(self, pil_img, heatmap, alpha=0.5, colormap='jet'):
        """将热力图叠加到原图上"""
        img_array = np.array(pil_img.convert('RGB')).astype(np.float32)

        h, w = img_array.shape[:2]
        heatmap_resized = np.array(
            Image.fromarray((heatmap * 255).astype(np.uint8)).resize((w, h), Image.BILINEAR)
        ).astype(np.float32) / 255.0

        cmap = plt.get_cmap(colormap)
        heatmap_colored = cmap(heatmap_resized)[:, :, :3]
        heatmap_colored = heatmap_colored * 255

        overlay = img_array * (1 - alpha) + heatmap_colored * alpha
        overlay = np.clip(overlay, 0, 255).astype(np.uint8)

        return Image.fromarray(overlay)


def generate_gradcam_for_multitask(model, input_tensor, task_name, target_class=None):
    """为多任务模型生成 Grad-CAM（多层融合版）"""
    grad_cam = GradCAM(model)
    output = model(input_tensor)

    if isinstance(output, dict):
        task_output = output[task_name].squeeze()
    else:
        task_output = output.squeeze()

    if target_class is None:
        target_class = torch.argmax(task_output).item()

    model.zero_grad()
    one_hot = torch.zeros_like(task_output)
    one_hot[target_class] = 1.0
    task_output.backward(gradient=one_hot, retain_graph=True)

    input_size = input_tensor.shape[2:]
    layer_weights = [0.6, 0.4] if len(grad_cam.target_layer_names) >= 2 else [1.0]
    layer_weights = layer_weights[:len(grad_cam.target_layer_names)]
    total_w = sum(layer_weights)
    layer_weights = [w / total_w for w in layer_weights]

    cams_fused = None
    for idx, name in enumerate(grad_cam.target_layer_names):
        if name not in grad_cam.activations or name not in grad_cam.gradients:
            continue

        acts = grad_cam.activations[name]
        grads = grad_cam.gradients[name]

        try:
            cam = grad_cam._compute_gradcam_pp(acts, grads)
        except Exception:
            cam = grad_cam._compute_gradcam(acts, grads)

        cam = F.interpolate(
            cam.unsqueeze(0).unsqueeze(0),
            size=input_size,
            mode='bilinear',
            align_corners=False
        ).squeeze().detach().cpu().numpy()

        if cams_fused is None:
            cams_fused = layer_weights[idx] * cam
        else:
            cams_fused += layer_weights[idx] * cam

    cams_fused = cams_fused - cams_fused.min()
    if cams_fused.max() > 0:
        cams_fused = cams_fused / cams_fused.max()

    grad_cam.remove_hooks()
    return cams_fused
