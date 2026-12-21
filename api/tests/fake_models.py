# -*- coding: utf-8 -*-
"""
假模型权重生成器（P2 全链路测试基建）

不提交二进制权重进 git，而是在测试会话启动时现场生成：
- 分割 U-Net：随机初始化后把末层 1x1 卷积清零、偏置置 +3，
  输出恒为"全图都是舌体"的掩码（配合 TONGUE_MAX_TONGUE_AREA_RATIO=1.0
  可通过面积门禁），让 分割→增强→分类→诊断 全链路在 CI 真实跑通。
- 多任务分类模型：纯随机初始化（保存为 {'model_state_dict': ...} 格式），
  输出无意义但形状正确，足以验证链路、鉴权、响应结构。

注意：假模型无法验证"拒诊"类行为（如无舌体图片），相关测试见
test_api.py 中以 TONGUE_FAKE_WEIGHTS 标记跳过的用例，需真实权重验证。
"""
import os


def ensure_fake_weights(weights_root: str) -> dict:
    """在 weights_root 下生成假权重，返回各权重路径。已存在则跳过。"""
    seg_dir = os.path.join(weights_root, "segmentation")
    mt_dir = os.path.join(weights_root, "multitask")
    os.makedirs(seg_dir, exist_ok=True)
    os.makedirs(mt_dir, exist_ok=True)
    seg_path = os.path.join(seg_dir, "best_unet.pth")
    mt_path = os.path.join(mt_dir, "best_multitask.pth")

    import torch

    if not os.path.exists(seg_path):
        from src.segmentation.unet import unet
        model = unet()
        with torch.no_grad():
            model.outc.weight.zero_()
            model.outc.bias.fill_(3.0)  # 恒输出"全图舌体"掩码
        torch.save(model.state_dict(), seg_path)

    if not os.path.exists(mt_path):
        from src.multitask.model import create_multitask_model
        mt = create_multitask_model()
        torch.save({"model_state_dict": mt.state_dict()}, mt_path)

    return {"segmentation": seg_path, "multitask": mt_path}
