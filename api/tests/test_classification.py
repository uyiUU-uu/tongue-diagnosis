# -*- coding: utf-8 -*-
"""
classification 模块单测（不需要 GPU/真实模型，用 fake 模型）

覆盖:
  - predict_with_threshold: 二分类 F1 阈值 / 多分类 argmax
  - classify: 单次前向 与 TTA 的行为一致性、输出字段完整性
"""
import torch

from api.schemas.responses import ClassificationResult
from api.services.classification import (
    classify,
    predict_with_threshold,
    TASK_ORDER,
)


class FakeModel:
    """返回可控 logits 的假模型（忽略输入）"""

    def __init__(self, logits: dict):
        self._logits = {k: torch.tensor(v) for k, v in logits.items()}

    def __call__(self, x):
        return {k: v.unsqueeze(0) for k, v in self._logits.items()}


class SeqModel(FakeModel):
    """按调用顺序返回不同 logits（用于模拟 TTA 的 orig/flip 两次前向）"""

    def __init__(self, first: dict, second: dict):
        super().__init__(first)
        self._second = {k: torch.tensor(v) for k, v in second.items()}
        self.calls = 0

    def __call__(self, x):
        out = self._logits if self.calls == 0 else self._second
        self.calls += 1
        return {k: v.unsqueeze(0) for k, v in out.items()}


def _dummy_input():
    return torch.zeros(1, 3, 224, 224)


def test_predict_with_threshold_binary():
    """二分类用 F1 优化阈值而非 0.5（crack=0.58, indent=0.37）"""
    # crack 正类概率 0.55 → >0.37 判 indent 正例，但 <0.58 不应判 crack 正例
    assert predict_with_threshold("crack", torch.tensor([0.57, 0.43])) == 1  # normal
    assert predict_with_threshold("crack", torch.tensor([0.60, 0.40])) == 0  # crack
    # indent 阈值低（0.37）
    assert predict_with_threshold("indent", torch.tensor([0.40, 0.60])) == 0  # indentation
    assert predict_with_threshold("indent", torch.tensor([0.30, 0.70])) == 1  # normal


def test_predict_with_threshold_multiclass():
    """三分类用 argmax"""
    assert predict_with_threshold("color", torch.tensor([0.2, 0.7, 0.1])) == 1  # red


def test_classify_output_fields():
    """classify 输出含 probs / tta_diff / name_raw"""
    model = FakeModel({
        "color": [[0.1, 0.7, 0.2]],
        "coated": [[0.3, 0.6, 0.1]],
        "crack": [[0.6, 0.4]],
        "indent": [[0.2, 0.8]],
    })
    result = classify(model, _dummy_input())
    assert set(result.keys()) == set(TASK_ORDER)
    for task, cr in result.items():
        assert isinstance(cr, ClassificationResult)
        assert cr.name_raw
        assert cr.probs  # 完整概率分布已保存
        assert abs(sum(cr.probs) - 1.0) < 0.01  # softmax 和为 1


def test_classify_tta_averages_softmax():
    """TTA = 原图与翻转 softmax 的平均；无翻转时为单次概率"""
    # 原图输入 → logits_orig；翻转输入 → logits_flip
    model = SeqModel(
        {"color": [0.2, 0.6, 0.2]},
        {"color": [0.5, 0.3, 0.2]},
    )
    # TTA：第一次调用(orig) + 第二次调用(flip)，softmax 平均
    tta = classify(model, _dummy_input(), _dummy_input())["color"]
    p_orig = torch.softmax(torch.tensor([0.2, 0.6, 0.2]), dim=0)
    p_flip = torch.softmax(torch.tensor([0.5, 0.3, 0.2]), dim=0)
    avg = (p_orig + p_flip) / 2
    assert tta.probs == [round(float(x), 4) for x in avg.tolist()]
    assert tta.tta_diff == round(float((p_orig - p_flip).abs().max().item()), 4)

    # 非 TTA：只调用一次，probs = softmax(orig)
    single_model = FakeModel({"color": [0.2, 0.6, 0.2]})
    single = classify(single_model, _dummy_input())["color"]
    assert single.probs == [round(float(x), 4) for x in p_orig.tolist()]
    assert single.tta_diff == 0.0
