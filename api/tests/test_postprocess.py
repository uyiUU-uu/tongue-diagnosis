# -*- coding: utf-8 -*-
"""
postprocess 模块单测（纯逻辑，不需要 GPU/真实模型）

覆盖:
  - fuse_with_detection: 分类与 YOLO 四象限交叉验证（一致提升 / 冲突惩罚 + conflict 标志）
  - enhance_indent_prediction: TTA 稳定性、中央惩罚、边缘 boost、下限兜底
"""
import pytest

from api.config import settings
from api.schemas.responses import ClassificationResult
from api.services.postprocess import fuse_with_detection, enhance_indent_prediction


class FakeDet:
    """带 to_dict() 的假检测结果"""

    def __init__(self, detections, w=100, h=100):
        self._d = {"image_width": w, "image_height": h, "detections": detections}

    def to_dict(self):
        return self._d


def make_cls(name_raw, prob, task="crack"):
    """构造 ClassificationResult（name_raw 中文名由 name 提供）"""
    return ClassificationResult(
        name=f"{task}:{name_raw}", name_raw=name_raw, probability=prob,
        probs=[prob, round(1 - prob, 4)],
    )


def det_box(class_name, x1=10, y1=10, x2=30, y2=30):
    return {"class_name": class_name, "x1": x1, "y1": y1, "x2": x2, "y2": y2}


# ============================================================
#  fuse_with_detection
# ============================================================

def test_fuse_both_positive_boosts():
    """分类'有' + YOLO 检出 → ×1.08"""
    cls = {"crack": make_cls("crack", 0.6)}
    det = FakeDet([det_box("裂纹")])
    out = fuse_with_detection(cls, det)["crack"]
    assert out.probability == pytest.approx(0.6 * 1.08)
    assert out.conflict == ""


def test_fuse_both_negative_boosts():
    """分类'无' + YOLO 未检出 → ×1.05"""
    cls = {"crack": make_cls("normal", 0.8)}
    det = FakeDet([])
    out = fuse_with_detection(cls, det)["crack"]
    assert out.probability == pytest.approx(0.8 * 1.05)


def test_fuse_conflict_cls_pos_yolo_neg():
    """分类'有' + YOLO 未检出 → ×0.85 惩罚 + conflict 标志"""
    cls = {"crack": make_cls("crack", 0.6)}
    det = FakeDet([])
    out = fuse_with_detection(cls, det)["crack"]
    assert out.probability == pytest.approx(0.6 * 0.85)
    assert out.conflict == "cls_pos_yolo_neg"


def test_fuse_conflict_cls_neg_yolo_pos():
    """分类'无' + YOLO 检出 → ×0.8 惩罚 + conflict 标志"""
    cls = {"crack": make_cls("normal", 0.9)}
    det = FakeDet([det_box("裂纹")])
    out = fuse_with_detection(cls, det)["crack"]
    assert out.probability == pytest.approx(0.9 * 0.8)
    assert out.conflict == "cls_neg_yolo_pos"


def test_fuse_caps_at_floor():
    """惩罚后不低于 0.1（PROB_FLOOR）"""
    cls = {"crack": make_cls("normal", 0.05)}
    det = FakeDet([det_box("裂纹")])
    out = fuse_with_detection(cls, det)["crack"]
    assert out.probability >= 0.1


# ============================================================
#  enhance_indent_prediction
# ============================================================

@pytest.fixture(autouse=True)
def _fixed_indent_config(monkeypatch):
    """固定齿痕增强的 config 参数，保证测试与部署配置无关"""
    monkeypatch.setattr(settings, "indent_edge_width_ratio", 0.15)
    monkeypatch.setattr(settings, "indent_spatial_center_penalty", 0.7)
    monkeypatch.setattr(settings, "indent_tta_stability_threshold", 0.3)
    monkeypatch.setattr(settings, "indent_min_confidence_after_enhance", 0.25)


def _indent_cls(prob):
    return {"indent": make_cls("indentation", prob, task="indent")}


def test_enhance_no_indent_unchanged():
    """分类结果里没有 indent → 原样返回"""
    cls = {"crack": make_cls("normal", 0.9)}
    assert enhance_indent_prediction(cls, FakeDet([])) is cls


def test_enhance_tta_unstable_penalty():
    """TTA 不稳定（diff 0.5 > 0.3）→ ×0.85"""
    cls = _indent_cls(0.8)
    out = enhance_indent_prediction(cls, FakeDet([]),
                                    orig_indent_probs=[0.9, 0.1],
                                    flip_indent_probs=[0.4, 0.6])["indent"]
    assert out.probability == pytest.approx(0.8 * 0.85)


def test_enhance_center_penalty():
    """YOLO 齿痕框在舌体中央 → ×0.7（齿痕不该出现在正中央）"""
    cls = _indent_cls(0.9)
    # 框中心 ≈ (0.5, 0.5)
    det = FakeDet([det_box("齿痕", x1=40, y1=40, x2=60, y2=60)])
    out = enhance_indent_prediction(cls, det)["indent"]
    assert out.probability == pytest.approx(0.9 * 0.7)


def test_enhance_edge_boost():
    """YOLO 齿痕框在边缘 + 分类置信度 0.5(<0.6) → ×1.15"""
    cls = _indent_cls(0.5)
    det = FakeDet([det_box("齿痕", x1=0, y1=0, x2=20, y2=20)])  # 中心在 (0.1, 0.1) → 边缘
    out = enhance_indent_prediction(cls, det)["indent"]
    assert out.probability == pytest.approx(0.5 * 1.15)


def test_enhance_floor_bottom():
    """置信度下限兜底 0.25"""
    cls = _indent_cls(0.05)
    det = FakeDet([det_box("齿痕", x1=0, y1=0, x2=20, y2=20)])
    out = enhance_indent_prediction(cls, det)["indent"]
    assert out.probability == pytest.approx(0.25)
