# -*- coding: utf-8 -*-
"""
后处理模块（从 inference_service 抽取）

1. fuse_with_detection       — 多任务分类 与 YOLO 检测交叉验证融合
2. enhance_indent_prediction — 齿痕二分类置信度增强（TTA 稳定性 + 空间约束）

原代码中的魔法数字在此收敛为命名常量，便于调参与审阅。
"""
from api.config import settings


# ============================================================
#  融合系数：分类 与 YOLO 交叉验证（见 fuse_with_detection）
# ============================================================

# 分类与检测结论一致时提升置信度
FUSE_BOOST_BOTH_POS = 1.08  # 分类"有" + YOLO 检出
FUSE_BOOST_BOTH_NEG = 1.05  # 分类"无" + YOLO 未检出
# 分类与检测结论冲突时惩罚置信度
FUSE_PENALTY_CLS_ALONE = 0.85  # 分类"有" + YOLO 未检出（分类可能误判）
FUSE_PENALTY_YOLO_ALONE = 0.80  # 分类"无" + YOLO 检出（分类可能漏判）
# 置信度边界
PROB_CAP = 0.99    # 上限（融合增强后）
PROB_FLOOR = 0.10  # 下限（融合惩罚后）


def fuse_with_detection(classifications, det_result):
    """多任务分类与 YOLO 检测结果交叉验证融合

    裂纹和齿痕同时由多任务分类头（全局判断）和 YOLO（局部检测）给出。
    交叉验证逻辑：
      - 一致 → 置信度提升；冲突 → 置信度惩罚
      - 冲突时记录 cr.conflict 标志（供异常样本沉淀）
    """
    det_dict = det_result.to_dict() if hasattr(det_result, 'to_dict') else (det_result or {})
    if det_dict.get('enabled', True) is False:
        return classifications
    det_classes = set()
    for det in det_dict.get('boxes', det_dict.get('detections', [])):
        cls_name = det.get('class_name', '')
        if cls_name:
            det_classes.add(cls_name)

    yolo_crack = '裂纹' in det_classes
    yolo_indent = '齿痕' in det_classes

    for task, yolo_positive, opposite_raw in [
        ('crack', yolo_crack, 'normal'),
        ('indent', yolo_indent, 'normal'),
    ]:
        if task not in classifications:
            continue
        cr = classifications[task]
        cls_positive = cr.name_raw != opposite_raw

        cr.conflict = ("cls_pos_yolo_neg" if cls_positive else "cls_neg_yolo_pos") if cls_positive != yolo_positive else ""

        if cls_positive and yolo_positive:
            cr.probability = min(PROB_CAP, cr.probability * FUSE_BOOST_BOTH_POS)
        elif not cls_positive and not yolo_positive:
            cr.probability = min(PROB_CAP, cr.probability * FUSE_BOOST_BOTH_NEG)
        elif cls_positive and not yolo_positive:
            cr.probability = max(PROB_FLOOR, cr.probability * FUSE_PENALTY_CLS_ALONE)
        elif not cls_positive and yolo_positive:
            cr.probability = max(PROB_FLOOR, cr.probability * FUSE_PENALTY_YOLO_ALONE)

    return classifications


# ============================================================
#  齿痕置信度增强常量
# ============================================================

INDENT_TTA_UNSTABLE_FACTOR = 0.85  # TTA 不稳定 → 置信度衰减
INDENT_CENTER_RADIUS = 0.25        # 距舌体中心 < 0.25（归一化）视为中央区域
INDENT_EDGE_BOOST_BELOW = 0.60     # 分类置信度低于此值且框在边缘 → 提升
INDENT_EDGE_BOOST_FACTOR = 1.15
INDENT_EDGE_BOOST_CAP = 0.95


def _get_indent_config():
    """读取齿痕增强的 config 可调项（缺失时用与 settings 相同的默认值兜底）"""
    try:
        return (
            settings.indent_edge_width_ratio,        # 0.15（预留，当前用固定半径判中央）
            settings.indent_spatial_center_penalty,  # 0.7
            settings.indent_tta_stability_threshold,  # 0.3
            settings.indent_min_confidence_after_enhance,  # 0.25
        )
    except AttributeError:
        return 0.15, 0.7, 0.3, 0.25


def enhance_indent_prediction(classifications, det_result,
                              orig_indent_probs=None, flip_indent_probs=None):
    """齿痕准确率后处理增强（任务3核心）

    对齿痕这一高漏判风险的二分类任务做额外 4 路校验：
      1. TTA 稳定性：原图与翻转 softmax 差过大 → 置信度降低
      2. YOLO 空间约束：齿痕框位于舌体中央 → 置信度惩罚（齿痕不会出现在正中央）
      3. 边缘区域加权：分类置信度低但 YOLO 框在边缘 → 适度提升
      4. 置信度下限兜底：惩罚后不低于 min_confidence_after_enhance
    """
    if 'indent' not in classifications:
        return classifications

    cr = classifications['indent']
    cur_prob = cr.probability

    edge_ratio, center_penalty, tta_threshold, min_after = _get_indent_config()

    # 1) TTA 稳定性检查
    if orig_indent_probs is not None and flip_indent_probs is not None:
        try:
            # 齿痕类别是索引 0（indentation）
            orig_indent_p = float(orig_indent_probs[0])
            flip_indent_p = float(flip_indent_probs[0])
            diff = abs(orig_indent_p - flip_indent_p)
            if diff > tta_threshold:
                # 不稳定，降低置信度
                cur_prob = cur_prob * INDENT_TTA_UNSTABLE_FACTOR
        except (IndexError, TypeError):
            pass

    # 2) + 3) YOLO 空间约束 & 边缘加权
    det_dict = det_result.to_dict() if hasattr(det_result, 'to_dict') else (det_result or {})
    detections = det_dict.get('boxes', det_dict.get('detections', []))
    indent_detections = [d for d in detections if d.get('class_name') == '齿痕']

    if indent_detections:
        # 计算 YOLO 框在归一化坐标系下的中心坐标
        center_x_sum = 0
        center_y_sum = 0
        for det in indent_detections:
            x1, y1, x2, y2 = det.get('bbox', [
                det.get('x1', 0), det.get('y1', 0),
                det.get('x2', 0), det.get('y2', 0),
            ])
            cx = (x1 + x2) / 2.0
            cy = (y1 + y2) / 2.0
            # 归一化到 [0, 1]
            img_w = det_dict.get('image_width', det.get('image_width', 1))
            img_h = det_dict.get('image_height', det.get('image_height', 1))
            if img_w and img_h and img_w > 0 and img_h > 0:
                cx_norm = cx / img_w
                cy_norm = cy / img_h
            else:
                cx_norm = cy_norm = 0.5  # 默认视为中心
            center_x_sum += cx_norm
            center_y_sum += cy_norm

        avg_cx = center_x_sum / len(indent_detections)
        avg_cy = center_y_sum / len(indent_detections)

        # 中央区域判断：距中心 (0.5, 0.5) 的距离小于半径视为中央
        dist_to_center = ((avg_cx - 0.5) ** 2 + (avg_cy - 0.5) ** 2) ** 0.5
        in_center_region = dist_to_center < INDENT_CENTER_RADIUS

        if in_center_region:
            # 中央区域惩罚（不太可能齿痕出现在正中央）
            cur_prob = cur_prob * center_penalty
        else:
            # 边缘区域加权（齿痕正该出现在边缘）
            # 分类头置信度低但 YOLO 在边缘检测到了 → 适度提升
            if cur_prob < INDENT_EDGE_BOOST_BELOW:
                cur_prob = min(INDENT_EDGE_BOOST_CAP, cur_prob * INDENT_EDGE_BOOST_FACTOR)

    # 4) 置信度兜底
    cur_prob = max(min_after, min(PROB_CAP, cur_prob))
    cr.probability = cur_prob

    return classifications
