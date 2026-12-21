# -*- coding: utf-8 -*-
"""
YOLO 检测推理器

对裁剪后的舌体图片执行目标检测，定位局部病灶区域。
作为增量信息叠加到分类管线中，不影响现有分类任务。

用法:
    from src.detection.predictor import DetectionPredictor
    predictor = DetectionPredictor(model, device='cuda:0')
    result = predictor.predict(pil_image, tongue_mask_area=50000)
"""
import numpy as np
from PIL import Image, ImageDraw, ImageFont


# YOLO 类别 → 中文显示名映射
DETECTION_CLASS_NAMES = {
    0: '裂纹',
    1: '齿痕',
    2: '瘀斑',
    3: '异常苔色',
}

# 检测框颜色（RGB）
DETECTION_COLORS = {
    0: (255, 0, 0),     # 裂纹 - 红色
    1: (0, 165, 255),   # 齿痕 - 橙色
    2: (128, 0, 128),   # 瘀斑 - 紫色
    3: (0, 128, 0),     # 异常苔色 - 绿色
}


class DetectionBox:
    """单个检测结果"""
    def __init__(self, class_id, class_name, confidence, x1, y1, x2, y2):
        self.class_id = class_id
        self.class_name = class_name
        self.confidence = confidence
        self.x1, self.y1 = float(x1), float(y1)
        self.x2, self.y2 = float(x2), float(y2)

    @property
    def width(self):
        return self.x2 - self.x1

    @property
    def height(self):
        return self.y2 - self.y1

    @property
    def area(self):
        return self.width * self.height

    def to_dict(self):
        return {
            'class_id': self.class_id,
            'class_name': self.class_name,
            'confidence': round(self.confidence, 4),
            'bbox': [round(self.x1, 1), round(self.y1, 1),
                     round(self.x2, 1), round(self.y2, 1)],
            'area': round(self.area, 1),
        }


class DetectionResult:
    """完整检测结果"""
    def __init__(self):
        self.boxes: list[DetectionBox] = []
        self.enabled: bool = False
        self.image_with_boxes: Image.Image | None = None
        self.summary: dict = {}
        self.image_width: int = 0
        self.image_height: int = 0

    def to_dict(self):
        return {
            'enabled': self.enabled,
            'boxes': [b.to_dict() for b in self.boxes],
            'summary': self.summary,
            'image_width': self.image_width,
            'image_height': self.image_height,
        }

    @property
    def total_count(self):
        return len(self.boxes)

    @property
    def class_counts(self):
        counts = {}
        for box in self.boxes:
            counts[box.class_name] = counts.get(box.class_name, 0) + 1
        return counts


class DetectionPredictor:
    """YOLO 检测推理器

    封装 ultralytics YOLO 推理逻辑，提供标准化的检测结果。
    当模型未加载时返回空结果（优雅降级）。
    """

    def __init__(self, model=None, device='cpu',
                 conf_threshold=0.25, iou_threshold=0.45, img_size=640):
        self.model = model
        self.device = device
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.img_size = img_size

    def predict(self, pil_img: Image.Image,
                tongue_mask_area: float | None = None) -> DetectionResult:
        """执行检测推理

        Args:
            pil_img: 裁剪后的舌体 PIL 图片
            tongue_mask_area: 舌体掩码面积（像素数），用于计算病灶面积占比。
                              从 InferenceService 的 cropped_mask 计算：
                              np.count_nonzero(np.array(cropped_mask) > 0)
        Returns:
            DetectionResult: 检测结果
        """
        result = DetectionResult()
        result.image_width, result.image_height = pil_img.size

        # 占位模式：模型未加载时返回空结果
        if self.model is None:
            result.enabled = False
            result.summary = {'message': '检测模型未加载，跳过检测步骤'}
            return result

        result.enabled = True

        # YOLO 推理
        # Ultralytics converts PIL RGB correctly; NumPy inputs are assumed BGR.
        detections = self.model(
            pil_img.convert('RGB'),
            device=self.device,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            imgsz=self.img_size,
            verbose=False,
        )

        # 解析检测结果
        if detections and len(detections) > 0:
            det = detections[0]
            boxes_data = det.boxes

            if boxes_data is not None and len(boxes_data) > 0:
                for i in range(len(boxes_data)):
                    cls_id = int(boxes_data.cls[i].item())
                    conf = float(boxes_data.conf[i].item())
                    x1, y1, x2, y2 = boxes_data.xyxy[i].cpu().numpy()

                    cls_name = DETECTION_CLASS_NAMES.get(cls_id, f'类别{cls_id}')

                    box = DetectionBox(
                        class_id=cls_id,
                        class_name=cls_name,
                        confidence=conf,
                        x1=x1, y1=y1, x2=x2, y2=y2,
                    )
                    result.boxes.append(box)

        # 计算面积占比
        total_lesion_area = sum(b.area for b in result.boxes)
        if tongue_mask_area and tongue_mask_area > 0:
            ratio = total_lesion_area / tongue_mask_area
        else:
            img_area = pil_img.size[0] * pil_img.size[1]
            ratio = total_lesion_area / img_area if img_area > 0 else 0

        result.summary = {
            'total_count': result.total_count,
            'class_counts': result.class_counts,
            'lesion_area_ratio': round(ratio, 4),
            'tongue_mask_area': int(tongue_mask_area) if tongue_mask_area else None,
        }

        # 绘制检测框到图片上
        result.image_with_boxes = self._draw_boxes(pil_img, result.boxes)

        return result

    def _draw_boxes(self, pil_img: Image.Image,
                    boxes: list[DetectionBox]) -> Image.Image:
        """在图片上绘制检测框和标签"""
        img = pil_img.copy().convert('RGB')
        draw = ImageDraw.Draw(img)

        font = None
        try:
            font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 16)
        except Exception:
            font = ImageFont.load_default()

        for box in boxes:
            color = DETECTION_COLORS.get(box.class_id, (255, 0, 0))

            draw.rectangle(
                [box.x1, box.y1, box.x2, box.y2],
                outline=color, width=3,
            )

            label = f"{box.class_name} {box.confidence:.0%}"
            bbox = draw.textbbox((box.x1, box.y1 - 20), label, font=font)
            draw.rectangle(
                [bbox[0]-2, bbox[1]-2, bbox[2]+2, bbox[3]+2],
                fill=color,
            )
            draw.text((box.x1, bbox[1]), label, fill='white', font=font)

        return img
