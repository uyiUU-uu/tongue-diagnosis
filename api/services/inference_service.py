# -*- coding: utf-8 -*-
"""
推理服务 (修复审查问题 #2, #3, #4, #5, #10, #18, #20, #22)

从 predict_thread.py 剥离 PyQt5 依赖，重构为纯 Python 服务。

修复点:
  #2:  _parse_outputs 返回 ClassificationResult 对象
  #3:  REST 接口使用推理结果
  #4:  WebSocket 通过 InferenceService 子方法执行
  #5:  base64 编码使用正确的 image_to_base64 函数
  #10: Grad-CAM 加锁防止并发 hook 干扰
  #18: 分割后增加舌体检测前置校验
  #20: PIL Image.open 后应用 EXIF 方向旋转
  #22: 推理后清理中间张量，按频率释放 GPU 缓存
"""
import io
import base64
import threading
import uuid

import torch
import numpy as np
from PIL import Image, ImageOps

from src.utils.transforms import (get_multitask_predict_transform, IMG_SIZE,
                                  MULTITASK_INPUT_PROFILE, LEGACY_INPUT_PROFILE)
from src.utils.preprocess import (preprocess_tongue_image, assess_quality,
                                    detect_color_cast, white_balance_gray_world)
from api.schemas.responses import ClassificationResult, DiagnosisReport
from api.services.diagnosis_engine import DiagnosisEngine
from api.services.classification import (
    classify as _classify,
    TASK_ORDER,  # Grad-CAM 需要遍历任务顺序（类别定义唯一来源见 classification.py）
)
from api.services.postprocess import (
    fuse_with_detection as _fuse_with_detection,
    enhance_indent_prediction as _enhance_indent_prediction,
)
from api.config import settings


# ============================================================
#  异常定义
# ============================================================

class NoTongueDetectedError(Exception):
    """未检测到舌体 (修复审查问题 #18)"""
    pass


class GPUMemoryError(Exception):
    """GPU 显存不足"""
    pass


class PoorImageQualityError(Exception):
    """图像质量过差，拒绝诊断"""
    pass


# ============================================================
#  数据结构
# ============================================================

class InferenceResult:
    """完整推理结果"""
    def __init__(self):
        self.request_id: str = ""
        self.segmented_image: str = ""
        self.gradcam_image: str = ""
        self.detection_image: str = ""
        self.images: dict[str, Image.Image] = {}
        self.classifications: dict[str, ClassificationResult] = {}
        self.detection: dict = {}
        self.diagnosis: DiagnosisReport = DiagnosisReport(text="", warnings=[])


# ============================================================
#  工具函数
# ============================================================

def image_to_base64(img: Image.Image, fmt: str = "PNG") -> str:
    """PIL Image → base64 字符串 (修复审查问题 #5)"""
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def load_image_from_bytes(image_bytes: bytes) -> Image.Image:
    """从字节加载图片，自动处理 EXIF 方向 (修复审查问题 #20)

    PIL.Image.open() 不会自动应用 EXIF Orientation 标签，
    手机拍摄的照片可能是侧躺或倒置的。
    """
    img = Image.open(io.BytesIO(image_bytes))
    img = ImageOps.exif_transpose(img)  # 关键：应用 EXIF 旋转
    img = img.convert('RGB')
    return img


# 任务标签映射、分类阈值已收敛到 api/services/classification.py（见顶部 import）


# ============================================================
#  推理服务
# ============================================================

class InferenceService:
    """推理流水线：分割 → 多任务分类 → Grad-CAM

    REST 调用 predict() 获取完整结果。
    WebSocket 调用 step_*() 子方法逐步获取结果。
    两条路径使用完全相同的推理逻辑 (修复审查问题 #4)。
    """

    def __init__(self, model_manager):
        self.mm = model_manager
        self.transform = get_multitask_predict_transform(
            getattr(model_manager, 'classifier_img_size', IMG_SIZE))
        # 新增：检测推理器
        from src.detection.predictor import DetectionPredictor
        self.detector = DetectionPredictor(
            model=model_manager.detector,
            device=str(model_manager.device),
            conf_threshold=settings.detection_conf_threshold,
            iou_threshold=settings.detection_iou_threshold,
            img_size=settings.detection_img_size,
        )

    # --------------------------------------------------------
    #  REST 全量推理
    # --------------------------------------------------------

    def predict(self, image_bytes: bytes, *, generate_gradcam=True,
                include_images=True) -> InferenceResult:
        """完整推理：分割 → 分类 → Grad-CAM → 诊断"""
        result = InferenceResult()
        result.request_id = str(uuid.uuid4())

        # 获取推理槽位 (修复审查问题 #22: GPU 显存管理)
        if not self.mm.acquire_inference_slot():
            raise GPUMemoryError("GPU 显存不足或并发数已达上限，请稍后重试")

        try:
            # Step 1: 舌体分割 (含 EXIF 处理 + 舌体检测校验)
            pil_img = load_image_from_bytes(image_bytes)

            # Step 1.0: 色彩标准化（P4）— 分割前对整图做白平衡，
            # 整图含背景/唇齿，灰度世界假设比舌体裁剪图上成立得多；
            # 严重偏色（彩光灯/强暖光）直接拒诊，颜色都不可信时分类无意义
            cast = detect_color_cast(pil_img)
            if cast["cast_ratio"] > settings.color_cast_reject_ratio:
                raise PoorImageQualityError(
                    f"图像偏色严重（通道偏差 {cast['cast_ratio']:.0%}），"
                    f"请在自然光或白光下重新拍摄，避免彩色灯光"
                )
            if settings.enable_preseg_white_balance and cast["has_cast"]:
                pil_img = white_balance_gray_world(pil_img)
            cropped, overlay, cropped_mask, gradcam_context = self._segment_with_validation(pil_img)
            # 展示图用整幅原图 + 红色掩膜叠加（overlay）：紧裁 cropped 会按掩膜外接框
            # 截掉掩膜未覆盖的舌体边缘（如舌尖），报告预览里显得"舌体不完整"。
            # 分类输入仍用 cropped / enhanced，不受影响。
            result.images['segmented'] = overlay
            if include_images:
                result.segmented_image = image_to_base64(overlay)

            # Step 1.5: 先做白平衡+CLAHE 增强，再评估质量（增强后更公平）
            enhanced = self._prepare_classifier_crop(cropped, cropped_mask)
            quality = assess_quality(enhanced)
            if quality['quality'] == 'poor' and quality['is_blurry']:
                raise PoorImageQualityError(
                    f"图像过于模糊（清晰度评分 {quality['blur_score']:.0f}），"
                    f"请重新拍摄对焦清晰的舌照"
                )

            # Step 2: 多任务分类（TTA：原图+水平翻转平均）
            input_tensor = self.transform(enhanced).unsqueeze(0).to(self.mm.device)
            flipped_tensor = torch.flip(input_tensor, dims=[3])
            classifications, original_probs, flipped_probs = _classify(
                self.mm.multitask_model, input_tensor, flipped_tensor,
                return_probabilities=True,
            )
            result.classifications = classifications

            # Step 2.1: 复用两路 TTA 概率进行齿痕稳定性检查
            orig_indent_probs = original_probs.get('indent')
            flip_indent_probs = flipped_probs.get('indent')

            # Step 2.5: YOLO 检测
            tongue_mask_area = float(np.count_nonzero(np.array(cropped_mask) > 0))
            det_result = self.detector.predict(enhanced, tongue_mask_area=tongue_mask_area)
            result.detection = det_result.to_dict()
            if det_result.image_with_boxes is not None:
                result.images['detection'] = det_result.image_with_boxes
                if include_images:
                    result.detection_image = image_to_base64(det_result.image_with_boxes)

            # Step 2.6: 多任务分类与 YOLO 检测结果融合
            classifications = self.fuse_with_detection(classifications, det_result)

            # Step 2.7: 齿痕准确率后处理增强（任务3核心）
            classifications = self.enhance_indent_prediction(
                classifications,
                det_result,
                orig_indent_probs=orig_indent_probs,
                flip_indent_probs=flip_indent_probs,
            )
            result.classifications = classifications

            # Step 3: Grad-CAM (加锁防止并发 backward 干扰)
            if generate_gradcam:
                with self.mm.gradcam_lock:
                    # 叠加底图用自然照片 cropped（enhanced 有背景淡化，四周发暗），
                    # 并贴到宽视野上下文上，使报告 G-ran 图呈现完整舌体及周边环境。
                    gradcam_pil = self._generate_gradcam(input_tensor, cropped, cropped_mask,
                                                         context=gradcam_context)
                result.images['gradcam'] = gradcam_pil
                if include_images:
                    result.gradcam_image = image_to_base64(gradcam_pil)

            # Step 4: 诊断报告
            result.diagnosis = DiagnosisEngine.generate(classifications, det_result)

            # 清理中间张量
            del input_tensor, flipped_tensor
            if self.mm.device.type == 'cuda':
                torch.cuda.empty_cache()

            return result

        finally:
            # 释放推理槽位
            self.mm.release_inference_slot()

    # --------------------------------------------------------
    #  WebSocket 分步推理
    # --------------------------------------------------------

    def step_segment(self, image_bytes: bytes):
        """Step 1: 舌体分割 + 预处理

        Returns:
            (segmented_b64, enhanced_pil, cropped_mask, input_tensor, flipped_tensor)
        Raises:
            NoTongueDetectedError: 未检测到舌体
            PoorImageQualityError: 图像质量过差
            GPUMemoryError: GPU 资源不足
        """
        if not self.mm.acquire_inference_slot():
            raise GPUMemoryError("GPU 显存不足或并发数已达上限，请稍后重试")

        try:
            pil_img = load_image_from_bytes(image_bytes)

            # 色彩标准化（P4）：严重偏色拒诊 + 明显偏色做分割前白平衡（与 predict 一致）
            cast = detect_color_cast(pil_img)
            if cast["cast_ratio"] > settings.color_cast_reject_ratio:
                raise PoorImageQualityError(
                    f"图像偏色严重（通道偏差 {cast['cast_ratio']:.0%}），"
                    f"请在自然光或白光下重新拍摄，避免彩色灯光"
                )
            if settings.enable_preseg_white_balance and cast["has_cast"]:
                pil_img = white_balance_gray_world(pil_img)
            cropped, overlay, cropped_mask, _ctx = self._segment_with_validation(pil_img)
            # 与 predict 主链路一致：展示图用整幅原图 + 掩膜叠加，避免紧裁截掉舌体边缘
            segmented_b64 = image_to_base64(overlay)

            enhanced = self._prepare_classifier_crop(cropped, cropped_mask)
            quality = assess_quality(enhanced)
            if quality['quality'] == 'poor' and quality['is_blurry']:
                raise PoorImageQualityError(
                    f"图像过于模糊（清晰度评分 {quality['blur_score']:.0f}），"
                    f"请重新拍摄对焦清晰的舌照"
                )

            input_tensor = self.transform(enhanced).unsqueeze(0).to(self.mm.device)
            flipped_tensor = torch.flip(input_tensor, dims=[3])
            return segmented_b64, enhanced, cropped_mask, input_tensor, flipped_tensor
        except (NoTongueDetectedError, PoorImageQualityError):
            self.mm.release_inference_slot()
            raise
        except Exception:
            self.mm.release_inference_slot()
            raise

    def step_classify(self, input_tensor, flipped_tensor=None) -> dict[str, ClassificationResult]:
        """Step 2: 多任务分类（支持 TTA）"""
        if flipped_tensor is not None:
            return self._run_classification_tta(input_tensor, flipped_tensor)
        return self._run_classification(input_tensor)

    def step_detect(self, cropped_pil, cropped_mask) -> tuple[dict, str]:
        """Step 2.5: YOLO 检测 (WebSocket 专用)"""
        tongue_mask_area = float(np.count_nonzero(np.array(cropped_mask) > 0))
        det_result = self.detector.predict(cropped_pil, tongue_mask_area=tongue_mask_area)
        det_dict = det_result.to_dict()
        det_b64 = ""
        if det_result.image_with_boxes is not None:
            det_b64 = image_to_base64(det_result.image_with_boxes)
        return det_dict, det_b64

    def step_gradcam(self, input_tensor, cropped_pil, cropped_mask) -> str:
        """Step 3: Grad-CAM 热力图 (加锁)"""
        with self.mm.gradcam_lock:
            gradcam_pil = self._generate_gradcam(input_tensor, cropped_pil, cropped_mask)
        return image_to_base64(gradcam_pil)

    def step_diagnosis(self, classifications: dict, det_result=None) -> DiagnosisReport:
        """Step 4: 诊断报告（支持 YOLO 交叉验证）"""
        return DiagnosisEngine.generate(classifications, det_result)

    def step_cleanup(self, input_tensor, flipped_tensor=None):
        """Step 5: 清理资源 (WebSocket 专用)

        WebSocket 流程中 step_segment 获取了槽位但 predict() 不会调用，
        需要在最后手动释放。
        """
        del input_tensor
        if flipped_tensor is not None:
            del flipped_tensor
        if self.mm.device.type == 'cuda':
            torch.cuda.empty_cache()
        self.mm.release_inference_slot()

    # --------------------------------------------------------
    #  内部方法
    # --------------------------------------------------------

    def _segment_with_validation(self, pil_img: Image.Image):
        """分割舌体并进行前置校验 (修复审查问题 #18)

        如果分割掩码面积占比过低，判定为未检测到舌体，
        拒绝继续推理，避免产生虚假诊断。

        注意: 直接调用 segmenter.predict_mask (接受 PIL Image)，
        而非 segment_and_crop_with_mask (期望文件路径)，
        避免修改 src/ 原始代码。
        """
        # 预处理：超大图先缩小到 1024px，减少 256×256 resize 的信息损失
        max_side = max(pil_img.size)
        if max_side > 1024:
            scale = 1024 / max_side
            new_w = int(pil_img.size[0] * scale)
            new_h = int(pil_img.size[1] * scale)
            pil_img = pil_img.resize((new_w, new_h), Image.LANCZOS)
        segmenter = self.mm.segmenter
        # 创新点：多尺度+翻转分割 TTA（提升舌体检出率）
        if hasattr(segmenter, 'predict_mask_auto'):
            mask = segmenter.predict_mask_auto(pil_img)
        else:
            mask = segmenter.predict_mask(pil_img)  # 返回 numpy array (二值掩码)

        # 校验舌体面积占比 (修复审查问题 #18)
        total_pixels = mask.size
        tongue_pixels = np.count_nonzero(mask > 0)
        area_ratio = tongue_pixels / total_pixels if total_pixels > 0 else 0

        if area_ratio < settings.min_tongue_area_ratio:
            raise NoTongueDetectedError(
                f"未检测到有效舌体区域（面积占比 {area_ratio:.1%}），请重新拍摄清晰的舌照"
            )

        if area_ratio > settings.max_tongue_area_ratio:
            raise NoTongueDetectedError(
                f"分割区域异常（面积占比 {area_ratio:.1%}），可能未正确识别舌体，请重新拍摄"
            )

        # 裁剪舌体区域 (复用 segmenter 的裁剪逻辑)
        rows = np.any(mask > 0, axis=1)
        cols = np.any(mask > 0, axis=0)

        if not rows.any() or not cols.any():
            raise NoTongueDetectedError("未检测到舌体区域")

        rmin, rmax = np.where(rows)[0][[0, -1]]
        cmin, cmax = np.where(cols)[0][[0, -1]]

        # 外扩 padding
        h, w = mask.shape
        ph = int((rmax - rmin) * 0.05)
        pw = int((cmax - cmin) * 0.05)
        rmin = max(0, rmin - ph)
        rmax = min(h - 1, rmax + ph)
        cmin = max(0, cmin - pw)
        cmax = min(w - 1, cmax + pw)

        cropped = pil_img.crop((cmin, rmin, cmax + 1, rmax + 1))
        cropped_mask = Image.fromarray(mask).crop((cmin, rmin, cmax + 1, rmax + 1))

        # 热力图展示上下文：掩膜框外再外扩 13%，让 G-ran 图能看到舌体周边
        # （牙齿/唇部）参考环境，接近 A4 模板的设计效果。仅用于展示，不参与推理。
        eh = int((rmax - rmin) * 0.13)
        ew = int((cmax - cmin) * 0.13)
        cymin = max(0, rmin - eh)
        cymax = min(h - 1, rmax + eh)
        cxmin = max(0, cmin - ew)
        cxmax = min(w - 1, cmax + ew)

        # 补齐宽高比：舌体紧裁框是竖向的，仅外扩 13% 得到的上下文仍近方形，
        # 而 A4 报告三图框架为横向（≈原图比例）。contain 缩放下近方形图只能
        # 占框架一半宽度，两侧大片空白，视觉上像「图3显示不完整」。
        # 这里以窗口中心为准，在原图边界内把上下文窗口补齐到原图宽高比，
        # 使图3与图1/图2等比缩放后视觉大小一致。仅影响展示，不影响推理。
        cw = cxmax - cxmin + 1
        ch = cymax - cymin + 1
        target_ratio = w / h
        if ch > 0 and cw < ch * target_ratio:
            need_w = min(int(round(ch * target_ratio)), w)
            cx_center = (cxmin + cxmax) / 2
            nx0 = int(round(cx_center - need_w / 2))
            if nx0 < 0:
                nx0 = 0
            if nx0 + need_w - 1 > w - 1:
                nx0 = w - need_w
            nx0 = max(0, nx0)
            cxmin, cxmax = nx0, nx0 + need_w - 1
        elif cw > 0 and ch < cw / target_ratio:
            need_h = min(int(round(cw / target_ratio)), h)
            cy_center = (cymin + cymax) / 2
            ny0 = int(round(cy_center - need_h / 2))
            if ny0 < 0:
                ny0 = 0
            if ny0 + need_h - 1 > h - 1:
                ny0 = h - need_h
            ny0 = max(0, ny0)
            cymin, cymax = ny0, ny0 + need_h - 1
        context_img = pil_img.crop((cxmin, cymin, cxmax + 1, cymax + 1))
        context_offset = (cmin - cxmin, rmin - cymin)

        # 掩码叠加图（红色半透明）
        overlay = np.array(pil_img).copy()
        red_layer = np.zeros_like(overlay)
        red_layer[:, :, 0] = 255
        mask_bool = mask > 0
        overlay[mask_bool] = (overlay[mask_bool] * 0.5 + red_layer[mask_bool] * 0.5).astype(np.uint8)
        overlay_img = Image.fromarray(overlay)

        return cropped, overlay_img, cropped_mask, (context_img, context_offset)

    def _prepare_classifier_crop(self, cropped, mask):
        """Honor the crop-stage contract recorded by new training checkpoints.

        Historical crop generation is unversioned; retain legacy photometry
        for those weights rather than guessing their training preprocessing.
        """
        profile = getattr(self.mm, 'classifier_input_profile', LEGACY_INPUT_PROFILE)
        if profile == MULTITASK_INPUT_PROFILE:
            return cropped.convert('RGB')
        if profile != LEGACY_INPUT_PROFILE:
            raise ValueError('Unsupported classifier input profile')
        return self._mask_guided_enhance(preprocess_tongue_image(cropped), mask)

    def _mask_guided_enhance(self, img_pil: Image.Image, mask_pil: Image.Image) -> Image.Image:
        """mask-guided 背景淡化（创新点）

        把分割掩码模糊成软掩码，对舌体区域外的背景做轻度淡化，
        EfficientNet 更专注于舌体本身，减少背景干扰。

        公式: out = img * (1 - alpha + alpha * soft_mask)，alpha = 0.35
        """
        from PIL import ImageFilter

        arr = np.array(img_pil.convert('RGB')).astype(np.float32)
        mask_arr = np.array(mask_pil.convert('L')).astype(np.float32) / 255.0

        # 高斯模糊软化掩码边缘
        soft = np.array(
            Image.fromarray((mask_arr * 255).astype(np.uint8)).filter(
                ImageFilter.GaussianBlur(radius=5)
            )
        ).astype(np.float32) / 255.0

        alpha = 0.35
        weight = 1.0 - alpha + alpha * soft[..., None]
        out = arr * weight
        out = np.clip(out, 0, 255).astype(np.uint8)
        return Image.fromarray(out)

    def _run_classification(self, input_tensor) -> dict[str, ClassificationResult]:
        """多任务分类（单次前向）— 逻辑见 classification.classify"""
        return _classify(self.mm.multitask_model, input_tensor)

    def _run_classification_tta(
        self, input_tensor, flipped_tensor
    ) -> dict[str, ClassificationResult]:
        """TTA 多任务分类（原图 + 水平翻转平均）— 逻辑见 classification.classify"""
        return _classify(self.mm.multitask_model, input_tensor, flipped_tensor)

    @staticmethod
    def fuse_with_detection(classifications, det_result):
        """分类与 YOLO 交叉验证融合 — 委托 postprocess.fuse_with_detection"""
        return _fuse_with_detection(classifications, det_result)

    @staticmethod
    def enhance_indent_prediction(classifications, det_result,
                                  orig_indent_probs=None, flip_indent_probs=None):
        """齿痕置信度增强 — 委托 postprocess.enhance_indent_prediction"""
        return _enhance_indent_prediction(
            classifications, det_result,
            orig_indent_probs=orig_indent_probs,
            flip_indent_probs=flip_indent_probs,
        )

    def _generate_gradcam(self, input_tensor, pil_img, cropped_mask=None, context=None) -> Image.Image:
        """生成 Grad-CAM 热力图（4 任务加权融合 + 多层 Grad-CAM++）

        对 color/coated/crack/indent 四个任务分别生成多层融合 Grad-CAM++，
        按各任务预测置信度加权平均后叠加到原图上。
        多层融合: features.5c (14x14) 权重0.6 + features.top (7x7) 权重0.4，
        高分辨率层提供更精细的空间定位。

        context: (context_img, (ox, oy))——宽视野展示底图及紧裁图在其内的偏移。
            传入时先把热力图叠加到 pil_img，再粘贴回 context 对应位置，
            使展示图包含舌体周边环境（牙齿/唇部）。仅影响展示，不影响 CAM 计算。

        调用方需持有 self.mm.gradcam_lock (修复审查问题 #10)
        """
        from src.utils.gradcam import GradCAM
        import torch.nn.functional as Fn

        model = self.mm.multitask_model
        device = self.mm.device

        grad_cam = GradCAM(model, target_layer_names=getattr(self, '_gradcam_layer_names', None))
        self._gradcam_layer_names = tuple(grad_cam.target_layer_names)
        try:
            # 前向传播（只做一次）
            model.zero_grad()
            cam_output = model(input_tensor)

            if not grad_cam.activations:
                raise RuntimeError("Forward hook did not capture activations")

            layer_names = grad_cam.target_layer_names
            # 多层融合权重：高分辨率层权重更高
            layer_weights = [0.6, 0.4] if len(layer_names) >= 2 else [1.0]
            layer_weights = layer_weights[:len(layer_names)]
            total_lw = sum(layer_weights)
            layer_weights = [w / total_lw for w in layer_weights]

            input_size = input_tensor.shape[2:]

            # 为每个任务生成多层融合 Grad-CAM++
            task_cams = []
            task_weights = []

            for task_name in TASK_ORDER:
                if task_name not in cam_output:
                    continue

                task_output = cam_output[task_name].squeeze()
                target_class = torch.argmax(task_output).item()
                confidence = torch.softmax(task_output, dim=0)[target_class].item()

                # 反向传播该任务
                model.zero_grad()
                one_hot = torch.zeros_like(task_output)
                one_hot[target_class] = 1.0
                task_output.backward(gradient=one_hot, retain_graph=True)

                # 多层融合：对每层生成 Grad-CAM++，加权后上采样融合
                cams_fused = None
                for idx, lname in enumerate(layer_names):
                    if lname not in grad_cam.activations or lname not in grad_cam.gradients:
                        continue

                    acts = grad_cam.activations[lname]
                    grads = grad_cam.gradients[lname]

                    try:
                        cam = grad_cam._compute_gradcam_pp(acts, grads)
                    except Exception:
                        cam = grad_cam._compute_gradcam(acts, grads)

                    # 上采样到输入尺寸
                    cam_up = Fn.interpolate(
                        cam.unsqueeze(0).unsqueeze(0),
                        size=input_size,
                        mode='bilinear',
                        align_corners=False,
                    ).squeeze().detach()

                    if cams_fused is None:
                        cams_fused = layer_weights[idx] * cam_up
                    else:
                        cams_fused += layer_weights[idx] * cam_up

                if cams_fused is None:
                    continue

                cams_fused = cams_fused - cams_fused.min()
                if cams_fused.max() > 0:
                    cams_fused = cams_fused / cams_fused.max()

                task_cams.append(cams_fused)
                task_weights.append(confidence)

            if not task_cams:
                raise RuntimeError("No Grad-CAM generated for any task")

            # 加权融合 4 个任务
            total_weight = sum(task_weights)
            if total_weight > 0:
                fused_cam = sum(c * w for c, w in zip(task_cams, task_weights)) / total_weight
            else:
                fused_cam = sum(task_cams) / len(task_cams)

            fused_cam = fused_cam - fused_cam.min()
            if fused_cam.max() > 0:
                fused_cam = fused_cam / fused_cam.max()

            cam_np = fused_cam.cpu().numpy()

            # 用分割掩码遮罩非舌体区域
            if cropped_mask is not None:
                mask_arr = np.array(cropped_mask.convert('L')).astype(np.float32) / 255.0
                mask_resized = np.array(
                    Image.fromarray((mask_arr * 255).astype(np.uint8)).resize(
                        (cam_np.shape[1], cam_np.shape[0]), Image.BILINEAR
                    )
                ).astype(np.float32) / 255.0
                cam_np = cam_np * mask_resized

            overlay_img = grad_cam.overlay_on_image(pil_img, cam_np, alpha=0.5)

            if context is not None:
                context_img, (ox, oy) = context
                out = context_img.convert('RGB').copy()
                out.paste(overlay_img.convert('RGB'), (int(ox), int(oy)))
                return out

            return overlay_img

        finally:
            grad_cam.remove_hooks()

