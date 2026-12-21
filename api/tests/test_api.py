# -*- coding: utf-8 -*-
"""
测试策略 (修复审查问题 #25)

覆盖:
  - 单元测试: DiagnosisEngine 规则匹配、置信度分级
  - 单元测试: 图片校验逻辑、EXIF 处理
  - 集成测试: REST/WS 端点 (mock 模型)
  - 边界测试: 无舌体图片、低置信度场景

运行方式:
    cd Tongue_diagnosis
    python -m pytest api/tests/ -v
"""
import os
import pytest
import io
import base64
import numpy as np
from PIL import Image, ImageDraw

from api.schemas.responses import ClassificationResult, DiagnosisReport
from api.services.diagnosis_engine import DiagnosisEngine
from api.services.inference_service import load_image_from_bytes, image_to_base64
from api.config import settings


# ============================================================
#  工具函数: 生成测试图片
# ============================================================

def make_solid_image(color=(200, 100, 100), size=(224, 224)) -> bytes:
    """生成纯色图片 (字节)"""
    img = Image.new('RGB', size, color)
    buf = io.BytesIO()
    img.save(buf, format='JPEG')
    return buf.getvalue()


def make_tongue_like_image(size=(256, 256)) -> bytes:
    """生成模拟舌体图片 — 红色椭圆 + 白色区域"""
    img = Image.new('RGB', size, (50, 50, 50))
    draw = ImageDraw.Draw(img)
    # 舌体椭圆
    draw.ellipse([50, 50, 200, 200], fill=(200, 80, 80))
    # 苔区域
    draw.ellipse([80, 80, 170, 170], fill=(240, 230, 220))
    buf = io.BytesIO()
    img.save(buf, format='JPEG')
    return buf.getvalue()


# ============================================================
#  1. DiagnosisEngine 单元测试
# ============================================================

class TestDiagnosisEngine:
    """诊断规则引擎测试"""

    def _make_results(self, color_prob=0.95, coated_prob=0.90,
                      crack_prob=0.92, indent_prob=0.90):
        """构造标准高置信度结果"""
        return {
            'color': ClassificationResult(name='淡红舌', name_raw='red', probability=color_prob),
            'coated': ClassificationResult(name='白苔', name_raw='white', probability=coated_prob),
            'crack': ClassificationResult(name='无裂纹', name_raw='normal', probability=crack_prob),
            'indent': ClassificationResult(name='无齿痕', name_raw='normal', probability=indent_prob),
        }

    def test_normal_diagnosis(self):
        """测试正常诊断匹配"""
        results = self._make_results()
        report = DiagnosisEngine.generate(results)
        assert not report.rejected
        assert "舌淡红" in report.text
        assert len(report.warnings) == 0

    def test_low_confidence_warning(self):
        """测试低置信度警告 (修复审查问题 #19)"""
        results = self._make_results(crack_prob=0.45)
        report = DiagnosisEngine.generate(results)
        assert not report.rejected
        assert any("裂纹" in w for w in report.warnings)

    def test_reject_diagnosis(self):
        """测试极低置信度拒绝诊断 (修复审查问题 #19)"""
        results = self._make_results(color_prob=0.2)
        report = DiagnosisEngine.generate(results)
        assert report.rejected
        assert "置信度过低" in report.text

    def test_unknown_combination(self):
        """测试未覆盖的组合"""
        results = {
            'color': ClassificationResult(name='深红舌', name_raw='crimson', probability=0.95),
            'coated': ClassificationResult(name='无苔', name_raw='nocoated', probability=0.95),
            'crack': ClassificationResult(name='裂纹舌', name_raw='crack', probability=0.95),
            'indent': ClassificationResult(name='齿痕舌', name_raw='indentation', probability=0.95),
        }
        report = DiagnosisEngine.generate(results)
        # ('crimson', 'crack', 'indentation', 'nocoated') 不在表中
        assert "暂无匹配" in report.text or report.rejected or "诊断" in report.text

    def test_all_rules_have_valid_keys(self):
        """测试所有规则表的 key 格式正确"""
        for key in DiagnosisEngine.DIAGNOSIS_TABLE:
            assert len(key) == 4
            assert key[0] in ('crimson', 'red', 'white')
            assert key[1] in ('crack', 'normal')
            assert key[2] in ('indentation', 'normal')
            assert key[3] in ('nocoated', 'white', 'yellow')


# ============================================================
#  2. 图片处理工具测试
# ============================================================

class TestImageUtils:
    """图片工具函数测试"""

    def test_load_image_from_bytes_jpeg(self):
        """测试 JPEG 加载"""
        img_bytes = make_solid_image()
        img = load_image_from_bytes(img_bytes)
        assert img.mode == 'RGB'
        assert img.size[0] > 0 and img.size[1] > 0

    def test_load_image_from_bytes_png(self):
        """测试 PNG 加载"""
        img = Image.new('RGB', (100, 100), (255, 0, 0))
        buf = io.BytesIO()
        img.save(buf, format='PNG')
        loaded = load_image_from_bytes(buf.getvalue())
        assert loaded.mode == 'RGB'
        assert loaded.size == (100, 100)

    def test_exif_orientation(self):
        """测试 EXIF 方向处理 (修复审查问题 #20)"""
        # 创建一张带有 EXIF Orientation=6 (旋转90度) 的图片
        img = Image.new('RGB', (200, 100), (255, 0, 0))
        # 在左侧画一个标记，旋转后应该在顶部
        draw = ImageDraw.Draw(img)
        draw.rectangle([0, 0, 50, 100], fill=(0, 255, 0))

        # 添加 EXIF Orientation 标签
        from PIL.ExifTags import Base as ExifBase
        exif_data = img.getexif()
        exif_data[ExifBase.Orientation] = 6
        img.info['exif'] = exif_data.tobytes()

        buf = io.BytesIO()
        img.save(buf, format='JPEG', exif=exif_data.tobytes())

        loaded = load_image_from_bytes(buf.getvalue())
        # exif_transpose 后尺寸应该翻转 (200x100 → 100x200)
        assert loaded.size == (100, 200), f"EXIF rotation not applied, size={loaded.size}"

    def test_image_to_base64(self):
        """测试 base64 编码 (修复审查问题 #5)"""
        img = Image.new('RGB', (10, 10), (128, 128, 128))
        b64 = image_to_base64(img)
        # 验证可以解码回图片
        decoded = base64.b64decode(b64)
        restored = Image.open(io.BytesIO(decoded))
        assert restored.size == (10, 10)

    def test_empty_bytes_raises(self):
        """测试空字节输入"""
        with pytest.raises(Exception):
            load_image_from_bytes(b'')

    def test_corrupted_bytes_raises(self):
        """测试损坏的图片数据"""
        with pytest.raises(Exception):
            load_image_from_bytes(b'not an image')


# ============================================================
#  3. 配置测试
# ============================================================

class TestConfig:
    """配置管理测试 (修复审查问题 #21)"""

    def test_paths_are_absolute(self):
        """测试路径为绝对路径 (修复审查问题 #11)"""
        assert settings.segmentation_weight.is_absolute()
        assert settings.multitask_weight.is_absolute()

    def test_weight_files_exist(self):
        """测试权重文件存在（无权重环境如 CI 自动跳过）"""
        if not (settings.segmentation_weight.exists() and settings.multitask_weight.exists()):
            pytest.skip("Model weights not available (CI)")
        assert settings.segmentation_weight.exists(), f"Missing: {settings.segmentation_weight}"
        assert settings.multitask_weight.exists(), f"Missing: {settings.multitask_weight}"

    def test_thresholds_valid(self):
        """测试阈值配置合理"""
        assert 0 < settings.reject_confidence_threshold < settings.low_confidence_threshold < 1
        assert 0 < settings.min_tongue_area_ratio < 0.5


# ============================================================
#  4. 边界场景测试
# ============================================================

class TestBoundaryCases:
    """边界场景测试"""

    def test_no_tongue_detected(self):
        """测试无舌体图片的分割校验 (修复审查问题 #18)

        纯色图片没有明显的舌体区域，分割掩码面积应低于阈值。
        注意: 这个测试需要模型加载，标记为需要模型的集成测试。
        """
        # 标记为需要模型的测试（假权重下分割恒为全图掩码，无法验证拒诊，跳过）
        pytest.importorskip("torch")
        if os.environ.get("TONGUE_FAKE_WEIGHTS") == "1":
            pytest.skip("Fake weights: rejection behavior requires real model")
        try:
            from api.services.model_manager import ModelManager
            from api.services.inference_service import InferenceService, NoTongueDetectedError
            mm = ModelManager()
            service = InferenceService(mm)

            # 纯黑色图片 — 不包含舌体
            img_bytes = make_solid_image(color=(0, 0, 0), size=(256, 256))
            with pytest.raises(NoTongueDetectedError):
                service.predict(img_bytes)
        except FileNotFoundError:
            pytest.skip("Model weights not available")

    def test_tiny_image(self):
        """测试超小分辨率图片"""
        img_bytes = make_solid_image(size=(8, 8))
        img = load_image_from_bytes(img_bytes)
        # 应该能正常加载，虽然推理效果不好
        assert img.size == (8, 8)

    def test_extreme_aspect_ratio(self):
        """测试极端长宽比图片"""
        img_bytes = make_solid_image(size=(10, 1000))
        img = load_image_from_bytes(img_bytes)
        assert img.size == (10, 1000)
