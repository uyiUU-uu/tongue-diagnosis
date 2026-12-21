# -*- coding: utf-8 -*-
"""
模型管理器 (修复审查问题 #1, #11, #22)

修复点:
  #1:  单例模式 — 先 _load() 成功再赋值 _instance
  #11: 权重路径从 config.settings 获取绝对路径
  #22: GPU 显存管理 — 推理计数器 + 按频率清理缓存 + 显存水位监控
"""
import sys
import threading
import logging
import torch

from api.config import settings

logger = logging.getLogger(__name__)


class ModelManager:
    """单例模式：统一管理模型生命周期和 GPU 资源

    进程启动时加载一次模型，全局复用。
    若加载失败，异常会向上抛出，不会留下半初始化的实例。
    """
    _instance = None
    _lock = threading.Lock()

    def __new__(cls):
        # 双重检查锁，保证线程安全
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    instance = super().__new__(cls)
                    instance._load()
                    cls._instance = instance
        return cls._instance

    def __init__(self):
        pass

    def _load(self):
        """加载 U-Net 分割模型和多任务分类模型"""
        from src.segmentation.inference import TongueSegmenter
        from src.multitask.model import create_multitask_model

        self.device = torch.device(settings.effective_device)

        # --- U-Net 分割模型 ---
        seg_path = str(settings.segmentation_weight)
        if not settings.segmentation_weight.exists():
            raise FileNotFoundError(f"分割权重不存在: {seg_path}")
        self.segmenter = TongueSegmenter(weight_path=seg_path, device=self.device)
        logger.info(f"[ModelManager] U-Net loaded from {seg_path}")

        # --- 多任务分类模型 ---
        mt_path = str(settings.multitask_weight)
        if not settings.multitask_weight.exists():
            raise FileNotFoundError(f"多任务权重不存在: {mt_path}")
        self.multitask_model = create_multitask_model().to(self.device)
        from src.utils.training_manifest import load_training_checkpoint
        from src.utils.transforms import IMG_SIZE, MULTITASK_INPUT_PROFILE, LEGACY_INPUT_PROFILE
        checkpoint = load_training_checkpoint(mt_path, map_location=self.device)
        self.classifier_img_size = checkpoint.get('img_size', IMG_SIZE)
        self.classifier_input_profile = checkpoint.get('classifier_input_profile', LEGACY_INPUT_PROFILE)
        if self.classifier_input_profile not in {MULTITASK_INPUT_PROFILE, LEGACY_INPUT_PROFILE}:
            raise ValueError('Unsupported classifier input profile in checkpoint')
        if 'classifier_input_profile' not in checkpoint:
            logger.warning('Classifier preprocessing provenance unknown; retaining legacy crop photometry')
        if not isinstance(self.classifier_img_size, int) or self.classifier_img_size <= 0:
            raise ValueError('Invalid classifier img_size in checkpoint')
        if 'img_size' not in checkpoint:
            logger.warning('Classifier checkpoint has no img_size; using legacy runtime size %s', IMG_SIZE)
        # strict=False 允许新旧架构兼容（如新增的 BatchNorm 层会用随机初始化）
        missing, unexpected = self.multitask_model.load_state_dict(
            checkpoint['model_state_dict'], strict=False
        )
        if missing:
            logger.info(f"[ModelManager] Missing keys (random init): {len(missing)}")
        if unexpected:
            logger.info(f"[ModelManager] Unexpected keys (ignored): {len(unexpected)}")
        self.multitask_model.eval()
        logger.info(f"[ModelManager] MultiTask loaded from {mt_path}")

        # --- YOLO 检测模型 (增量加载，允许不存在) ---
        self.detector = None
        det_path = str(settings.detection_weight)
        if settings.detection_weight.exists():
            from ultralytics import YOLO
            self.detector = YOLO(det_path)
            logger.info(f"[ModelManager] YOLO detector loaded from {det_path}")
        else:
            logger.warning(f"[ModelManager] Detection weight not found at {det_path}, detection disabled (placeholder mode)")

        # --- GPU 资源管理 (修复审查问题 #22) ---
        self._inference_count = 0
        self._inference_lock = threading.Lock()
        self._gradcam_lock = threading.Lock()
        self._semaphore = threading.Semaphore(settings.max_concurrent_inference)
        self._shutdown = False
        self._active_inferences = 0
        self._active_lock = threading.Lock()

        self.models_loaded = True
        logger.info(f"[ModelManager] All models loaded on {self.device}")

    # --------------------------------------------------------
    #  GPU 显存管理 (修复审查问题 #22)
    # --------------------------------------------------------

    @property
    def gradcam_lock(self):
        return self._gradcam_lock

    @property
    def inference_semaphore(self):
        return self._semaphore

    def acquire_inference_slot(self) -> bool:
        """获取推理槽位，检查 GPU 显存水位

        Returns:
            True 如果可以执行推理，False 如果显存不足或正在停机
        """
        if self._shutdown:
            return False

        # 检查 GPU 显存水位
        if self.device.type == 'cuda':
            try:
                mem_allocated = torch.cuda.memory_allocated(self.device)
                mem_reserved = torch.cuda.memory_reserved(self.device)
                total_mem = torch.cuda.get_device_properties(self.device).total_memory
                usage_ratio = mem_reserved / total_mem
                if usage_ratio > settings.gpu_memory_limit_ratio:
                    logger.warning(f"[ModelManager] GPU memory high: {usage_ratio:.1%}, rejecting request")
                    return False
            except Exception:
                pass

        self._semaphore.acquire()
        with self._active_lock:
            self._active_inferences += 1
        return True

    def release_inference_slot(self):
        """释放推理槽位，按频率清理 GPU 缓存"""
        with self._inference_lock:
            self._inference_count += 1
            should_cleanup = (
                self._inference_count % settings.gpu_cache_cleanup_interval == 0
            )

        with self._active_lock:
            self._active_inferences -= 1

        self._semaphore.release()

        # 按频率清理 GPU 缓存 (修复审查问题 #22)
        if should_cleanup and self.device.type == 'cuda':
            torch.cuda.empty_cache()
            logger.info(f"[ModelManager] GPU cache cleaned after {self._inference_count} inferences")

    def get_gpu_memory_info(self) -> str:
        """获取 GPU 显存使用情况"""
        if self.device.type != 'cuda':
            return "N/A (CPU)"
        try:
            allocated = torch.cuda.memory_allocated(self.device) / 1024 / 1024
            reserved = torch.cuda.memory_reserved(self.device) / 1024 / 1024
            total = torch.cuda.get_device_properties(self.device).total_memory / 1024 / 1024
            return f"{allocated:.0f}MB / {reserved:.0f}MB / {total:.0f}MB (alloc/reserved/total)"
        except Exception:
            return "N/A"

    # --------------------------------------------------------
    #  优雅停机 (修复审查问题 #23)
    # --------------------------------------------------------

    def shutdown(self):
        """标记停机，拒绝新请求"""
        self._shutdown = True
        logger.info(f"[ModelManager] Shutdown signaled, active inferences: {self._active_inferences}")

    def wait_for_completion(self, timeout: int = None):
        """等待所有进行中的推理完成"""
        if timeout is None:
            timeout = settings.shutdown_timeout
        import time
        start = time.time()
        while time.time() - start < timeout:
            with self._active_lock:
                if self._active_inferences == 0:
                    logger.info("[ModelManager] All inferences completed")
                    return True
            time.sleep(0.5)
        with self._active_lock:
            remaining = self._active_inferences
        logger.info(f"[ModelManager] Shutdown timeout, {remaining} inferences still running")
        return False
