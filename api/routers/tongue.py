# -*- coding: utf-8 -*-
"""
舌诊接口 — 最小可用版本

POST /api/v1/tongue/upload   上传图片，保存到 uploads/
POST /api/v1/tongue/analyze  上传图片 → 保存 → 推理 → 返回结果
GET  /api/v1/health          健康检查
"""
import os
import uuid
import time
import asyncio
import logging
from functools import partial
from contextlib import contextmanager
from datetime import datetime
from io import BytesIO

from fastapi import APIRouter, UploadFile, File, HTTPException, Form, Depends, Request
from fastapi.responses import JSONResponse
from pathlib import Path
from PIL import Image, ImageOps

from api.config import settings
from api.rate_limit import limiter
from api.services import auth, database
from api.services.storage import storage as _storage

logger = logging.getLogger(__name__)

router = APIRouter()

# ============================================================
#  本地数据库图片目录（原图/分割图/热力图/检测图 全量落盘）
# ============================================================

UPLOAD_DIR = settings.image_dir / "original"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

# 推理并发槽：默认线程池队列无界，突发流量会让任务无限堆积吃内存。
# 槽满后等待 ANALYZE_SLOT_WAIT 秒仍拿不到 → 429 快速失败；推理超过 ANALYZE_TIMEOUT 秒 → 504。
ANALYZE_SLOTS = asyncio.Semaphore(settings.max_concurrent_inference)
ANALYZE_SLOT_WAIT = 5
ANALYZE_TIMEOUT = 120

# 允许的图片类型
ALLOWED_TYPES = {"image/jpeg", "image/png", "image/jpg"}
MAX_FILE_SIZE = 10 * 1024 * 1024  # 10MB


def _save_upload(image_bytes: bytes, content_type: str, *, account_id: int,
                 member_id: int | None = None) -> str:
    """保存原图到存储后端，返回相对 URL (如 /uploads/20260804/uuid.jpg)

    保存前用 PIL 重编码：应用 EXIF 方向校正并剥离全部 EXIF 元数据
    （手机照片可能携带 GPS 坐标、设备型号等隐私信息）。
    通过存储适配层保存：本地模式落盘到 image_dir，OBS 模式上传对象存储，
    由 settings.storage_backend 决定，上层无需关心底层实现。
    """
    img = Image.open(BytesIO(image_bytes))
    img = ImageOps.exif_transpose(img)

    date_str = datetime.now().strftime("%Y%m%d")

    # 按 magic bytes 决定真实格式（不采信 content_type）
    is_png = image_bytes[:8].startswith(b'\x89PNG\r\n\x1a\n')
    ext = ".png" if is_png else ".jpg"
    filename = f"{uuid.uuid4().hex}{ext}"
    relative_path = f"original/{date_str}/{filename}"

    # 重编码到内存（不携带 exif 参数 = 剥离元数据）
    buf = BytesIO()
    if is_png:
        img.save(buf, format="PNG")
    else:
        if img.mode not in ("RGB", "L"):
            img = img.convert("RGB")
        img.save(buf, format="JPEG", quality=95)

    # 通过存储适配层保存（本地落盘 / OBS 上传）
    _storage.save(buf.getvalue(), relative_path)

    # 登记资产：用本地路径形式计算 URL 与 DB path 字段
    # （image_asset_url 仅做路径字符串运算，不要求文件真实存在）
    local_path = settings.image_dir / relative_path
    try:
        return database.register_image_asset(local_path, account_id=account_id,
                                             member_id=member_id, kind="original")
    except Exception:
        # 登记失败，清理已保存的文件/对象避免残留
        try:
            _storage.delete(relative_path)
        except Exception:
            logger.exception("[Save] 登记失败后清理存储对象也失败: %s", relative_path)
        raise


def _save_result_image(image: Image.Image, kind: str, *, account_id: int,
                       member_id: int) -> tuple[str, str]:
    """PIL 产物通过存储适配层保存并登记，避免 base64 编解码往返。

    返回 (local_path_str, url)：local_path_str 为本地路径形式，供历史快照
    inference_records.{kind}_path 持久化与归属迁移使用；url 为访问 URL。
    """
    date_str = datetime.now().strftime("%Y%m%d")
    filename = f"{uuid.uuid4().hex}.png"
    relative_path = f"{kind}/{date_str}/{filename}"

    buf = BytesIO()
    image.save(buf, format="PNG")

    # 通过存储适配层保存（本地落盘 / OBS 上传）
    _storage.save(buf.getvalue(), relative_path)

    # 登记资产：用本地路径形式计算 URL 与 DB path 字段
    local_path = settings.image_dir / relative_path
    try:
        url = database.register_image_asset(local_path, account_id=account_id,
                                            member_id=member_id, kind=kind)
    except Exception:
        # 登记失败，清理已保存的文件/对象避免残留
        try:
            _storage.delete(relative_path)
        except Exception:
            logger.exception("[Save] 登记失败后清理存储对象也失败: %s", relative_path)
        raise
    return str(local_path), url


def _error(code: int, message: str, data=None):
    return JSONResponse(status_code=code, content={"code": code, "message": message, "data": data})


@contextmanager
def _analysis_stage(request: Request, name: str):
    """Measure a fixed processing stage without storing image or account data."""
    started = time.perf_counter()
    try:
        yield
    finally:
        timings = getattr(request.state, "analysis_timings", None)
        if timings is not None:
            timings[name] = (time.perf_counter() - started) * 1000


def _check_consent(user: dict):
    """统一校验用户数据处理同意状态。

    当 settings.require_user_consent 为 True 且用户未同意时，
    返回 403 JSONResponse；否则返回 None 放行。

    错误响应格式：
        {"code": 403, "message": "需要先同意数据处理条款",
         "data": {"consent_required": True}}
    """
    if not settings.require_user_consent:
        return None
    from api.services.db.accounts import has_consent
    try:
        if has_consent(user["id"]):
            return None
    except Exception:
        logger.exception("[Consent] 检查同意状态失败 user_id=%s", user.get("id"))
        # 检查异常时保守拒绝，避免绕过同意
    return _error(
        403,
        "需要先同意数据处理条款",
        {"consent_required": True},
    )


def _persist_diagnosis(result, member_id: int, image_url: str, health_report: dict,
                       image_paths: dict, image_urls: dict | None = None) -> int:
    import json

    image_urls = image_urls or {}
    record = {
        "member_id": member_id, "image_url": image_url,
        "suggestion": result.diagnosis.text,
        "constitution": health_report.get("constitution", {}).get("type", ""),
        "rejected": result.diagnosis.rejected, "health_report": health_report,
        "detection_summary": json.dumps(result.detection, ensure_ascii=False),
        # A4 报告影像区：分割图 / G-ran 热力图地址（未生成时为空，报告对应图位隐藏）
        "segmented_url": image_urls.get("segmented", ""),
        "gradcam_url": image_urls.get("gradcam", ""),
    }
    snapshot = {
        "request_id": result.request_id, "member_id": member_id, "image_url": image_url,
        "detection_json": result.detection, "rejected": result.diagnosis.rejected,
        **{f"{kind}_path": image_paths.get(kind, "") for kind in ("segmented", "gradcam", "detection")},
    }
    for task in ("color", "coated", "crack", "indent"):
        cls = result.classifications[task]
        record.update({f"{task}_name": cls.name, f"{task}_raw": cls.name_raw,
                       f"{task}_conf": round(cls.probability, 4)})
        snapshot.update({f"{task}_probs": cls.probs, f"{task}_raw": cls.name_raw,
                         f"{task}_tta_diff": cls.tta_diff})
        if task in ("crack", "indent"):
            snapshot[f"{task}_conflict"] = cls.conflict
    history_id = database.save_history(record)
    snapshot["history_id"] = history_id
    try:
        database.save_inference_record(snapshot)
    except Exception:
        logger.exception("[History] 推理快照保存失败")
    return history_id


def _validate_image(file: UploadFile, content: bytes):
    """校验图片类型和大小（magic bytes 优先，content_type 仅作参考）

    部分手机/浏览器上传时 content_type 为空或 application/octet-stream，
    以文件头 magic bytes 为准，避免误拒绝有效图片。
    """
    head = content[:8]
    if not (head.startswith(b'\xff\xd8\xff') or head.startswith(b'\x89PNG\r\n\x1a\n')):
        return "文件不是有效的 JPG/PNG 图片，请重新选择"
    if file.content_type and file.content_type not in settings.allowed_image_types | {"application/octet-stream"}:
        if file.content_type.startswith('image/'):
            pass  # 如 image/jpg、image/webp 等以 magic bytes 为准放行
        else:
            return f"仅支持 JPG/PNG 格式，当前: {file.content_type or '未知'}"
    if len(content) > settings.max_file_size:
        return f"文件过大，最大 {settings.max_file_size / 1024 / 1024:g}MB"
    return None


# ============================================================
#  推理服务 (延迟初始化)
# ============================================================

_inference_service = None


def _get_inference_service():
    global _inference_service
    if _inference_service is None:
        from api.services.model_manager import ModelManager
        from api.services.inference_service import InferenceService
        mm = ModelManager()
        _inference_service = InferenceService(mm)
    return _inference_service


# ============================================================
#  接口
# ============================================================

@router.get("/api/v1/health")
async def health():
    """健康检查（存活探针，恒 200）。

    data.ready 表示就绪状态：DB 可读、权重就位且模型已加载。
    编排系统使用 /api/v1/ready 获取 200/503 就绪状态。
    """
    checks = {}
    try:
        from api.services import database
        database.get_history_count()
        checks["db"] = True
    except Exception as e:
        logger.warning(f"[Health] DB 检查失败: {e}")
        checks["db"] = False
    checks["weights_segmentation"] = settings.segmentation_weight.exists()
    checks["weights_multitask"] = settings.multitask_weight.exists()
    from api.services.model_manager import ModelManager
    manager = ModelManager._instance
    checks["models_loaded"] = bool(manager and getattr(manager, "models_loaded", False)
                                   and not getattr(manager, "_shutdown", False))
    ready = all(checks.values())
    return {
        "code": 0,
        "message": "ok" if ready else "degraded",
        "data": {"ready": ready, "checks": checks},
    }


@router.get("/api/v1/ready")
async def readiness():
    status = await health()
    return JSONResponse(status_code=200 if status["data"]["ready"] else 503, content=status)


@router.post("/api/v1/tongue/upload")
async def upload_tongue_image(file: UploadFile = File(...), user: dict = Depends(auth.get_current_user)):
    """上传舌照，保存到本地 uploads 目录

    返回:
        image_url: 可通过 HTTP 访问的图片路径
    """
    # 数据处理同意校验（require_user_consent=True 时强制）
    consent_err = _check_consent(user)
    if consent_err is not None:
        return consent_err

    image_bytes = await file.read(settings.max_file_size + 1)
    err = _validate_image(file, image_bytes)
    if err:
        return _error(413 if len(image_bytes) > settings.max_file_size else 422, err)

    try:
        image_url = await asyncio.to_thread(_save_upload, image_bytes, file.content_type, account_id=user["id"])
    except (OSError, ValueError, Image.DecompressionBombError):
        return _error(422, "图片格式无法识别，请使用有效的 JPG 或 PNG 图片")

    return {
        "code": 0,
        "message": "ok",
        "data": {
            "image_url": image_url,
            "filename": file.filename,
            "size": len(image_bytes),
        }
    }


@router.post("/api/v1/tongue/analyze")
@limiter.limit("10/minute")
async def analyze_tongue(request: Request, file: UploadFile = File(...), member_id: int = Form(1),
                         include_images: bool = Form(False),
                         generate_gradcam: bool = Form(False),
                         user: dict = Depends(auth.get_current_user)):
    """上传舌照 → 保存 → 推理 → 返回诊断结果（需登录；member_id 仅可为本账号成员）

    默认返回带账号归属的图片 URL；include_images=True 时额外返回 base64。
    热力图仅在 generate_gradcam=True 时生成，两项开关独立。
    """
    with _analysis_stage(request, "pipeline"):
        with _analysis_stage(request, "validate"):
            # 数据处理同意校验（require_user_consent=True 时强制）
            consent_err = _check_consent(user)
            if consent_err is not None:
                return consent_err

            auth.verify_member_access(member_id, user)
            image_bytes = await file.read(settings.max_file_size + 1)
    
            # 校验文件不为空
            if not image_bytes or len(image_bytes) == 0:
                return _error(422, "上传的文件为空，请重新选择图片")
    
            # Only report bounded type and size; filenames may contain private information.
            safe_type = file.content_type if file.content_type in ALLOWED_TYPES else "other"
            logger.info("[Analyze] 收到文件: content_type=%s, size=%d bytes", safe_type, len(image_bytes))
    
            err = _validate_image(file, image_bytes)
            if err:
                return _error(413 if len(image_bytes) > settings.max_file_size else 422, err)

            # 校验是否为有效图片（PIL 能否打开）
            try:
                from api.services.inference_service import load_image_from_bytes
                load_image_from_bytes(image_bytes)
            except Exception as e:
                logger.warning(f"[Analyze] PIL 无法识别图片: {e}")
                return _error(422, "图片格式无法识别，请使用 JPG 或 PNG 格式的有效图片")

        # 1. 保存图片
        with _analysis_stage(request, "upload_store"):
            image_url = await asyncio.to_thread(_save_upload, image_bytes, file.content_type,
                                                account_id=user["id"], member_id=member_id)

        # 2. 调用推理服务（并发槽 + 超时保护）
        loop = asyncio.get_event_loop()

        with _analysis_stage(request, "queue"):
            slots = ANALYZE_SLOTS
            try:
                await asyncio.wait_for(slots.acquire(), timeout=ANALYZE_SLOT_WAIT)
            except asyncio.TimeoutError:
                return _error(429, "当前诊断请求较多，请稍后重试")

        release_slot = True
        prediction = None
        def finish_prediction(future):
            if not future.cancelled():
                future.exception()  # 收取后台异常，防止无人处理告警。
            slots.release()

        with _analysis_stage(request, "inference"):
            try:
                service = await asyncio.to_thread(_get_inference_service)
                prediction = loop.run_in_executor(None, partial(service.predict, image_bytes,
                                                               generate_gradcam=generate_gradcam,
                                                               include_images=include_images))
                result = await asyncio.wait_for(
                    asyncio.shield(prediction),
                    timeout=ANALYZE_TIMEOUT,
                )
            except asyncio.TimeoutError:
                logger.error("[Analyze] 推理超时(>%ss)", ANALYZE_TIMEOUT)
                # executor 中的线程无法取消，真正结束后再释放槽位。
                if prediction is not None:
                    release_slot = False
                    prediction.add_done_callback(finish_prediction)
                return _error(504, "诊断超时，请稍后重试", {"image_url": image_url})
            except asyncio.CancelledError:
                if prediction is not None:
                    release_slot = False
                    prediction.add_done_callback(finish_prediction)
                raise
            except Exception as e:
                error_type = type(e).__name__
                if "NoTongueDetected" in error_type:
                    return _error(422, str(e), {"image_url": image_url})
                if "PoorImageQuality" in error_type:
                    return _error(422, str(e), {"image_url": image_url})
                logger.exception("[Analyze] 推理失败")
                return _error(500, "推理失败，请稍后重试", {"image_url": image_url})
            finally:
                if release_slot:
                    slots.release()

        # 3. 组装响应
        cls = result.classifications

        # 4. 生成中医健康报告
        with _analysis_stage(request, "report"):
            from api.services.health_report import generate_health_report
            health_report = generate_health_report(
                color_raw=cls["color"].name_raw,
                coated_raw=cls["coated"].name_raw,
                crack_raw=cls["crack"].name_raw,
                indent_raw=cls["indent"].name_raw,
                rejected=result.diagnosis.rejected,
            )

        # 5. 保存 PIL 产物并登记账号归属。关闭历史持久化时仍提供短期图片 URL。
        image_paths, image_urls = {}, {}
        history_id = None
        # Analysis and history storage are separate outcomes. A successful model
        # response must never imply that its history record was saved.
        persistence_status = "disabled"
        with _analysis_stage(request, "result_store"):
            for kind in ("segmented", "gradcam", "detection"):
                image = result.images.get(kind)
                if image is None:
                    continue
                try:
                    path, url = await asyncio.to_thread(_save_result_image, image, kind,
                                                        account_id=user["id"], member_id=member_id)
                    image_paths[kind], image_urls[kind] = path, url
                except Exception:
                    logger.exception("[History] %s 图片保存失败", kind)
        with _analysis_stage(request, "persist"):
            if settings.enable_result_persistence:
                persistence_status = "failed"
                try:
                    history_id = await asyncio.to_thread(_persist_diagnosis, result, member_id,
                                                         image_url, health_report, image_paths,
                                                         image_urls)
                    if isinstance(history_id, int) and not isinstance(history_id, bool) and history_id > 0:
                        persistence_status = "saved"
                    else:
                        history_id = None
                        logger.error("[History] 保存未返回有效记录编号")
                except Exception:
                    logger.exception("[History] 保存历史记录失败（不影响诊断结果）")

        persistence_message = {
            "saved": "分析记录已保存，可在历史记录中查看。",
            "failed": "本次分析已完成，但历史记录未保存成功。请保留本页或下载本次报告。",
            "disabled": "本次分析未保存到历史记录。请保留本页或下载本次报告。",
        }[persistence_status]

        return {
            "code": 0,
            "message": "ok",
            "data": {
                "image_url": image_url,
                "member_id": member_id,
                "history_id": history_id,
                "persistence_status": persistence_status,
                "persistence_message": persistence_message,
                "request_id": result.request_id,
                "segmented_image_url": image_urls.get("segmented"),
                "gradcam_image_url": image_urls.get("gradcam"),
                "detection_image_url": image_urls.get("detection"),
                "color": {
                    "name": cls["color"].name,
                    "confidence": round(cls["color"].probability, 4),
                    "name_raw": cls["color"].name_raw,
                },
                "coated": {
                    "name": cls["coated"].name,
                    "confidence": round(cls["coated"].probability, 4),
                    "name_raw": cls["coated"].name_raw,
                },
                "crack": {
                    "name": cls["crack"].name,
                    "confidence": round(cls["crack"].probability, 4),
                    "name_raw": cls["crack"].name_raw,
                },
                "indent": {
                    "name": cls["indent"].name,
                    "confidence": round(cls["indent"].probability, 4),
                    "name_raw": cls["indent"].name_raw,
                },
                "suggestion": result.diagnosis.text,
                "warnings": result.diagnosis.warnings,
                "rejected": result.diagnosis.rejected,
                # include_images=False 时省略 base64 图（响应瘦身，字段置 null）
                "segmented_image": result.segmented_image if include_images else None,
                "gradcam_image": result.gradcam_image if include_images else None,
                "detection": result.detection,
                "detection_image": result.detection_image if include_images else None,
                "health_report": health_report,
            }
        }
