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
import base64
import logging
from datetime import datetime

from fastapi import APIRouter, UploadFile, File, HTTPException, Form
from fastapi.staticfiles import StaticFiles
from pathlib import Path

from api.config import settings

logger = logging.getLogger(__name__)

router = APIRouter()

# ============================================================
#  本地数据库图片目录（原图/分割图/热力图/检测图 全量落盘）
# ============================================================

UPLOAD_DIR = settings.image_dir / "original"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

# 允许的图片类型
ALLOWED_TYPES = {"image/jpeg", "image/png", "image/jpg"}
MAX_FILE_SIZE = 10 * 1024 * 1024  # 10MB


def _save_upload(image_bytes: bytes, content_type: str) -> str:
    """保存原图到本地数据库 original 目录，返回相对 URL (如 /uploads/20260804/uuid.jpg)"""
    # 按日期分目录
    date_str = datetime.now().strftime("%Y%m%d")
    sub_dir = UPLOAD_DIR / date_str
    sub_dir.mkdir(parents=True, exist_ok=True)

    # 生成文件名
    ext = ".jpg" if "jpeg" in content_type or "jpg" in content_type else ".png"
    filename = f"{uuid.uuid4().hex}{ext}"
    filepath = sub_dir / filename

    # 写入文件
    with open(filepath, "wb") as f:
        f.write(image_bytes)

    # 返回可访问的 URL 路径
    return f"/uploads/{date_str}/{filename}"


def _save_base64_image(b64: str, subdir: str) -> str:
    """把 base64 图片解码落盘到本地数据库 images/<subdir>/<date>/，返回绝对路径（存库用）"""
    if not b64:
        return ""
    try:
        data = base64.b64decode(b64)
    except Exception:
        return ""
    if not data:
        return ""
    date_str = datetime.now().strftime("%Y%m%d")
    d = settings.image_dir / subdir / date_str
    d.mkdir(parents=True, exist_ok=True)
    filename = f"{uuid.uuid4().hex}.png"
    path = d / filename
    with open(path, "wb") as f:
        f.write(data)
    return str(path)


def _validate_image(file: UploadFile, content: bytes):
    """校验图片类型和大小（magic bytes 优先，content_type 仅作参考）

    部分手机/浏览器上传时 content_type 为空或 application/octet-stream，
    以文件头 magic bytes 为准，避免误拒绝有效图片。
    """
    head = content[:8]
    if not (head.startswith(b'\xff\xd8\xff') or head.startswith(b'\x89PNG\r\n\x1a\n')):
        return "文件不是有效的 JPG/PNG 图片，请重新选择"
    if file.content_type and file.content_type not in ALLOWED_TYPES:
        if file.content_type.startswith('image/'):
            pass  # 如 image/jpg、image/webp 等以 magic bytes 为准放行
        else:
            return f"仅支持 JPG/PNG 格式，当前: {file.content_type or '未知'}"
    if len(content) > MAX_FILE_SIZE:
        return f"文件过大 ({len(content)/1024/1024:.1f}MB)，最大 10MB"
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
    """健康检查"""
    return {"code": 0, "message": "ok", "data": None}


@router.post("/api/v1/tongue/upload")
async def upload_tongue_image(file: UploadFile = File(...)):
    """上传舌照，保存到本地 uploads 目录

    返回:
        image_url: 可通过 HTTP 访问的图片路径
    """
    image_bytes = await file.read()
    err = _validate_image(file, image_bytes)
    if err:
        return {"code": 400, "message": err, "data": None}

    image_url = _save_upload(image_bytes, file.content_type)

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
async def analyze_tongue(file: UploadFile = File(...), member_id: int = Form(1),
                         include_images: bool = Form(True)):
    """上传舌照 → 保存 → 推理 → 返回诊断结果

    include_images=False 时响应不含 3 张 base64 图（瘦身，字段置 null），
    默认 True 保持向后兼容。

    返回:
        color:       { name, confidence }
        coated:      { name, confidence }
        crack:       { name, confidence }
        indent:      { name, confidence }
        suggestion:  诊断建议文本
        image_url:   保存的图片路径
        segmented_image: 分割裁剪后的舌体图 base64（include_images=False 时为 null）
    """
    image_bytes = await file.read()
    
    # 校验文件不为空
    if not image_bytes or len(image_bytes) == 0:
        return {"code": 400, "message": "上传的文件为空，请重新选择图片", "data": None}
    
    # 打印调试信息
    logger.info(f"[Analyze] 收到文件: filename={file.filename}, content_type={file.content_type}, size={len(image_bytes)} bytes")
    
    err = _validate_image(file, image_bytes)
    if err:
        return {"code": 400, "message": err, "data": None}

    # 校验是否为有效图片（PIL 能否打开）
    try:
        from api.services.inference_service import load_image_from_bytes
        load_image_from_bytes(image_bytes)
    except Exception as e:
        logger.warning(f"[Analyze] PIL 无法识别图片: {e}")
        return {"code": 400, "message": f"图片格式无法识别，请使用 JPG 或 PNG 格式的有效图片", "data": None}

    # 1. 保存图片
    image_url = _save_upload(image_bytes, file.content_type)

    # 2. 调用推理服务
    import asyncio
    service = _get_inference_service()
    loop = asyncio.get_event_loop()

    try:
        result = await loop.run_in_executor(None, service.predict, image_bytes)
    except Exception as e:
        error_type = type(e).__name__
        if "NoTongueDetected" in error_type:
            return {
                "code": 422,
                "message": str(e),
                "data": {"image_url": image_url}
            }
        if "PoorImageQuality" in error_type:
            return {
                "code": 422,
                "message": str(e),
                "data": {"image_url": image_url}
            }
        return {
            "code": 500,
            "message": f"推理失败: {str(e)}",
            "data": {"image_url": image_url}
        }

    # 3. 组装响应
    cls = result.classifications

    # 4. 生成中医健康报告
    from api.services.health_report import generate_health_report
    health_report = generate_health_report(
        color_raw=cls["color"].name_raw,
        coated_raw=cls["coated"].name_raw,
        crack_raw=cls["crack"].name_raw,
        indent_raw=cls["indent"].name_raw,
        rejected=result.diagnosis.rejected,
    )

    # 5. 保存到历史记录（不影响主流程）
    try:
        from api.services import database
        import json

        # 中间产物全量落盘到本地数据库（分割图/热力图/检测图）
        segmented_path = _save_base64_image(result.segmented_image, "segmented")
        gradcam_path = _save_base64_image(result.gradcam_image, "gradcam")
        detection_path = _save_base64_image(result.detection_image, "detection")

        history_id = database.save_history({
            "member_id": member_id,
            "image_url": image_url,
            "color_name": cls["color"].name,
            "color_raw": cls["color"].name_raw,
            "color_conf": round(cls["color"].probability, 4),
            "coated_name": cls["coated"].name,
            "coated_raw": cls["coated"].name_raw,
            "coated_conf": round(cls["coated"].probability, 4),
            "crack_name": cls["crack"].name,
            "crack_raw": cls["crack"].name_raw,
            "crack_conf": round(cls["crack"].probability, 4),
            "indent_name": cls["indent"].name,
            "indent_raw": cls["indent"].name_raw,
            "indent_conf": round(cls["indent"].probability, 4),
            "suggestion": result.diagnosis.text,
            "constitution": health_report.get("constitution", {}).get("type", ""),
            "rejected": result.diagnosis.rejected,
            "health_report": health_report,
            "detection_summary": json.dumps(result.detection, ensure_ascii=False),
        })

        # 6. 保存推理快照（数据资产层：完整概率 + TTA 差异 + 冲突标志 + 图片路径）
        database.save_inference_record({
            "request_id": result.request_id,
            "history_id": history_id,
            "member_id": member_id,
            "image_url": image_url,
            "segmented_path": segmented_path,
            "gradcam_path": gradcam_path,
            "detection_path": detection_path,
            "color_probs": cls["color"].probs,
            "coated_probs": cls["coated"].probs,
            "crack_probs": cls["crack"].probs,
            "indent_probs": cls["indent"].probs,
            "color_tta_diff": cls["color"].tta_diff,
            "coated_tta_diff": cls["coated"].tta_diff,
            "crack_tta_diff": cls["crack"].tta_diff,
            "indent_tta_diff": cls["indent"].tta_diff,
            "crack_conflict": cls["crack"].conflict,
            "indent_conflict": cls["indent"].conflict,
            "detection_json": result.detection,
            "rejected": result.diagnosis.rejected,
            "color_raw": cls["color"].name_raw,
            "coated_raw": cls["coated"].name_raw,
            "crack_raw": cls["crack"].name_raw,
            "indent_raw": cls["indent"].name_raw,
        })
    except Exception as e:
        logger.warning(f"[History] 保存历史记录失败（不影响诊断结果）: {e}")

    return {
        "code": 0,
        "message": "ok",
        "data": {
            "image_url": image_url,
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
