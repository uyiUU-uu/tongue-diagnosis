# -*- coding: utf-8 -*-
"""
受保护的图片访问路由（替代原先公开挂载的 StaticFiles）

GET /uploads/{date}/{filename}
GET /uploads/{kind}/{date}/{filename}

- 必须登录（Authorization 头或 ?token= 查询参数，后者供 <img> 使用）
- 严格校验路径片段格式，防止路径遍历
- P6 扩展：根据 settings.storage_backend 选择本地 FileResponse 或 OBS 读取
"""
import logging
import re
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import FileResponse, Response

from api.config import settings
from api.services import auth, database
from api.services.db.assets import IMAGE_KINDS
from api.services.storage import storage

logger = logging.getLogger(__name__)

router = APIRouter(tags=["uploads"])

UPLOAD_ROOT = settings.image_dir / "original"

_DATE_RE = re.compile(r"^\d{8}$")
_FILENAME_RE = re.compile(r"^[A-Za-z0-9_\-]+\.(jpg|jpeg|png)$", re.IGNORECASE)

_MEDIA_TYPES = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png"}


@router.get("/uploads/{date}/{filename}", include_in_schema=False)
async def serve_upload(date: str, filename: str, user: dict = Depends(auth.get_current_user)):
    return _serve_asset("original", date, filename, user)


@router.get("/uploads/{kind}/{date}/{filename}", include_in_schema=False)
async def serve_derived_upload(kind: str, date: str, filename: str,
                               user: dict = Depends(auth.get_current_user)):
    return _serve_asset(kind, date, filename, user)


def _serve_asset(kind: str, date: str, filename: str, user: dict):
    """鉴权后按存储后端返回图片内容

    鉴权逻辑保持不变：image_asset_url 做格式校验，get_image_asset 校验归属。
    读取分支：
    - local: FileResponse 直接读本地文件（向后兼容，支持 range 请求）
    - obs:   storage.read() 从 OBS 下载字节流后用 Response 返回
    """
    if kind not in IMAGE_KINDS or not _DATE_RE.fullmatch(date) or not _FILENAME_RE.fullmatch(filename):
        raise HTTPException(404, "资源不存在")
    path = settings.image_dir / kind / date / filename
    try:
        url = database.image_asset_url(path, kind)
    except (ValueError, OSError):
        raise HTTPException(404, "资源不存在")
    asset = database.get_image_asset(url, user["id"])
    if not asset or Path(asset["path"]).resolve() != path.resolve():
        raise HTTPException(404, "资源不存在")

    media_type = _MEDIA_TYPES.get(path.suffix.lower(), "application/octet-stream")
    relative_path = f"{kind}/{date}/{filename}"

    # OBS 后端：从对象存储读取字节流
    if settings.storage_backend == "obs":
        try:
            data = storage.read(relative_path)
        except Exception:
            logger.warning("[Uploads] OBS 读取失败: %s", relative_path, exc_info=True)
            raise HTTPException(404, "资源不存在")
        return Response(content=data, media_type=media_type)

    # 本地后端：直接返回文件响应（保持原有行为，支持 range 请求）
    if not path.is_file():
        raise HTTPException(404, "资源不存在")
    return FileResponse(str(path), media_type=media_type)
