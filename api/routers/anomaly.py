# -*- coding: utf-8 -*-
"""
异常样本池路由 — 标注闭环（P2）、训练导出（P3）、数据备份（P5）

接口:
    GET  /api/v1/anomaly/list        列出异常池
    GET  /api/v1/anomaly/stats       异常池统计
    POST /api/v1/anomaly/annotate    人工标注（回填 human_label）
    POST /api/v1/anomaly/export      导出某任务已确认样本为训练目录
    GET  /api/v1/model/versions      模型版本列表
    POST /api/v1/admin/backup        备份数据库 + 图片
"""
from fastapi import APIRouter, Depends, Header, HTTPException, Query
from pydantic import BaseModel

from api.config import settings
from api.services import auth, database

router = APIRouter(prefix="/api/v1", tags=["anomaly"])


def _require_admin(x_admin_token: str = Header(default="")):
    """管理接口鉴权：未配置 admin_token 时一律拒绝（默认安全，不再放行）"""
    if not settings.admin_token:
        raise HTTPException(403, "管理接口已禁用：请先在 .env 配置 TONGUE_ADMIN_TOKEN")
    if x_admin_token != settings.admin_token:
        raise HTTPException(403, "管理员 token 无效")


class AnnotateBody(BaseModel):
    pool_id: int
    human_label: str
    review_by: str = ""
    review_note: str = ""
    status: str = "confirmed"


class ExportBody(BaseModel):
    task: str  # color / coated / crack / indent / multi


@router.get("/anomaly/list")
async def anomaly_list(status: str = None, task: str = None, limit: int = Query(100, ge=1, le=500),
                       user: dict = Depends(auth.get_current_user)):
    rows = database.get_anomaly_list(status=status, task=task, limit=limit, account_id=user["id"])
    return {"code": 0, "data": rows}


@router.get("/anomaly/stats")
async def anomaly_stats(user: dict = Depends(auth.get_current_user)):
    return {"code": 0, "data": database.get_anomaly_stats(account_id=user["id"])}


@router.post("/anomaly/annotate")
async def anomaly_annotate(body: AnnotateBody, x_admin_token: str = Header(default="")):
    _require_admin(x_admin_token)
    ok = database.annotate_anomaly(
        body.pool_id, body.human_label, body.review_by, body.review_note, body.status
    )
    if not ok:
        raise HTTPException(404, "异常样本不存在")
    return {"code": 0, "message": "ok", "data": {"pool_id": body.pool_id}}


@router.post("/anomaly/export")
async def anomaly_export(body: ExportBody, x_admin_token: str = Header(default="")):
    _require_admin(x_admin_token)
    result = database.export_anomaly_samples(body.task)
    return {"code": 0, "data": result}


@router.get("/model/versions")
async def model_versions(task: str = None, user: dict = Depends(auth.get_current_user)):
    return {"code": 0, "data": database.list_model_versions(task=task)}


@router.post("/admin/backup")
async def admin_backup(x_admin_token: str = Header(default="")):
    _require_admin(x_admin_token)
    backup_dir = database.backup_database()
    return {"code": 0, "message": "ok", "data": {"backup_dir": backup_dir}}
