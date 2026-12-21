# -*- coding: utf-8 -*-
"""A4 舌象报告接口

GET  /api/v1/history/{history_id}/report          读取报告（原始诊断 + 医生最新草稿）
PUT  /api/v1/history/{history_id}/report          保存医生修改（追加版本）
POST /api/v1/history/{history_id}/report/sign     审签（追加带签名的版本）
GET  /api/v1/history/{history_id}/report/versions 查看修改 / 审签历史

权限与历史记录详情一致：仅该记录所属成员所属账号可读写。
原始 history 记录只读，医生修改只落在 report_drafts。
"""
from typing import Any, Optional

from fastapi import APIRouter, Depends, Query
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from api.services import auth, database
from api.services.report_composer import (
    EDITABLE_FIELDS, REPORT_FIELDS, compose_report, MISSING,
)
from api.services.db.report_drafts import (
    get_latest_draft, list_draft_versions, save_draft, sign_report,
)

router = APIRouter()

_MAX_TEXT = 2000


class ReportDraftRequest(BaseModel):
    """医生在报告页的修改内容（只接受白名单字段）"""
    fields: dict[str, Any] = Field(default_factory=dict)
    reviewer_name: Optional[str] = Field(default=None, max_length=50)
    reviewer_title: Optional[str] = Field(default=None, max_length=50)


class ReportSignRequest(BaseModel):
    reviewer_name: str = Field(min_length=1, max_length=50)
    reviewer_title: str = Field(default="", max_length=50)


def _load_record(history_id: int, user: dict):
    """取记录并校验归属；返回 (record, member) 或 (None, 错误响应)"""
    record = database.get_history_detail(history_id)
    if not record:
        return None, JSONResponse(
            status_code=404,
            content={"code": 404, "message": "记录不存在", "data": None},
        )
    try:
        auth.verify_member_access(record["member_id"], user, allow_inactive=True)
    except Exception:
        # 越权统一按 404 处理，避免探测他人记录是否存在
        return None, JSONResponse(
            status_code=404,
            content={"code": 404, "message": "记录不存在", "data": None},
        )
    member = database.get_member(record["member_id"])
    return (record, member), None


def _sanitize_fields(raw: dict) -> dict:
    """只保留白名单字段，并限制文本长度；忽略未知键。"""
    clean: dict[str, Any] = {}
    if not isinstance(raw, dict):
        return clean
    for key, value in raw.items():
        if key not in EDITABLE_FIELDS:
            continue
        if key == 'report.advice':
            if isinstance(value, list):
                items = [str(v).strip()[:_MAX_TEXT] for v in value if str(v).strip()]
                if items:
                    clean[key] = items
            elif isinstance(value, str) and value.strip():
                clean[key] = [value.strip()[:_MAX_TEXT]]
            continue
        if value is None:
            continue
        text = str(value).strip()
        if not text:
            continue
        clean[key] = text[:_MAX_TEXT]
    return clean


def _editor_of(user: dict) -> str:
    return str(user.get("display_name") or user.get("nickname")
               or user.get("username") or user.get("id") or "")


def _payload(record: dict, member: dict, draft: dict | None) -> dict:
    data = compose_report(record, member, draft)
    data['field_order'] = list(REPORT_FIELDS)
    data['editable_fields'] = list(EDITABLE_FIELDS)
    data['missing_marker'] = MISSING
    return data


@router.get("/api/v1/history/{history_id}/report")
async def get_report(history_id: int, user: dict = Depends(auth.get_current_user)):
    """读取 A4 报告：原始诊断 + 医生最新草稿（若有）"""
    loaded, error = _load_record(history_id, user)
    if error:
        return error
    record, member = loaded
    draft = get_latest_draft(history_id)
    return {"code": 0, "message": "ok", "data": _payload(record, member, draft)}


@router.put("/api/v1/history/{history_id}/report")
async def save_report(history_id: int, req: ReportDraftRequest,
                      user: dict = Depends(auth.get_current_user)):
    """保存医生修改：追加一个版本，不改动原始诊断记录"""
    loaded, error = _load_record(history_id, user)
    if error:
        return error

    fields = _sanitize_fields(req.fields)
    if not fields:
        return JSONResponse(
            status_code=422,
            content={"code": 422, "message": "没有可保存的修改内容", "data": None},
        )

    draft = save_draft(
        history_id,
        fields,
        editor=_editor_of(user),
        reviewer_name=req.reviewer_name,
        reviewer_title=req.reviewer_title,
    )
    record, member = loaded
    return {"code": 0, "message": "ok", "data": {
        "version": draft["version"],
        "saved_fields": sorted(fields.keys()),
        "report": _payload(record, member, get_latest_draft(history_id)),
    }}


@router.post("/api/v1/history/{history_id}/report/sign")
async def sign(history_id: int, req: ReportSignRequest,
               user: dict = Depends(auth.get_current_user)):
    """审签：在最新版本基础上追加签名版本"""
    loaded, error = _load_record(history_id, user)
    if error:
        return error

    draft = sign_report(
        history_id,
        reviewer_name=req.reviewer_name.strip(),
        reviewer_title=req.reviewer_title.strip(),
        editor=_editor_of(user),
    )
    record, member = loaded
    return {"code": 0, "message": "ok", "data": {
        "version": draft["version"],
        "signed_at": draft["signed_at"],
        "reviewer_name": draft["reviewer_name"],
        "reviewer_title": draft["reviewer_title"],
        "report": _payload(record, member, get_latest_draft(history_id)),
    }}


@router.get("/api/v1/history/{history_id}/report/versions")
async def report_versions(history_id: int, limit: int = Query(20, ge=1, le=100),
                          user: dict = Depends(auth.get_current_user)):
    """查看该报告的修改 / 审签历史"""
    loaded, error = _load_record(history_id, user)
    if error:
        return error
    versions = list_draft_versions(history_id, limit=limit)
    return {"code": 0, "message": "ok", "data": [
        {
            "version": v["version"],
            "editor": v.get("editor"),
            "updated_at": v.get("created_at"),
            "reviewer_name": v.get("reviewer_name"),
            "reviewer_title": v.get("reviewer_title"),
            "signed_at": v.get("signed_at"),
            "changed_fields": sorted((v.get("fields") or {}).keys()),
        }
        for v in versions
    ]}
