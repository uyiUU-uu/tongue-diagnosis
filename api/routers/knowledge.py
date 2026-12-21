# -*- coding: utf-8 -*-
"""
知识库路由 — CRUD + 搜索

权限策略（数据权限完善 Phase 4）:
  - 读接口（list/get/search/categories/rule-refs 查询）：所有登录用户可访问
  - 写接口（upload/create/update/delete/rule-refs 写入）：
      * upload/create/update/rule-refs 写入需要 kb_curator_roles（admin、curator）
      * delete 需要 kb_admin_roles（admin）
"""
import asyncio
from pathlib import PurePosixPath
from urllib.parse import urlsplit

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from pydantic import BaseModel
from api.config import settings
from api.services import auth
from api.services.knowledge_base import kb
from api.services.text_documents import MAX_TEXT_DOCUMENT_BYTES, decode_text_document

# 知识库全部接口要求登录（写操作更是必须）
router = APIRouter(prefix="/api/v1/knowledge", tags=["knowledge"],
                   dependencies=[Depends(auth.get_current_user)])


class DocCreate(BaseModel):
    title: str
    content: str
    category: str = "general"
    tags: str = ""
    source_type: str = ""
    source_url: str = ""
    citation: str = ""


class DocUpdate(BaseModel):
    title: str | None = None
    content: str | None = None
    category: str | None = None
    tags: str | None = None


@router.get("/docs")
async def list_docs(category: str = None, limit: int = 50):
    docs = kb.list_docs(category=category, limit=limit)
    return {"code": 0, "data": docs}


@router.post("/docs/upload",
             dependencies=[Depends(auth.require_role(settings.kb_curator_roles))])
async def upload_doc(
    file: UploadFile = File(...),
    title: str = Form(""),
    category: str = Form("general"),
    tags: str = Form(""),
    source_type: str = Form("txt"),
    source_url: str = Form(""),
    citation: str = Form(""),
):
    filename = PurePosixPath((file.filename or "").replace("\\", "/")).name
    if (not filename.lower().endswith(".txt") or not filename[:-4].strip()
            or any(ord(char) < 32 for char in filename)):
        raise HTTPException(422, "请选择 .txt 文档")

    title = title.strip() or filename[:-4].strip()
    category = category.strip() or "general"
    tags = tags.strip()
    source_type = source_type.strip() or "txt"
    source_url = source_url.strip()
    citation = citation.strip()
    if len(title) > 200 or len(category) > 100 or len(tags) > 500:
        raise HTTPException(422, "标题、分类或标签过长，请缩短后重试")
    if len(source_type) > 100 or len(source_url) > 2048 or len(citation) > 4000:
        raise HTTPException(422, "来源信息或引用内容过长，请缩短后重试")
    if source_url:
        try:
            source = urlsplit(source_url)
            valid_url = source.scheme.lower() in {"http", "https"} and bool(source.hostname)
            _ = source.port  # 同时校验端口格式。
        except ValueError:
            valid_url = False
        if not valid_url or any(char.isspace() or ord(char) < 32 for char in source_url):
            raise HTTPException(422, "来源链接应为有效的 http 或 https 地址")

    try:
        raw = await file.read(MAX_TEXT_DOCUMENT_BYTES + 1)
    finally:
        await file.close()
    if len(raw) > MAX_TEXT_DOCUMENT_BYTES:
        raise HTTPException(413, "TXT 文件不能超过 5 MB")
    try:
        content, encoding = await asyncio.to_thread(decode_text_document, raw)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc

    doc_id = await asyncio.to_thread(kb.add_doc, title, content, category, tags,
                                     source_type, source_url, citation)
    return {"code": 0, "data": {
        "id": doc_id, "title": title, "filename": filename,
        "encoding": encoding, "size": len(raw),
        "source_type": source_type, "source_url": source_url, "citation": citation,
    }}


@router.get("/docs/{doc_id}")
async def get_doc(doc_id: int):
    doc = kb.get_doc(doc_id)
    if not doc:
        raise HTTPException(404, "文档不存在")
    return {"code": 0, "data": doc}


@router.post("/docs",
             dependencies=[Depends(auth.require_role(settings.kb_curator_roles))])
async def create_doc(doc: DocCreate):
    doc_id = kb.add_doc(doc.title, doc.content, doc.category, doc.tags,
                        doc.source_type, doc.source_url, doc.citation)
    return {"code": 0, "data": {"id": doc_id}}


@router.put("/docs/{doc_id}",
            dependencies=[Depends(auth.require_role(settings.kb_curator_roles))])
async def update_doc(doc_id: int, doc: DocUpdate):
    exists = await asyncio.to_thread(kb.update_doc, doc_id, doc.title, doc.content, doc.category, doc.tags)
    if not exists:
        raise HTTPException(404, "文档不存在")
    return {"code": 0, "data": {"id": doc_id}}


@router.delete("/docs/{doc_id}",
               dependencies=[Depends(auth.require_role(settings.kb_admin_roles))])
async def delete_doc(doc_id: int):
    deleted = await asyncio.to_thread(kb.delete_doc, doc_id)
    if not deleted:
        raise HTTPException(404, "文档不存在")
    return {"code": 0, "data": {"id": doc_id}}


@router.get("/search")
async def search_docs(q: str, limit: int = 10):
    results = kb.search(q, limit=limit)
    return {"code": 0, "data": results}


@router.get("/categories")
async def get_categories():
    cats = kb.get_categories()
    return {"code": 0, "data": cats}


class RuleRef(BaseModel):
    rule_key: str
    doc_id: int
    note: str = ""


class RuleRefBatch(BaseModel):
    refs: list[RuleRef]


@router.get("/rule-refs")
async def list_rule_refs(limit: int = 200):
    return {"code": 0, "data": kb.list_rule_refs(limit=limit)}


@router.get("/rule-refs/{rule_key}")
async def get_rule_refs(rule_key: str):
    return {"code": 0, "data": kb.get_refs_for_rule(rule_key)}


@router.post("/rule-refs",
             dependencies=[Depends(auth.require_role(settings.kb_curator_roles))])
async def add_rule_ref(ref: RuleRef):
    ref_id = kb.add_rule_ref(ref.rule_key, ref.doc_id, ref.note)
    return {"code": 0, "data": {"id": ref_id}}


@router.post("/rule-refs/batch",
             dependencies=[Depends(auth.require_role(settings.kb_curator_roles))])
async def add_rule_refs_batch(body: RuleRefBatch):
    count = kb.add_rule_refs_batch([r.model_dump() for r in body.refs])
    return {"code": 0, "data": {"imported": count}}
