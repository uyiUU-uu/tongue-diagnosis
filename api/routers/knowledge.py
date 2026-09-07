# -*- coding: utf-8 -*-
"""
知识库路由 — CRUD + 搜索
"""
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from api.services.knowledge_base import kb

router = APIRouter(prefix="/api/v1/knowledge", tags=["knowledge"])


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


@router.get("/docs/{doc_id}")
async def get_doc(doc_id: int):
    doc = kb.get_doc(doc_id)
    if not doc:
        raise HTTPException(404, "文档不存在")
    return {"code": 0, "data": doc}


@router.post("/docs")
async def create_doc(doc: DocCreate):
    doc_id = kb.add_doc(doc.title, doc.content, doc.category, doc.tags,
                        doc.source_type, doc.source_url, doc.citation)
    return {"code": 0, "data": {"id": doc_id}}


@router.put("/docs/{doc_id}")
async def update_doc(doc_id: int, doc: DocUpdate):
    kb.update_doc(doc_id, doc.title, doc.content, doc.category, doc.tags)
    return {"code": 0, "data": {"id": doc_id}}


@router.delete("/docs/{doc_id}")
async def delete_doc(doc_id: int):
    kb.delete_doc(doc_id)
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


@router.post("/rule-refs")
async def add_rule_ref(ref: RuleRef):
    ref_id = kb.add_rule_ref(ref.rule_key, ref.doc_id, ref.note)
    return {"code": 0, "data": {"id": ref_id}}


@router.post("/rule-refs/batch")
async def add_rule_refs_batch(body: RuleRefBatch):
    count = kb.add_rule_refs_batch([r.model_dump() for r in body.refs])
    return {"code": 0, "data": {"imported": count}}
