"""仅用临时知识库验证文献删除、引用事务与失效编辑。"""
import sqlite3

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from api.config import settings
from api.routers import knowledge
from api.services import auth
from api.services.knowledge_base import KnowledgeBase


@pytest.fixture
def temporary_knowledge(tmp_path, monkeypatch):
    kb = KnowledgeBase()
    kb.db_path = str(tmp_path / "knowledge_delete.db")
    kb.init_table()
    monkeypatch.setattr(knowledge, "kb", kb)
    monkeypatch.setattr(settings, "auth_enabled", True)
    monkeypatch.setattr(settings, "secret_key", "synthetic-knowledge-delete-secret-" * 2)
    token = auth.create_token(95, "knowledge_delete_test", role="admin")
    app = FastAPI()
    app.include_router(knowledge.router)
    with TestClient(app) as client:
        yield kb, client, {"Authorization": "Bearer " + token}


def test_delete_removes_document_and_its_refs_but_preserves_other_documents(temporary_knowledge):
    kb, client, headers = temporary_knowledge
    removed = kb.add_doc("待删除的合成文献", "合成删除检索词", tags="删除标签")
    kept = kb.add_doc("保留的合成文献", "保留检索词")
    kb.add_rule_ref("白苔", removed, "合成引用一")
    kb.add_rule_ref("齿痕舌", removed, "合成引用二")
    kb.add_rule_ref("白苔", kept, "保留引用")
    response = client.delete(f"/api/v1/knowledge/docs/{removed}", headers=headers)
    assert response.status_code == 200 and response.json()["code"] == 0
    assert kb.get_doc(removed) is None
    assert kb.search("合成删除检索词") == []
    assert all(doc["id"] != removed for doc in kb.retrieve("合成删除检索词"))
    assert kb.get_doc(kept)["content"] == "保留检索词"
    assert [ref["doc_id"] for ref in kb.list_rule_refs()] == [kept]
    assert client.get(f"/api/v1/knowledge/docs/{removed}", headers=headers).status_code == 404
    assert client.delete(f"/api/v1/knowledge/docs/{removed}", headers=headers).status_code == 404
    assert client.delete("/api/v1/knowledge/docs/99999", headers=headers).status_code == 404


def test_delete_and_edit_require_login(temporary_knowledge):
    kb, client, _ = temporary_knowledge
    doc_id = kb.add_doc("受保护文献", "原始合成正文")
    assert client.delete(f"/api/v1/knowledge/docs/{doc_id}").status_code == 401
    assert client.put(f"/api/v1/knowledge/docs/{doc_id}", json={"content": "修改"}).status_code == 401
    assert kb.get_doc(doc_id)["content"] == "原始合成正文"


def test_edit_of_deleted_document_returns_404(temporary_knowledge):
    kb, client, headers = temporary_knowledge
    doc_id = kb.add_doc("失效编辑文献", "原始合成正文")
    assert kb.delete_doc(doc_id) is True
    response = client.put(f"/api/v1/knowledge/docs/{doc_id}", headers=headers,
                          json={"title": "旧弹窗保存", "content": "新的合成正文"})
    assert response.status_code == 404
    assert kb.get_doc(doc_id) is None
    assert kb.update_doc(doc_id, title="修改不存在文献") is False


def test_empty_update_is_a_noop_for_existing_document_and_404_for_missing(temporary_knowledge, monkeypatch):
    kb, client, headers = temporary_knowledge
    doc_id = kb.add_doc("空更新文献", "原始合成正文")
    before = kb.get_doc(doc_id)
    captured = []
    original_get_conn = kb._get_conn
    def get_conn():
        conn = original_get_conn()
        captured.append(conn)
        return conn
    monkeypatch.setattr(kb, "_get_conn", get_conn)
    assert kb.update_doc(doc_id) is True
    with pytest.raises(sqlite3.ProgrammingError):
        captured[-1].execute("SELECT 1")
    assert client.put(f"/api/v1/knowledge/docs/{doc_id}", headers=headers, json={}).status_code == 200
    assert kb.get_doc(doc_id) == before
    assert client.put("/api/v1/knowledge/docs/99999", headers=headers, json={}).status_code == 404


def test_delete_rolls_back_refs_if_document_deletion_fails(temporary_knowledge):
    kb, _, _ = temporary_knowledge
    doc_id = kb.add_doc("事务测试文献", "合成事务正文")
    ref_id = kb.add_rule_ref("白苔", doc_id, "应回滚保留的引用")
    conn = kb._get_conn()
    try:
        conn.execute("""
            CREATE TRIGGER stop_test_delete BEFORE DELETE ON knowledge_docs
            BEGIN SELECT RAISE(ABORT, 'synthetic delete constraint'); END
        """)
        conn.commit()
    finally:
        conn.close()
    with pytest.raises(sqlite3.IntegrityError):
        kb.delete_doc(doc_id)
    assert kb.get_doc(doc_id) is not None
    assert [ref["id"] for ref in kb.list_rule_refs()] == [ref_id]
