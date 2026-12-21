# -*- coding: utf-8 -*-
"""
数据权限测试 — 角色越权测试（Phase 4）

覆盖:
  - admin  角色可以上传 / 更新 / 删除知识文档
  - curator 角色可以上传 / 更新，但不能删除（403）
  - user   角色不能写知识库（上传 / 更新 / 删除均 403）
  - 所有登录用户可读知识库（list / get / search）
  - POST /api/v1/auth/consent 同意记录接口

运行:
    python -m pytest api/tests/test_permissions.py -v
"""
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from types import SimpleNamespace

from api.config import settings
from api.main import app as real_app
from api.routers import knowledge as knowledge_router
from api.services import auth, database
from api.services.knowledge_base import KnowledgeBase


DOCUMENT_BYTES = "合成舌象权限测试文献。".encode("utf-8")


def _headers(token: str) -> dict:
    return {"Authorization": f"Bearer {token}"}


# ============================================================
#  知识库写接口角色检查（独立 app + 临时 kb）
# ============================================================

@pytest.fixture
def knowledge_perm_client(tmp_path, monkeypatch):
    """独立 app + 临时知识库 + 三种角色 token。

    角色检查只依赖 token payload 中的 role 字段（get_current_user → decode_token），
    不查数据库，因此无需创建真实账号。
    """
    temporary_kb = KnowledgeBase()
    temporary_kb.db_path = str(tmp_path / "test_permissions_kb.db")
    temporary_kb.init_table()
    monkeypatch.setattr(knowledge_router, "kb", temporary_kb)
    monkeypatch.setattr(settings, "auth_enabled", True)
    monkeypatch.setattr(settings, "secret_key", "perm-test-secret-key-" * 2)

    admin_token = auth.create_token(101, "perm_admin", role="admin")
    curator_token = auth.create_token(102, "perm_curator", role="curator")
    user_token = auth.create_token(103, "perm_user", role="user")

    app = FastAPI()
    app.include_router(knowledge_router.router)
    with TestClient(app) as client:
        yield SimpleNamespace(
            client=client, kb=temporary_kb,
            admin_token=admin_token,
            curator_token=curator_token,
            user_token=user_token,
        )


def _upload(client, token, content=DOCUMENT_BYTES, filename="权限测试.txt"):
    return client.post(
        "/api/v1/knowledge/docs/upload",
        headers=_headers(token),
        files={"file": (filename, content, "text/plain")},
    )


# ---- admin 可以全部写操作 ----

def test_admin_can_upload_knowledge(knowledge_perm_client):
    ctx = knowledge_perm_client
    resp = _upload(ctx.client, ctx.admin_token)
    assert resp.status_code == 200, resp.text
    assert resp.json()["code"] == 0
    doc_id = resp.json()["data"]["id"]
    assert ctx.kb.get_doc(doc_id) is not None


def test_admin_can_update_knowledge(knowledge_perm_client):
    ctx = knowledge_perm_client
    doc_id = ctx.kb.add_doc("待更新文献", "原始正文")
    resp = ctx.client.put(
        f"/api/v1/knowledge/docs/{doc_id}",
        headers=_headers(ctx.admin_token),
        json={"title": "管理员更新后", "content": "更新正文"},
    )
    assert resp.status_code == 200, resp.text
    assert ctx.kb.get_doc(doc_id)["content"] == "更新正文"


def test_admin_can_delete_knowledge(knowledge_perm_client):
    ctx = knowledge_perm_client
    doc_id = ctx.kb.add_doc("待删除文献", "原始正文")
    resp = ctx.client.delete(
        f"/api/v1/knowledge/docs/{doc_id}",
        headers=_headers(ctx.admin_token),
    )
    assert resp.status_code == 200, resp.text
    assert ctx.kb.get_doc(doc_id) is None


def test_admin_can_create_knowledge_via_json(knowledge_perm_client):
    ctx = knowledge_perm_client
    resp = ctx.client.post(
        "/api/v1/knowledge/docs",
        headers=_headers(ctx.admin_token),
        json={"title": "JSON 创建", "content": "JSON 正文"},
    )
    assert resp.status_code == 200, resp.text


# ---- user 不能写知识库 ----

def test_user_cannot_upload_knowledge(knowledge_perm_client):
    ctx = knowledge_perm_client
    resp = _upload(ctx.client, ctx.user_token)
    assert resp.status_code == 403, resp.text
    assert ctx.kb.list_docs() == []


def test_user_cannot_create_knowledge_via_json(knowledge_perm_client):
    ctx = knowledge_perm_client
    resp = ctx.client.post(
        "/api/v1/knowledge/docs",
        headers=_headers(ctx.user_token),
        json={"title": "越权创建", "content": "越权正文"},
    )
    assert resp.status_code == 403, resp.text
    assert ctx.kb.list_docs() == []


def test_user_cannot_update_knowledge(knowledge_perm_client):
    ctx = knowledge_perm_client
    doc_id = ctx.kb.add_doc("已有文献", "原始正文")
    resp = ctx.client.put(
        f"/api/v1/knowledge/docs/{doc_id}",
        headers=_headers(ctx.user_token),
        json={"content": "越权修改"},
    )
    assert resp.status_code == 403, resp.text
    # 内容未被修改
    assert ctx.kb.get_doc(doc_id)["content"] == "原始正文"


def test_user_cannot_delete_knowledge(knowledge_perm_client):
    ctx = knowledge_perm_client
    doc_id = ctx.kb.add_doc("已有文献", "原始正文")
    resp = ctx.client.delete(
        f"/api/v1/knowledge/docs/{doc_id}",
        headers=_headers(ctx.user_token),
    )
    assert resp.status_code == 403, resp.text
    assert ctx.kb.get_doc(doc_id) is not None


# ---- curator 可以上传 / 更新，但不能删除 ----

def test_curator_can_upload_knowledge(knowledge_perm_client):
    ctx = knowledge_perm_client
    resp = _upload(ctx.client, ctx.curator_token)
    assert resp.status_code == 200, resp.text
    assert resp.json()["code"] == 0


def test_curator_can_update_knowledge(knowledge_perm_client):
    ctx = knowledge_perm_client
    doc_id = ctx.kb.add_doc("待更新文献", "原始正文")
    resp = ctx.client.put(
        f"/api/v1/knowledge/docs/{doc_id}",
        headers=_headers(ctx.curator_token),
        json={"content": "策展人更新"},
    )
    assert resp.status_code == 200, resp.text
    assert ctx.kb.get_doc(doc_id)["content"] == "策展人更新"


def test_curator_cannot_delete_knowledge(knowledge_perm_client):
    ctx = knowledge_perm_client
    doc_id = ctx.kb.add_doc("待删除文献", "原始正文")
    resp = ctx.client.delete(
        f"/api/v1/knowledge/docs/{doc_id}",
        headers=_headers(ctx.curator_token),
    )
    assert resp.status_code == 403, resp.text
    assert ctx.kb.get_doc(doc_id) is not None


# ---- 所有登录用户可读知识库 ----

def test_user_can_list_docs(knowledge_perm_client):
    ctx = knowledge_perm_client
    ctx.kb.add_doc("公开文献", "公开正文")
    resp = ctx.client.get("/api/v1/knowledge/docs", headers=_headers(ctx.user_token))
    assert resp.status_code == 200
    assert len(resp.json()["data"]) >= 1


def test_user_can_search_docs(knowledge_perm_client):
    ctx = knowledge_perm_client
    ctx.kb.add_doc("舌色研究", "舌色分类相关内容")
    resp = ctx.client.get(
        "/api/v1/knowledge/search",
        headers=_headers(ctx.user_token),
        params={"q": "舌色"},
    )
    assert resp.status_code == 200


def test_user_can_get_doc_by_id(knowledge_perm_client):
    ctx = knowledge_perm_client
    doc_id = ctx.kb.add_doc("单篇文献", "单篇正文")
    resp = ctx.client.get(
        f"/api/v1/knowledge/docs/{doc_id}",
        headers=_headers(ctx.user_token),
    )
    assert resp.status_code == 200
    assert resp.json()["data"]["id"] == doc_id


# ---- 未登录写接口 401（角色检查在认证之后） ----

def test_anonymous_upload_returns_401(knowledge_perm_client):
    ctx = knowledge_perm_client
    resp = ctx.client.post(
        "/api/v1/knowledge/docs/upload",
        files={"file": ("测试.txt", DOCUMENT_BYTES, "text/plain")},
    )
    assert resp.status_code == 401


# ============================================================
#  同意记录接口（真实 app + 真实数据库）
# ============================================================

@pytest.fixture(scope="module")
def real_client():
    """模块级 TestClient，触发 lifespan 建库 + bootstrap admin 账号"""
    with TestClient(real_app) as c:
        yield c


def _login_admin(client) -> str:
    resp = client.post(
        "/api/v1/auth/login",
        json={"username": "admin", "password": "testpass123"},
    )
    assert resp.status_code == 200, resp.text
    return resp.json()["data"]["token"]


class TestConsentRecording:
    def test_consent_endpoint_records_and_returns_ok(self, real_client):
        token = _login_admin(real_client)
        resp = real_client.post(
            "/api/v1/auth/consent", headers=_headers(token)
        )
        assert resp.status_code == 200
        assert resp.json()["code"] == 0
        assert "同意" in resp.json()["message"]

    def test_consent_persists_to_database(self, real_client):
        from api.services.db.accounts import has_consent, record_consent
        # admin 账号 id=1
        record_consent(1, version="1.0")
        assert has_consent(1) is True

    def test_consent_requires_login(self, real_client):
        resp = real_client.post("/api/v1/auth/consent")
        assert resp.status_code == 401


# ============================================================
#  登录返回 role 字段
# ============================================================

class TestLoginRoleField:
    def test_login_response_includes_role(self, real_client):
        resp = real_client.post(
            "/api/v1/auth/login",
            json={"username": "admin", "password": "testpass123"},
        )
        assert resp.status_code == 200
        data = resp.json()["data"]
        assert "role" in data
        assert data["role"] == "admin"

    def test_me_endpoint_includes_role(self, real_client):
        token = _login_admin(real_client)
        resp = real_client.get("/api/v1/auth/me", headers=_headers(token))
        assert resp.status_code == 200
        data = resp.json()["data"]
        assert data.get("role") == "admin"


# ============================================================
#  bootstrap 账号角色为 admin
# ============================================================

def test_bootstrap_account_has_admin_role(real_client):
    """ensure_bootstrap_account 应将 bootstrap 账号 role 设为 admin"""
    from api.services.db.accounts import get_account_role
    account = database.get_account_by_username("admin")
    assert account is not None
    assert get_account_role(account["id"]) == "admin"