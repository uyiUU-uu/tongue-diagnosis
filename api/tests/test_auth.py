# -*- coding: utf-8 -*-
"""
P0 安全测试：鉴权、数据隔离、uploads 保护、EXIF 剥离、管理接口默认拒绝

运行:
    python -m pytest api/tests/test_auth.py -v
"""
import io

import pytest
from PIL import Image
from fastapi.testclient import TestClient

from api.main import app
from api.services import database
from api.routers.tongue import _save_upload

ADMIN = {"username": "admin", "password": "testpass123"}


# ============================================================
#  工具
# ============================================================

@pytest.fixture(scope="module")
def client():
    """模块级 TestClient（with 语法触发 lifespan：建库 + 初始账号）"""
    with TestClient(app) as c:
        yield c


@pytest.fixture(scope="module")
def token(client) -> str:
    return login(client)


def login(client, username="admin", password="testpass123") -> str:
    resp = client.post("/api/v1/auth/login", json={"username": username, "password": password})
    assert resp.status_code == 200, resp.text
    return resp.json()["data"]["token"]


def auth_headers(token: str) -> dict:
    return {"Authorization": f"Bearer {token}"}


def make_jpeg_with_exif() -> bytes:
    """生成带 EXIF 标签的 JPEG"""
    img = Image.new("RGB", (64, 64), (200, 100, 100))
    exif = img.getexif()
    exif[270] = "GPS TestDevice"  # ImageDescription，模拟敏感元数据
    buf = io.BytesIO()
    img.save(buf, format="JPEG", exif=exif.tobytes())
    return buf.getvalue()


# ============================================================
#  登录
# ============================================================

class TestLogin:
    def test_login_wrong_password(self, client):
        resp = client.post("/api/v1/auth/login",
                           json={"username": "admin", "password": "wrong"})
        assert resp.status_code == 401

    def test_login_unknown_user_same_message(self, client):
        """不存在的用户与错误密码返回相同提示，防用户名枚举"""
        resp = client.post("/api/v1/auth/login",
                           json={"username": "nobody", "password": "x"})
        assert resp.status_code == 401
        assert "用户名或密码错误" in resp.json()["detail"]

    def test_login_success(self, client):
        resp = client.post("/api/v1/auth/login", json=ADMIN)
        assert resp.status_code == 200
        data = resp.json()["data"]
        assert data["token"] and data["username"] == "admin"


# ============================================================
#  接口鉴权
# ============================================================

class TestProtectedEndpoints:
    def test_members_no_token_401(self, client):
        assert client.get("/api/v1/members").status_code == 401

    def test_members_bad_token_401(self, client):
        assert client.get("/api/v1/members",
                          headers=auth_headers("bad.token.here")).status_code == 401

    def test_members_with_token_200(self, client, token):
        resp = client.get("/api/v1/members", headers=auth_headers(token))
        assert resp.status_code == 200

    def test_history_no_token_401(self, client):
        assert client.get("/api/v1/history").status_code == 401

    def test_analyze_no_token_401(self, client):
        """未登录时 analyze 直接 401（在读取文件/推理之前拦截）"""
        resp = client.post("/api/v1/tongue/analyze")
        assert resp.status_code == 401

    def test_upload_no_token_401(self, client):
        resp = client.post("/api/v1/tongue/upload")
        assert resp.status_code == 401

    def test_health_open(self, client):
        """健康检查保持公开"""
        assert client.get("/api/v1/health").status_code == 200


# ============================================================
#  深度健康检查
# ============================================================

class TestDeepHealth:
    def test_health_reports_checks(self, client):
        data = client.get("/api/v1/health").json()["data"]
        assert data["checks"]["db"] is True
        assert "weights_segmentation" in data["checks"]
        assert "ready" in data


# ============================================================
#  推理并发槽：槽满快速失败 429（不无限排队）
# ============================================================

class TestAnalyzeSlots:
    def test_analyze_returns_429_when_slots_exhausted(self, client, token, monkeypatch):
        import asyncio
        from api.routers import tongue

        # 先确保有一个成员（fresh 测试库默认无成员）
        resp = client.post("/api/v1/members", json={"name": "测试成员"},
                           headers=auth_headers(token))
        member_id = resp.json()["data"]["id"]

        # 0 个槽位 + 极短等待 → 必然 429，且不进入推理
        monkeypatch.setattr(tongue, "ANALYZE_SLOTS", asyncio.Semaphore(0))
        monkeypatch.setattr(tongue, "ANALYZE_SLOT_WAIT", 0.05)

        jpeg = make_jpeg_with_exif()
        resp = client.post(
            "/api/v1/tongue/analyze",
            files={"file": ("t.jpg", jpeg, "image/jpeg")},
            data={"member_id": str(member_id)},
            headers=auth_headers(token),
        )
        assert resp.status_code == 429
        assert resp.json()["code"] == 429


# ============================================================
#  账号数据隔离（越权访问统一 404，防枚举）
# ============================================================

class TestAccountIsolation:
    def test_cross_account_member_access_404(self, client, token):
        # A 创建成员
        resp = client.post("/api/v1/members",
                           json={"name": "甲的家庭成员"},
                           headers=auth_headers(token))
        assert resp.status_code == 200
        member_id = resp.json()["data"]["id"]

        # B 账号（直接建库，模拟第二个家庭）
        from api.services import auth as auth_svc
        if not database.get_account_by_username("family_b"):
            database.create_account("family_b", auth_svc.hash_password("b_pass_123"))
        token_b = login(client, "family_b", "b_pass_123")

        # B 看不到 A 的成员列表
        members_b = client.get("/api/v1/members", headers=auth_headers(token_b)).json()["data"]
        assert all(m["id"] != member_id for m in members_b)

        # B 读/改/删 A 的成员 → 404（不是 403，避免暴露 ID 存在性）
        assert client.get(f"/api/v1/profile?member_id={member_id}",
                          headers=auth_headers(token_b)).status_code == 404
        assert client.put(f"/api/v1/members/{member_id}",
                          json={"name": "越权改名"},
                          headers=auth_headers(token_b)).status_code == 404
        assert client.delete(f"/api/v1/members/{member_id}",
                             headers=auth_headers(token_b)).status_code == 404

        # A 自己访问正常
        assert client.get(f"/api/v1/profile?member_id={member_id}",
                          headers=auth_headers(token)).status_code == 200


# ============================================================
#  uploads 保护
# ============================================================

class TestUploadsProtection:
    def test_uploads_no_token_401(self, client):
        url = _save_upload(make_jpeg_with_exif(), "image/jpeg", account_id=1)
        assert client.get(url).status_code == 401

    def test_uploads_with_token_200(self, client, token):
        url = _save_upload(make_jpeg_with_exif(), "image/jpeg", account_id=1)
        resp = client.get(url, headers=auth_headers(token))
        assert resp.status_code == 200
        assert resp.headers["content-type"] == "image/jpeg"

    def test_uploads_query_token_200(self, client, token):
        """<img> 场景：?token= 查询参数"""
        url = _save_upload(make_jpeg_with_exif(), "image/jpeg", account_id=1)
        assert client.get(f"{url}?token={token}").status_code == 200

    def test_uploads_path_traversal_rejected(self, client, token):
        for evil in ["..%2F..%2Fsecret.jpg", "..", "a.jpg%00.png", "sub/evil.jpg"]:
            resp = client.get(f"/uploads/20240101/{evil}", headers=auth_headers(token))
            assert resp.status_code in (404, 405), (evil, resp.status_code)

    def test_uploads_nonexistent_404(self, client, token):
        resp = client.get("/uploads/20240101/deadbeef.jpg", headers=auth_headers(token))
        assert resp.status_code == 404


# ============================================================
#  EXIF 剥离
# ============================================================

class TestExifStrip:
    def test_exif_metadata_removed_on_save(self):
        from api.routers.tongue import UPLOAD_DIR
        raw = make_jpeg_with_exif()
        url = _save_upload(raw, "image/jpeg", account_id=1)
        # url 形如 /uploads/20240101/xxx.jpg → 拼回磁盘路径
        parts = url.strip("/").split("/")
        saved = UPLOAD_DIR / parts[1] / parts[2]
        reopened = Image.open(saved)
        assert 270 not in reopened.getexif(), "EXIF 元数据未被剥离"
        assert reopened.size == (64, 64), "图像内容应保持"


# ============================================================
#  管理接口默认拒绝
# ============================================================

class TestAdminEndpoints:
    def test_admin_disabled_without_configured_token(self, client):
        """未配置 TONGUE_ADMIN_TOKEN 时管理接口一律 403（默认安全）"""
        assert client.post("/api/v1/admin/backup").status_code == 403
        assert client.post("/api/v1/anomaly/annotate",
                           json={"pool_id": 1, "human_label": "x"}).status_code == 403
