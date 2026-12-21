# -*- coding: utf-8 -*-
"""
用户同意流程专项测试（任务 ID 18）

覆盖：
  - 未同意时 upload/analyze 返回 403 + consent_required 标记
  - 同意后 upload/analyze 正常 200
  - GET /consent/status 返回同意状态
  - POST /consent 支持 version 参数
  - 不同账号同意状态隔离
  - require_user_consent=False 时不校验
  - 旧前端无 body 调用 consent 接口仍可工作（向后兼容）

运行:
    python -m pytest api/tests/test_consent_flow.py -v
"""
import io

import pytest
from PIL import Image
from fastapi.testclient import TestClient

from api.config import settings
from api.main import app
from api.services import auth, database as db
from api.services.db import connection
from api.routers import tongue


def _jpeg(size=(64, 64), color=(180, 120, 120)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="JPEG")
    return buf.getvalue()


def _headers(token: str) -> dict:
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture
def consent_client(tmp_path, monkeypatch):
    """独立 app + 临时数据库 + 显式启用同意校验。

    创建两个账号（A、B），均未同意。返回 TestClient 和两个账号的 token。
    """
    root = tmp_path / "consent_data"
    monkeypatch.setattr(settings, "data_root", root)
    monkeypatch.setattr(settings, "db_path", root / "test.db")
    monkeypatch.setattr(settings, "secret_key", "consent-test-secret-" * 3)
    monkeypatch.setattr(settings, "auth_enabled", True)
    # 显式启用同意校验
    monkeypatch.setattr(settings, "require_user_consent", True)
    monkeypatch.setattr(connection, "DB_PATH", settings.db_path)
    monkeypatch.setattr(connection, "_schema_ready", False)
    monkeypatch.setattr(tongue, "UPLOAD_DIR", settings.image_dir / "original")
    db.init_db()

    db.create_account("user_a", "unused")
    db.create_account("user_b", "unused")
    token_a = auth.create_token(1, "user_a")
    token_b = auth.create_token(2, "user_b")

    with TestClient(app) as client:
        yield client, token_a, token_b


@pytest.fixture
def consent_client_disabled(tmp_path, monkeypatch):
    """同意校验关闭的场景（require_user_consent=False）。"""
    root = tmp_path / "consent_disabled_data"
    monkeypatch.setattr(settings, "data_root", root)
    monkeypatch.setattr(settings, "db_path", root / "test.db")
    monkeypatch.setattr(settings, "secret_key", "consent-disabled-secret-" * 3)
    monkeypatch.setattr(settings, "auth_enabled", True)
    monkeypatch.setattr(settings, "require_user_consent", False)
    monkeypatch.setattr(connection, "DB_PATH", settings.db_path)
    monkeypatch.setattr(connection, "_schema_ready", False)
    monkeypatch.setattr(tongue, "UPLOAD_DIR", settings.image_dir / "original")
    db.init_db()
    db.create_account("user_c", "unused")
    token_c = auth.create_token(1, "user_c")

    with TestClient(app) as client:
        yield client, token_c


# ============================================================
#  未同意 → 403
# ============================================================

class TestConsentRequired:
    def test_upload_returns_403_when_not_consented(self, consent_client):
        client, token_a, _ = consent_client
        resp = client.post(
            "/api/v1/tongue/upload",
            files={"file": ("t.jpg", _jpeg(), "image/jpeg")},
            headers=_headers(token_a),
        )
        assert resp.status_code == 403
        body = resp.json()
        assert body["code"] == 403
        assert "同意" in body["message"]
        assert body["data"]["consent_required"] is True

    def test_analyze_returns_403_when_not_consented(self, consent_client):
        client, token_a, _ = consent_client
        # 需要先创建成员，否则会在成员校验处失败（但同意校验在成员校验之前）
        resp = client.post(
            "/api/v1/tongue/analyze",
            files={"file": ("t.jpg", _jpeg(), "image/jpeg")},
            data={"member_id": "1"},
            headers=_headers(token_a),
        )
        assert resp.status_code == 403
        body = resp.json()
        assert body["code"] == 403
        assert body["data"]["consent_required"] is True


# ============================================================
#  同意后 → 200
# ============================================================

class TestConsentGranted:
    def test_upload_returns_200_after_consent(self, consent_client):
        client, token_a, _ = consent_client
        # 记录同意
        resp = client.post("/api/v1/auth/consent", json={"version": "1.0"},
                           headers=_headers(token_a))
        assert resp.status_code == 200

        resp = client.post(
            "/api/v1/tongue/upload",
            files={"file": ("t.jpg", _jpeg(), "image/jpeg")},
            headers=_headers(token_a),
        )
        assert resp.status_code == 200
        assert resp.json()["code"] == 0

    def test_analyze_returns_200_after_consent(self, consent_client):
        client, token_a, _ = consent_client
        # 创建成员
        resp = client.post("/api/v1/members", json={"name": "测试成员"},
                           headers=_headers(token_a))
        assert resp.status_code == 200
        member_id = resp.json()["data"]["id"]

        # 记录同意
        resp = client.post("/api/v1/auth/consent", json={"version": "1.0"},
                           headers=_headers(token_a))
        assert resp.status_code == 200

        resp = client.post(
            "/api/v1/tongue/analyze",
            files={"file": ("t.jpg", _jpeg(), "image/jpeg")},
            data={"member_id": str(member_id)},
            headers=_headers(token_a),
        )
        # 推理可能成功(200)或因假模型/权重问题失败，但不应是 403
        assert resp.status_code != 403, resp.text
        body = resp.json()
        assert body["code"] != 403


# ============================================================
#  GET /consent/status
# ============================================================

class TestConsentStatus:
    def test_status_returns_false_before_consent(self, consent_client):
        client, token_a, _ = consent_client
        resp = client.get("/api/v1/auth/consent/status",
                          headers=_headers(token_a))
        assert resp.status_code == 200
        data = resp.json()["data"]
        assert data["has_consent"] is False
        assert data["version"] is None
        assert data["consent_at"] is None
        assert data["require_user_consent"] is True

    def test_status_returns_true_after_consent(self, consent_client):
        client, token_a, _ = consent_client
        # 记录同意
        resp = client.post("/api/v1/auth/consent", json={"version": "2.0"},
                           headers=_headers(token_a))
        assert resp.status_code == 200

        resp = client.get("/api/v1/auth/consent/status",
                          headers=_headers(token_a))
        assert resp.status_code == 200
        data = resp.json()["data"]
        assert data["has_consent"] is True
        assert data["version"] == "2.0"
        assert data["consent_at"] is not None

    def test_status_requires_login(self, consent_client):
        client, _, _ = consent_client
        resp = client.get("/api/v1/auth/consent/status")
        assert resp.status_code == 401


# ============================================================
#  POST /consent version 参数
# ============================================================

class TestConsentVersion:
    def test_consent_records_version(self, consent_client):
        client, token_a, _ = consent_client
        resp = client.post("/api/v1/auth/consent", json={"version": "3.1"},
                           headers=_headers(token_a))
        assert resp.status_code == 200
        data = resp.json()["data"]
        assert data["version"] == "3.1"
        assert data["consent_at"] is not None

    def test_consent_default_version_when_no_body(self, consent_client):
        """旧前端无 body 调用应使用默认版本 1.0（向后兼容）"""
        client, token_a, _ = consent_client
        resp = client.post("/api/v1/auth/consent", headers=_headers(token_a))
        assert resp.status_code == 200
        data = resp.json()["data"]
        assert data["version"] == "1.0"

    def test_consent_version_persists_in_db(self, consent_client):
        client, token_a, _ = consent_client
        client.post("/api/v1/auth/consent", json={"version": "5.0"},
                    headers=_headers(token_a))
        from api.services.db.accounts import get_consent_info
        info = get_consent_info(1)
        assert info["has_consent"] is True
        assert info["version"] == "5.0"


# ============================================================
#  账号隔离
# ============================================================

class TestConsentAccountIsolation:
    def test_consent_isolated_between_accounts(self, consent_client):
        """A 同意不影响 B 的同意状态。"""
        client, token_a, token_b = consent_client
        # A 同意
        client.post("/api/v1/auth/consent", json={"version": "1.0"},
                    headers=_headers(token_a))
        # B 未同意
        resp_b = client.get("/api/v1/auth/consent/status",
                            headers=_headers(token_b))
        assert resp_b.json()["data"]["has_consent"] is False

        # A 可上传
        resp_a = client.post(
            "/api/v1/tongue/upload",
            files={"file": ("t.jpg", _jpeg(), "image/jpeg")},
            headers=_headers(token_a),
        )
        assert resp_a.status_code == 200

        # B 仍被拒绝
        resp_b_upload = client.post(
            "/api/v1/tongue/upload",
            files={"file": ("t.jpg", _jpeg(), "image/jpeg")},
            headers=_headers(token_b),
        )
        assert resp_b_upload.status_code == 403
        assert resp_b_upload.json()["data"]["consent_required"] is True

    def test_b_consent_does_not_grant_a(self, consent_client):
        """B 同意不会让 A 通过校验（反向隔离）。"""
        client, token_a, token_b = consent_client
        # B 同意
        client.post("/api/v1/auth/consent", headers=_headers(token_b))
        # A 仍被拒绝
        resp = client.post(
            "/api/v1/tongue/upload",
            files={"file": ("t.jpg", _jpeg(), "image/jpeg")},
            headers=_headers(token_a),
        )
        assert resp.status_code == 403


# ============================================================
#  require_user_consent=False 不校验
# ============================================================

class TestConsentDisabled:
    def test_upload_succeeds_when_consent_disabled(self, consent_client_disabled):
        client, token_c = consent_client_disabled
        # 未同意，但同意校验关闭 → 应放行
        resp = client.post(
            "/api/v1/tongue/upload",
            files={"file": ("t.jpg", _jpeg(), "image/jpeg")},
            headers=_headers(token_c),
        )
        assert resp.status_code == 200
        assert resp.json()["code"] == 0

    def test_status_reports_disabled(self, consent_client_disabled):
        client, token_c = consent_client_disabled
        resp = client.get("/api/v1/auth/consent/status",
                          headers=_headers(token_c))
        assert resp.status_code == 200
        data = resp.json()["data"]
        assert data["require_user_consent"] is False
        assert data["has_consent"] is False  # 确实未同意


# ============================================================
#  get_consent_info 单元测试
# ============================================================

class TestGetConsentInfo:
    def test_get_consent_info_for_nonexistent_account(self, consent_client):
        """不存在的账号返回 has_consent=False 而非异常。"""
        from api.services.db.accounts import get_consent_info
        info = get_consent_info(99999)
        assert info["has_consent"] is False
        assert info["version"] is None
        assert info["consent_at"] is None
        assert info["account_id"] == 99999

    def test_get_consent_info_after_record(self, consent_client):
        from api.services.db.accounts import get_consent_info, record_consent
        record_consent(1, version="7.7")
        info = get_consent_info(1)
        assert info["has_consent"] is True
        assert info["version"] == "7.7"
        assert info["consent_at"] is not None
        assert info["account_id"] == 1