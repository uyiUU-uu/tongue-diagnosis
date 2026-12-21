# -*- coding: utf-8 -*-
"""
我的账号管理功能专项测试（任务 ID 26）

覆盖：
  账号信息：
    - 已登录用户可读取自己的账号信息
    - 未登录被拒绝(401)
    - 返回字段不含 password_hash/token_version 等敏感信息

  昵称：
    - 中文昵称保存成功，刷新后仍存在
    - 空值允许(设为 None)，超长(>32)被拒绝
    - 修改昵称不影响用户名或家庭成员 nickname
    - PATCH 请求传入 role/account_id 等额外字段被拒绝(extra=forbid)

  密码：
    - 当前密码错误时拒绝(401)
    - 新旧密码相同时拒绝
    - 确认密码不一致被拒绝
    - 密码不合规(无字母/无数字/太短)被拒绝
    - 修改后旧密码无法登录，新密码可以登录
    - 修改后所有旧 Token 失效(用旧 token 访问 me 返回 401)
    - 其他账号 Token 仍有效

  退出：
    - 退出后使用旧 Token 调用受保护接口被拒绝(401)
    - 退出不删除任何成员或健康数据
    - 其他账号的 Token 不受影响

  权限与隔离：
    - 注册账号仍是普通用户(role=user)
    - 不同账号的数据隔离有效
    - 无法通过 PATCH 修改他人账号(account_id 从 token 获取)

运行:
    set KMP_DUPLICATE_LIB_OK=TRUE
    python -m pytest api/tests/test_account_management.py -v --tb=short
"""
import pytest
from fastapi.testclient import TestClient

from api.config import settings
from api.main import app
from api.services import auth, database as db
from api.services.db import connection


def _headers(token: str) -> dict:
    return {"Authorization": f"Bearer {token}"}


def _register(client, username: str, password: str = "Pass1234"):
    """注册并登录返回 token。"""
    resp = client.post("/api/v1/auth/register", json={
        "username": username,
        "password": password,
        "confirm_password": password,
    })
    assert resp.status_code == 200, resp.text
    resp = client.post("/api/v1/auth/login", json={
        "username": username, "password": password,
    })
    assert resp.status_code == 200, resp.text
    return resp.json()["data"]["token"]


@pytest.fixture
def acct_client(tmp_path, monkeypatch):
    """独立 app + 临时数据库。

    启动时通过 lifespan 自动创建 bootstrap admin 账号。
    """
    root = tmp_path / "acct_data"
    monkeypatch.setattr(settings, "data_root", root)
    monkeypatch.setattr(settings, "db_path", root / "test.db")
    monkeypatch.setattr(settings, "secret_key", "acct-test-secret-" * 3)
    monkeypatch.setattr(settings, "auth_enabled", True)
    monkeypatch.setattr(settings, "require_user_consent", False)
    monkeypatch.setattr(connection, "DB_PATH", settings.db_path)
    monkeypatch.setattr(connection, "_schema_ready", False)
    db.init_db()

    with TestClient(app) as client:
        yield client


# ============================================================
#  账号信息
# ============================================================

class TestAccountInfo:
    def test_get_me_returns_profile(self, acct_client):
        """已登录用户可读取自己的账号信息"""
        token = _register(acct_client, "alice_info")
        resp = acct_client.get("/api/v1/auth/me", headers=_headers(token))
        assert resp.status_code == 200, resp.text
        data = resp.json()["data"]
        assert data["username"] == "alice_info"
        assert "id" in data
        assert "role" in data
        assert "created_at" in data

    def test_get_me_no_token_401(self, acct_client):
        """未登录被拒绝"""
        resp = acct_client.get("/api/v1/auth/me")
        assert resp.status_code == 401

    def test_get_me_excludes_sensitive_fields(self, acct_client):
        """返回字段不含 password_hash / token_version 等敏感信息"""
        token = _register(acct_client, "bob_sensitive")
        resp = acct_client.get("/api/v1/auth/me", headers=_headers(token))
        data = resp.json()["data"]
        assert "password_hash" not in data
        assert "token_version" not in data
        assert "password" not in data

    def test_get_me_returns_nickname_and_consent(self, acct_client):
        """返回字段包含 nickname / consent_at / consent_version"""
        token = _register(acct_client, "carol_full")
        resp = acct_client.get("/api/v1/auth/me", headers=_headers(token))
        data = resp.json()["data"]
        assert "nickname" in data
        assert "consent_at" in data
        assert "consent_version" in data


# ============================================================
#  昵称
# ============================================================

class TestNickname:
    def test_chinese_nickname_persists(self, acct_client):
        """中文昵称保存成功，刷新后仍存在"""
        token = _register(acct_client, "nick_cn")
        resp = acct_client.patch("/api/v1/auth/me",
                                 json={"nickname": "小明同学"},
                                 headers=_headers(token))
        assert resp.status_code == 200, resp.text
        assert resp.json()["data"]["nickname"] == "小明同学"
        # 再查一次确认持久化
        resp2 = acct_client.get("/api/v1/auth/me", headers=_headers(token))
        assert resp2.json()["data"]["nickname"] == "小明同学"

    def test_empty_nickname_allowed(self, acct_client):
        """空值允许(设为 None)"""
        token = _register(acct_client, "nick_empty")
        # 先设置一个非空昵称
        acct_client.patch("/api/v1/auth/me",
                          json={"nickname": "有昵称"},
                          headers=_headers(token))
        # 再清空
        resp = acct_client.patch("/api/v1/auth/me",
                                 json={"nickname": ""},
                                 headers=_headers(token))
        assert resp.status_code == 200, resp.text
        assert resp.json()["data"]["nickname"] is None

    def test_too_long_nickname_rejected(self, acct_client):
        """超长(>32)被拒绝"""
        token = _register(acct_client, "nick_long")
        resp = acct_client.patch("/api/v1/auth/me",
                                 json={"nickname": "a" * 33},
                                 headers=_headers(token))
        assert resp.status_code == 422

    def test_nickname_does_not_affect_username(self, acct_client):
        """修改昵称不影响用户名"""
        token = _register(acct_client, "nick_user")
        acct_client.patch("/api/v1/auth/me",
                          json={"nickname": "新昵称"},
                          headers=_headers(token))
        resp = acct_client.get("/api/v1/auth/me", headers=_headers(token))
        data = resp.json()["data"]
        assert data["username"] == "nick_user"
        assert data["nickname"] == "新昵称"

    def test_nickname_does_not_affect_member_nickname(self, acct_client):
        """修改账号昵称不影响家庭成员 nickname"""
        token = _register(acct_client, "nick_member")
        # 同意（避免后续操作被拦截）
        acct_client.post("/api/v1/auth/consent", headers=_headers(token))
        # 取默认成员的 nickname
        members = acct_client.get("/api/v1/members",
                                  headers=_headers(token)).json()["data"]
        assert len(members) >= 1
        member_nickname_before = members[0]["nickname"]
        # 修改账号昵称
        acct_client.patch("/api/v1/auth/me",
                          json={"nickname": "账号昵称XYZ"},
                          headers=_headers(token))
        # 成员 nickname 不变
        members_after = acct_client.get("/api/v1/members",
                                        headers=_headers(token)).json()["data"]
        assert members_after[0]["nickname"] == member_nickname_before

    def test_patch_rejects_extra_fields(self, acct_client):
        """PATCH 请求传入 role / account_id 等额外字段被拒绝(extra=forbid)"""
        token = _register(acct_client, "nick_extra")
        # 传 role
        resp = acct_client.patch("/api/v1/auth/me",
                                 json={"nickname": "x", "role": "admin"},
                                 headers=_headers(token))
        assert resp.status_code == 422
        # 传 account_id
        resp = acct_client.patch("/api/v1/auth/me",
                                 json={"nickname": "x", "account_id": 999},
                                 headers=_headers(token))
        assert resp.status_code == 422
        # 传 password
        resp = acct_client.patch("/api/v1/auth/me",
                                 json={"nickname": "x", "password": "Pass1234"},
                                 headers=_headers(token))
        assert resp.status_code == 422

    def test_patch_no_token_401(self, acct_client):
        """未登录 PATCH 被拒绝"""
        resp = acct_client.patch("/api/v1/auth/me", json={"nickname": "x"})
        assert resp.status_code == 401


# ============================================================
#  密码
# ============================================================

class TestChangePassword:
    @pytest.mark.parametrize("new_password, expected_bytes, status", [
        pytest.param("A1" + "a" * 70, 72, 200, id="ascii-72"),
        pytest.param("A1" + "a" * 71, 73, 422, id="ascii-73"),
        pytest.param("A1" + "界" * 23 + "a", 72, 200, id="utf8-72"),
        pytest.param("A1" + "界" * 23 + "aa", 73, 422, id="utf8-73"),
    ])
    def test_new_password_byte_boundary(self, acct_client, new_password, expected_bytes, status):
        """拒绝超字节上限的新密码时，原密码和当前会话必须保持有效。"""
        assert len(new_password.encode("utf-8")) == expected_bytes
        username = "pwd_byte_boundary"
        old_password = "OldPass123"
        token = _register(acct_client, username, old_password)
        response = acct_client.post("/api/v1/auth/change-password", json={
            "current_password": old_password,
            "new_password": new_password,
            "confirm_password": new_password,
        }, headers=_headers(token))
        assert response.status_code == status, response.text
        old_login = acct_client.post("/api/v1/auth/login", json={
            "username": username, "password": old_password,
        })
        if status == 422:
            assert "72 个 UTF-8 字节" in response.json()["detail"]
            assert old_login.status_code == 200, old_login.text
            assert acct_client.get("/api/v1/auth/me", headers=_headers(token)).status_code == 200
        else:
            assert old_login.status_code == 401, old_login.text
            login = acct_client.post("/api/v1/auth/login", json={
                "username": username, "password": new_password,
            })
            assert login.status_code == 200, login.text
            assert acct_client.get("/api/v1/auth/me", headers=_headers(token)).status_code == 401

    def test_wrong_current_password_rejected(self, acct_client):
        """当前密码错误时拒绝(401)"""
        token = _register(acct_client, "pwd_wrong_cur", "OldPass123")
        resp = acct_client.post("/api/v1/auth/change-password", json={
            "current_password": "WrongCurrent1",
            "new_password": "NewPass456",
            "confirm_password": "NewPass456",
        }, headers=_headers(token))
        assert resp.status_code == 401
        assert "当前密码错误" in resp.json()["detail"]

    def test_same_password_rejected(self, acct_client):
        """新旧密码相同时拒绝"""
        token = _register(acct_client, "pwd_same", "SamePass123")
        resp = acct_client.post("/api/v1/auth/change-password", json={
            "current_password": "SamePass123",
            "new_password": "SamePass123",
            "confirm_password": "SamePass123",
        }, headers=_headers(token))
        assert resp.status_code == 422
        assert "相同" in resp.json()["detail"]

    def test_confirm_mismatch_rejected(self, acct_client):
        """确认密码不一致被拒绝"""
        token = _register(acct_client, "pwd_mismatch", "OldPass123")
        resp = acct_client.post("/api/v1/auth/change-password", json={
            "current_password": "OldPass123",
            "new_password": "NewPass456",
            "confirm_password": "Different789",
        }, headers=_headers(token))
        assert resp.status_code == 422
        assert "不一致" in resp.json()["detail"]

    def test_weak_new_password_rejected(self, acct_client):
        """密码不合规(无字母/无数字/太短)被拒绝"""
        token = _register(acct_client, "pwd_weak", "OldPass123")
        # 无字母
        resp = acct_client.post("/api/v1/auth/change-password", json={
            "current_password": "OldPass123",
            "new_password": "12345678",
            "confirm_password": "12345678",
        }, headers=_headers(token))
        assert resp.status_code == 422
        # 无数字
        resp = acct_client.post("/api/v1/auth/change-password", json={
            "current_password": "OldPass123",
            "new_password": "OnlyLetters",
            "confirm_password": "OnlyLetters",
        }, headers=_headers(token))
        assert resp.status_code == 422
        # 太短
        resp = acct_client.post("/api/v1/auth/change-password", json={
            "current_password": "OldPass123",
            "new_password": "Ab1",
            "confirm_password": "Ab1",
        }, headers=_headers(token))
        assert resp.status_code == 422

    def test_change_password_success_old_cant_login(self, acct_client):
        """修改后旧密码无法登录，新密码可以登录"""
        token = _register(acct_client, "pwd_ok", "OldPass123")
        resp = acct_client.post("/api/v1/auth/change-password", json={
            "current_password": "OldPass123",
            "new_password": "NewPass456",
            "confirm_password": "NewPass456",
        }, headers=_headers(token))
        assert resp.status_code == 200, resp.text
        # 旧密码登录失败
        resp_old = acct_client.post("/api/v1/auth/login", json={
            "username": "pwd_ok", "password": "OldPass123",
        })
        assert resp_old.status_code == 401
        # 新密码登录成功
        resp_new = acct_client.post("/api/v1/auth/login", json={
            "username": "pwd_ok", "password": "NewPass456",
        })
        assert resp_new.status_code == 200

    def test_old_token_invalid_after_password_change(self, acct_client):
        """修改后所有旧 Token 失效(用旧 token 访问 me 返回 401)"""
        token = _register(acct_client, "pwd_token", "OldPass123")
        acct_client.post("/api/v1/auth/change-password", json={
            "current_password": "OldPass123",
            "new_password": "NewPass456",
            "confirm_password": "NewPass456",
        }, headers=_headers(token))
        # 旧 token 访问 me → 401
        resp = acct_client.get("/api/v1/auth/me", headers=_headers(token))
        assert resp.status_code == 401
        assert "失效" in resp.json()["detail"] or "过期" in resp.json()["detail"]

    def test_other_account_token_still_valid_after_password_change(self, acct_client):
        """其他账号 Token 仍有效"""
        token_a = _register(acct_client, "pwd_a", "PassA1234")
        token_b = _register(acct_client, "pwd_b", "PassB1234")
        # A 改密码
        acct_client.post("/api/v1/auth/change-password", json={
            "current_password": "PassA1234",
            "new_password": "PassA5678",
            "confirm_password": "PassA5678",
        }, headers=_headers(token_a))
        # B 的 token 仍可用
        resp = acct_client.get("/api/v1/auth/me", headers=_headers(token_b))
        assert resp.status_code == 200
        assert resp.json()["data"]["username"] == "pwd_b"

    def test_change_password_no_token_401(self, acct_client):
        """未登录修改密码被拒绝"""
        resp = acct_client.post("/api/v1/auth/change-password", json={
            "current_password": "x",
            "new_password": "NewPass456",
            "confirm_password": "NewPass456",
        })
        assert resp.status_code == 401

    def test_change_password_rejects_extra_fields(self, acct_client):
        """change-password 拒绝额外字段"""
        token = _register(acct_client, "pwd_extra", "OldPass123")
        resp = acct_client.post("/api/v1/auth/change-password", json={
            "current_password": "OldPass123",
            "new_password": "NewPass456",
            "confirm_password": "NewPass456",
            "account_id": 999,
        }, headers=_headers(token))
        assert resp.status_code == 422


# ============================================================
#  退出登录
# ============================================================

class TestLogout:
    def test_old_token_invalid_after_logout(self, acct_client):
        """退出后使用旧 Token 调用受保护接口被拒绝(401)"""
        token = _register(acct_client, "logout_basic")
        resp = acct_client.post("/api/v1/auth/logout", headers=_headers(token))
        assert resp.status_code == 200, resp.text
        # 旧 token 访问受保护接口 → 401
        resp2 = acct_client.get("/api/v1/auth/me", headers=_headers(token))
        assert resp2.status_code == 401
        # 访问 members 也 401
        resp3 = acct_client.get("/api/v1/members", headers=_headers(token))
        assert resp3.status_code == 401

    def test_logout_does_not_delete_members(self, acct_client):
        """退出不删除任何成员或健康数据"""
        token = _register(acct_client, "logout_data")
        acct_client.post("/api/v1/auth/consent", headers=_headers(token))
        # 创建一个额外成员
        resp = acct_client.post("/api/v1/members",
                                json={"name": "家人A"},
                                headers=_headers(token))
        assert resp.status_code == 200
        # 退出
        acct_client.post("/api/v1/auth/logout", headers=_headers(token))
        # 重新登录
        new_token = acct_client.post("/api/v1/auth/login", json={
            "username": "logout_data", "password": "Pass1234",
        }).json()["data"]["token"]
        # 成员仍在
        members = acct_client.get("/api/v1/members",
                                  headers=_headers(new_token)).json()["data"]
        names = [m["name"] for m in members]
        assert "家人A" in names

    def test_other_account_token_still_valid_after_logout(self, acct_client):
        """其他账号的 Token 不受影响"""
        token_a = _register(acct_client, "logout_a")
        token_b = _register(acct_client, "logout_b")
        # A 退出
        acct_client.post("/api/v1/auth/logout", headers=_headers(token_a))
        # B 的 token 仍可用
        resp = acct_client.get("/api/v1/auth/me", headers=_headers(token_b))
        assert resp.status_code == 200
        assert resp.json()["data"]["username"] == "logout_b"

    def test_logout_no_token_401(self, acct_client):
        """未登录退出被拒绝"""
        resp = acct_client.post("/api/v1/auth/logout")
        assert resp.status_code == 401


# ============================================================
#  权限与隔离
# ============================================================

class TestPermissionAndIsolation:
    def test_registered_account_role_is_user(self, acct_client):
        """注册账号仍是普通用户(role=user)"""
        token = _register(acct_client, "perm_role")
        resp = acct_client.get("/api/v1/auth/me", headers=_headers(token))
        assert resp.json()["data"]["role"] == "user"

    def test_account_data_isolation(self, acct_client):
        """不同账号的数据隔离有效"""
        token_a = _register(acct_client, "perm_iso_a")
        token_b = _register(acct_client, "perm_iso_b")
        # A 设置昵称
        acct_client.patch("/api/v1/auth/me",
                          json={"nickname": "A的昵称"},
                          headers=_headers(token_a))
        # B 看自己的 me，不应看到 A 的昵称
        resp_b = acct_client.get("/api/v1/auth/me", headers=_headers(token_b))
        assert resp_b.json()["data"]["nickname"] != "A的昵称"
        # A 看自己的 me，昵称正确
        resp_a = acct_client.get("/api/v1/auth/me", headers=_headers(token_a))
        assert resp_a.json()["data"]["nickname"] == "A的昵称"

    def test_patch_cannot_modify_other_account(self, acct_client):
        """无法通过 PATCH 修改他人账号(account_id 从 token 获取)"""
        token_a = _register(acct_client, "perm_patch_a")
        token_b = _register(acct_client, "perm_patch_b")
        # B 尝试传 account_id 修改 A —— 应被 extra=forbid 拒绝
        resp = acct_client.patch("/api/v1/auth/me",
                                 json={"nickname": "被劫持", "account_id": 1},
                                 headers=_headers(token_b))
        assert resp.status_code == 422
        # A 的昵称不变
        resp_a = acct_client.get("/api/v1/auth/me", headers=_headers(token_a))
        assert resp_a.json()["data"]["nickname"] != "被劫持"

    def test_change_password_cannot_target_other_account(self, acct_client):
        """修改密码只能改自己的（account_id 从 token 获取）"""
        token_a = _register(acct_client, "perm_pw_a", "PassA1234")
        token_b = _register(acct_client, "perm_pw_b", "PassB1234")
        # B 改密码（即使想改 A 的也做不到，因为 account_id 来自 token）
        resp = acct_client.post("/api/v1/auth/change-password", json={
            "current_password": "PassB1234",
            "new_password": "PassB5678",
            "confirm_password": "PassB5678",
            "account_id": 1,  # 应被忽略或拒绝
        }, headers=_headers(token_b))
        # extra=forbid 直接拒绝
        assert resp.status_code == 422
        # A 的密码不变
        resp_a_login = acct_client.post("/api/v1/auth/login", json={
            "username": "perm_pw_a", "password": "PassA1234",
        })
        assert resp_a_login.status_code == 200


# ============================================================
#  数据库层单元测试
# ============================================================

class TestDatabaseLayer:
    def test_get_account_profile_excludes_password_hash(self, acct_client):
        """get_account_profile 不返回 password_hash"""
        _register(acct_client, "db_profile")
        account = db.get_account_by_username("db_profile")
        profile = db.get_account_profile(account["id"])
        assert "password_hash" not in profile
        assert "token_version" not in profile
        assert profile["username"] == "db_profile"

    def test_update_account_nickname_returns_bool(self, acct_client):
        """update_account_nickname 返回 bool"""
        _register(acct_client, "db_nick")
        account = db.get_account_by_username("db_nick")
        assert db.update_account_nickname(account["id"], "新昵称") is True
        # 不存在的账号返回 False
        assert db.update_account_nickname(99999, "x") is False

    def test_update_account_password_increments_token_version(self, acct_client):
        """update_account_password 同时 token_version + 1"""
        _register(acct_client, "db_pwd")
        account = db.get_account_by_username("db_pwd")
        ver_before = db.get_token_version(account["id"])
        new_hash = auth.hash_password("NewPass123")
        ok = db.update_account_password(account["id"], new_hash)
        assert ok is True
        ver_after = db.get_token_version(account["id"])
        assert ver_after == ver_before + 1

    def test_increment_token_version_returns_new_version(self, acct_client):
        """increment_token_version 返回新版本号"""
        _register(acct_client, "db_inc")
        account = db.get_account_by_username("db_inc")
        ver_before = db.get_token_version(account["id"])
        new_ver = db.increment_token_version(account["id"])
        assert new_ver == ver_before + 1
        # 不存在的账号返回 None
        assert db.increment_token_version(99999) is None

    def test_get_token_version_default_zero(self, acct_client):
        """get_token_version 不存在的账号返回 0"""
        assert db.get_token_version(99999) == 0

    def test_empty_nickname_stored_as_none(self, acct_client):
        """空字符串昵称存为 None"""
        _register(acct_client, "db_empty")
        account = db.get_account_by_username("db_empty")
        db.update_account_nickname(account["id"], "")
        profile = db.get_account_profile(account["id"])
        assert profile["nickname"] is None
