# -*- coding: utf-8 -*-
"""
用户注册功能专项测试（任务 ID 25）

覆盖：
  1.  合法账号注册成功
  2.  新账号可以登录
  3.  密码保存为哈希（不是明文）
  4.  重复用户名被拒绝（409）
  5.  不合法用户名（太短/太长/特殊字符）被拒绝
  6.  弱密码（无数字/无字母/太短）被拒绝
  7.  密码不一致被拒绝
  8.  传入 role=admin 等额外字段被拒绝
  9.  新账号角色为 user
  10. 新账号有默认成员
  11. 不同账号数据隔离
  12. 注册不自动记录同意
  13. 原有管理员登录不受影响
  14. 超长输入被拒绝

运行:
    set KMP_DUPLICATE_LIB_OK=TRUE
    python -m pytest api/tests/test_register.py -v --tb=short
"""
import hashlib

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from api.config import Settings, settings
from api.main import app
from api.services import auth, database as db
from api.services.db import connection


def _headers(token: str) -> dict:
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture
def register_client(tmp_path, monkeypatch):
    """独立 app + 临时数据库 + 显式启用同意校验。

    每个测试函数获得全新的临时数据库，避免相互污染。
    启动时通过 lifespan 自动创建 bootstrap admin 账号。
    """
    root = tmp_path / "register_data"
    monkeypatch.setattr(settings, "data_root", root)
    monkeypatch.setattr(settings, "db_path", root / "test.db")
    monkeypatch.setattr(settings, "secret_key", "register-test-secret-" * 3)
    monkeypatch.setattr(settings, "auth_enabled", True)
    monkeypatch.setattr(settings, "registration_invite_hash", "")
    # 显式启用同意校验，用于测试"注册不自动记录同意"
    monkeypatch.setattr(settings, "require_user_consent", True)
    monkeypatch.setattr(connection, "DB_PATH", settings.db_path)
    monkeypatch.setattr(connection, "_schema_ready", False)
    db.init_db()

    with TestClient(app) as client:
        yield client


# ============================================================
#  1-3. 注册成功 + 登录 + 密码哈希
# ============================================================

class TestRegisterSuccess:
    def test_register_valid_account(self, register_client):
        """1. 合法账号注册成功"""
        resp = register_client.post("/api/v1/auth/register", json={
            "username": "alice123",
            "password": "AlicePass456",
            "confirm_password": "AlicePass456",
        })
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body["code"] == 0
        assert body["message"] == "注册成功"
        assert body["data"]["username"] == "alice123"
        # 不应返回密码或哈希
        assert "password" not in body["data"]
        assert "password_hash" not in body["data"]
        assert "token" not in body["data"]

    def test_new_account_can_login(self, register_client):
        """2. 新账号可以登录"""
        register_client.post("/api/v1/auth/register", json={
            "username": "bob_001",
            "password": "BobPass789",
            "confirm_password": "BobPass789",
        })
        resp = register_client.post("/api/v1/auth/login", json={
            "username": "bob_001",
            "password": "BobPass789",
        })
        assert resp.status_code == 200, resp.text
        data = resp.json()["data"]
        assert data["token"]
        assert data["username"] == "bob_001"
        assert data["role"] == "user"

    def test_password_stored_as_hash(self, register_client):
        """3. 密码保存为哈希（不是明文）"""
        register_client.post("/api/v1/auth/register", json={
            "username": "carol_q",
            "password": "CarolPass321",
            "confirm_password": "CarolPass321",
        })
        account = db.get_account_by_username("carol_q")
        assert account is not None
        # 哈希不应等于明文
        assert account["password_hash"] != "CarolPass321"
        # bcrypt 哈希以 $2 开头
        assert account["password_hash"].startswith("$2")
        # verify_password 可以验证
        assert auth.verify_password("CarolPass321", account["password_hash"])
        assert not auth.verify_password("wrong", account["password_hash"])


# ============================================================
#  4. 重复用户名被拒绝
# ============================================================

class TestDuplicateUsername:
    def test_duplicate_username_returns_409(self, register_client):
        """4. 重复用户名被拒绝（409）"""
        payload = {
            "username": "dup_user",
            "password": "DupPass123",
            "confirm_password": "DupPass123",
        }
        resp1 = register_client.post("/api/v1/auth/register", json=payload)
        assert resp1.status_code == 200

        resp2 = register_client.post("/api/v1/auth/register", json=payload)
        assert resp2.status_code == 409
        assert "已被占用" in resp2.json()["detail"]

    def test_duplicate_username_case_sensitive(self, register_client):
        """用户名大小写敏感（Alice 与 alice 是不同账号）"""
        register_client.post("/api/v1/auth/register", json={
            "username": "Alice99",
            "password": "Pass1234",
            "confirm_password": "Pass1234",
        })
        # 不同大小写应可注册（DB 默认大小写敏感）
        resp = register_client.post("/api/v1/auth/register", json={
            "username": "alice99",
            "password": "Pass1234",
            "confirm_password": "Pass1234",
        })
        assert resp.status_code == 200, resp.text


# ============================================================
#  5. 不合法用户名被拒绝
# ============================================================

class TestInvalidUsername:
    def test_username_too_short(self, register_client):
        """5a. 用户名太短（<3）被拒绝"""
        resp = register_client.post("/api/v1/auth/register", json={
            "username": "ab",
            "password": "Pass1234",
            "confirm_password": "Pass1234",
        })
        assert resp.status_code == 422

    def test_username_too_long(self, register_client):
        """5b. 用户名太长（>32）被拒绝"""
        resp = register_client.post("/api/v1/auth/register", json={
            "username": "a" * 33,
            "password": "Pass1234",
            "confirm_password": "Pass1234",
        })
        assert resp.status_code == 422

    def test_username_special_chars(self, register_client):
        """5c. 用户名含特殊字符被拒绝"""
        for bad in ["user@name", "user-name", "user.name", "用户名", "user name", "user#"]:
            resp = register_client.post("/api/v1/auth/register", json={
                "username": bad,
                "password": "Pass1234",
                "confirm_password": "Pass1234",
            })
            assert resp.status_code == 422, f"应拒绝用户名: {bad}"

    def test_username_with_spaces_stripped(self, register_client):
        """用户名首尾空格被 strip，'  alice  ' 视作 'alice'"""
        resp = register_client.post("/api/v1/auth/register", json={
            "username": "  alice_sp  ",
            "password": "Pass1234",
            "confirm_password": "Pass1234",
        })
        assert resp.status_code == 200
        assert resp.json()["data"]["username"] == "alice_sp"


# ============================================================
#  6. 弱密码被拒绝
# ============================================================

class TestWeakPassword:
    def test_password_no_digit(self, register_client):
        """6a. 密码无数字被拒绝"""
        resp = register_client.post("/api/v1/auth/register", json={
            "username": "nodigit1",
            "password": "OnlyLetters",
            "confirm_password": "OnlyLetters",
        })
        assert resp.status_code == 422

    def test_password_no_letter(self, register_client):
        """6b. 密码无字母被拒绝"""
        resp = register_client.post("/api/v1/auth/register", json={
            "username": "noletter1",
            "password": "12345678",
            "confirm_password": "12345678",
        })
        assert resp.status_code == 422

    def test_password_too_short(self, register_client):
        """6c. 密码太短（<8）被拒绝"""
        resp = register_client.post("/api/v1/auth/register", json={
            "username": "shortpwd1",
            "password": "Ab1",
            "confirm_password": "Ab1",
        })
        assert resp.status_code == 422


# ============================================================
#  7. 密码不一致被拒绝
# ============================================================

class TestPasswordMismatch:
    def test_confirm_password_mismatch(self, register_client):
        """7. 密码不一致被拒绝"""
        resp = register_client.post("/api/v1/auth/register", json={
            "username": "mismatch1",
            "password": "Pass1234",
            "confirm_password": "Pass5678",
        })
        assert resp.status_code == 422
        assert "不一致" in resp.json()["detail"]


# ============================================================
#  8. 额外字段被拒绝（Pydantic extra=forbid）
# ============================================================

class TestExtraFieldRejected:
    def test_role_admin_rejected(self, register_client):
        """8a. 传入 role=admin 被拒绝"""
        resp = register_client.post("/api/v1/auth/register", json={
            "username": "attacker1",
            "password": "Pass1234",
            "confirm_password": "Pass1234",
            "role": "admin",
        })
        assert resp.status_code == 422

    def test_is_admin_rejected(self, register_client):
        """8b. 传入 is_admin=true 被拒绝"""
        resp = register_client.post("/api/v1/auth/register", json={
            "username": "attacker2",
            "password": "Pass1234",
            "confirm_password": "Pass1234",
            "is_admin": True,
        })
        assert resp.status_code == 422

    def test_account_id_rejected(self, register_client):
        """8c. 传入 account_id 被拒绝"""
        resp = register_client.post("/api/v1/auth/register", json={
            "username": "attacker3",
            "password": "Pass1234",
            "confirm_password": "Pass1234",
            "account_id": 1,
        })
        assert resp.status_code == 422


# ============================================================
#  9. 新账号角色为 user
# ============================================================

class TestNewAccountRole:
    def test_new_account_role_is_user(self, register_client):
        """9. 新账号角色为 user"""
        register_client.post("/api/v1/auth/register", json={
            "username": "role_check",
            "password": "Pass1234",
            "confirm_password": "Pass1234",
        })
        account = db.get_account_by_username("role_check")
        assert account["role"] == "user"

        # 即使客户端尝试传 role=admin，账号角色仍是 user（且请求被拒绝）
        register_client.post("/api/v1/auth/register", json={
            "username": "role_check2",
            "password": "Pass1234",
            "confirm_password": "Pass1234",
            "role": "admin",
        })
        # 上面请求被 422 拒绝，账号不应存在
        assert db.get_account_by_username("role_check2") is None


# ============================================================
#  10. 新账号有默认成员
# ============================================================

class TestDefaultMember:
    def test_new_account_has_default_member(self, register_client):
        """10. 新账号有默认成员"""
        resp = register_client.post("/api/v1/auth/register", json={
            "username": "member_check",
            "password": "Pass1234",
            "confirm_password": "Pass1234",
        })
        assert resp.status_code == 200
        account = db.get_account_by_username("member_check")

        # 登录拿 token
        login_resp = register_client.post("/api/v1/auth/login", json={
            "username": "member_check",
            "password": "Pass1234",
        })
        token = login_resp.json()["data"]["token"]

        # 同意（避免同意校验拦截）
        register_client.post("/api/v1/auth/consent", headers=_headers(token))

        # 查询成员列表
        members_resp = register_client.get(
            "/api/v1/members", headers=_headers(token)
        )
        assert members_resp.status_code == 200
        members = members_resp.json()["data"]
        assert len(members) >= 1
        # 默认成员 name="我", nickname="默认成员"
        default = members[0]
        assert default["name"] == "我"
        assert default["nickname"] == "默认成员"
        assert default["account_id"] == account["id"]


# ============================================================
#  11. 不同账号数据隔离
# ============================================================

class TestAccountIsolation:
    def test_members_isolated_between_accounts(self, register_client):
        """11. 不同账号数据隔离：A 看不到 B 的成员"""
        # 注册 A、B 两个账号
        register_client.post("/api/v1/auth/register", json={
            "username": "iso_a",
            "password": "Pass1234",
            "confirm_password": "Pass1234",
        })
        register_client.post("/api/v1/auth/register", json={
            "username": "iso_b",
            "password": "Pass1234",
            "confirm_password": "Pass1234",
        })

        # A 登录 + 同意 + 创建额外成员
        token_a = register_client.post("/api/v1/auth/login", json={
            "username": "iso_a", "password": "Pass1234",
        }).json()["data"]["token"]
        register_client.post("/api/v1/auth/consent", headers=_headers(token_a))
        resp_add = register_client.post(
            "/api/v1/members",
            json={"name": "A 的家人"},
            headers=_headers(token_a),
        )
        assert resp_add.status_code == 200

        # B 登录 + 同意 + 查看成员
        token_b = register_client.post("/api/v1/auth/login", json={
            "username": "iso_b", "password": "Pass1234",
        }).json()["data"]["token"]
        register_client.post("/api/v1/auth/consent", headers=_headers(token_b))
        members_b = register_client.get(
            "/api/v1/members", headers=_headers(token_b)
        ).json()["data"]

        # B 只能看到自己的默认成员，看不到 A 的 "A 的家人"
        assert all(m["name"] != "A 的家人" for m in members_b)
        # B 应有自己的默认成员
        assert any(m["name"] == "我" for m in members_b)


# ============================================================
#  12. 注册不自动记录同意
# ============================================================

class TestNoAutoConsent:
    def test_register_does_not_record_consent(self, register_client):
        """12. 注册不自动记录同意"""
        register_client.post("/api/v1/auth/register", json={
            "username": "no_consent",
            "password": "Pass1234",
            "confirm_password": "Pass1234",
        })
        account = db.get_account_by_username("no_consent")
        # consent_at 应为 None
        assert account["consent_at"] is None
        assert account["consent_version"] is None

        # 通过 API 查询同意状态
        token = register_client.post("/api/v1/auth/login", json={
            "username": "no_consent", "password": "Pass1234",
        }).json()["data"]["token"]
        status_resp = register_client.get(
            "/api/v1/auth/consent/status", headers=_headers(token)
        )
        assert status_resp.status_code == 200
        data = status_resp.json()["data"]
        assert data["has_consent"] is False
        assert data["version"] is None

    def test_new_account_cannot_upload_until_consent(self, register_client):
        """新账号未同意时上传被拒（403）"""
        import io
        from PIL import Image

        register_client.post("/api/v1/auth/register", json={
            "username": "no_consent2",
            "password": "Pass1234",
            "confirm_password": "Pass1234",
        })
        token = register_client.post("/api/v1/auth/login", json={
            "username": "no_consent2", "password": "Pass1234",
        }).json()["data"]["token"]

        buf = io.BytesIO()
        Image.new("RGB", (64, 64), (200, 100, 100)).save(buf, format="JPEG")
        resp = register_client.post(
            "/api/v1/tongue/upload",
            files={"file": ("t.jpg", buf.getvalue(), "image/jpeg")},
            headers=_headers(token),
        )
        assert resp.status_code == 403
        assert resp.json()["data"]["consent_required"] is True


# ============================================================
#  13. 原有管理员登录不受影响
# ============================================================

class TestAdminUnaffected:
    def test_admin_login_still_works(self, register_client):
        """13. 原有管理员登录不受影响"""
        # bootstrap admin 账号由 lifespan 创建
        resp = register_client.post("/api/v1/auth/login", json={
            "username": "admin",
            "password": "testpass123",
        })
        assert resp.status_code == 200
        data = resp.json()["data"]
        assert data["username"] == "admin"
        assert data["role"] == "admin"

    def test_admin_role_not_changed_by_register(self, register_client):
        """注册流程不影响 admin 账号角色"""
        register_client.post("/api/v1/auth/register", json={
            "username": "before_admin_check",
            "password": "Pass1234",
            "confirm_password": "Pass1234",
        })
        admin = db.get_account_by_username("admin")
        assert admin["role"] == "admin"


# ============================================================
#  14. 超长输入被拒绝
# ============================================================

class TestOverlongInput:
    def test_username_too_long_rejected(self, register_client):
        """14a. 超长用户名被拒绝"""
        resp = register_client.post("/api/v1/auth/register", json={
            "username": "a" * 100,
            "password": "Pass1234",
            "confirm_password": "Pass1234",
        })
        assert resp.status_code == 422

    def test_password_too_long_rejected(self, register_client):
        """14b. 超长密码被拒绝"""
        resp = register_client.post("/api/v1/auth/register", json={
            "username": "longpwd_user",
            "password": "A1" + "a" * 200,
            "confirm_password": "A1" + "a" * 200,
        })
        assert resp.status_code == 422

    @pytest.mark.parametrize("password, expected_bytes, status", [
        pytest.param("A1" + "a" * 70, 72, 200, id="ascii-72"),
        pytest.param("A1" + "a" * 71, 73, 422, id="ascii-73"),
        pytest.param("A1" + "界" * 23 + "a", 72, 200, id="utf8-72"),
        pytest.param("A1" + "界" * 23 + "aa", 73, 422, id="utf8-73"),
    ])
    def test_registration_password_byte_boundary(self, register_client, password, expected_bytes, status):
        """上限是 UTF-8 字节，拒绝时不能创建账号，允许时可以原样登录。"""
        assert len(password.encode("utf-8")) == expected_bytes
        response = register_client.post("/api/v1/auth/register", json={
            "username": "password_boundary",
            "password": password,
            "confirm_password": password,
        })
        assert response.status_code == status, response.text
        if status == 422:
            assert "72 个 UTF-8 字节" in response.json()["detail"]
            assert db.get_account_by_username("password_boundary") is None
        else:
            login = register_client.post("/api/v1/auth/login", json={
                "username": "password_boundary", "password": password,
            })
            assert login.status_code == 200, login.text


# ============================================================
#  补充：注册接口不需要 Token
# ============================================================

class TestNoTokenRequired:
    def test_register_works_without_token(self, register_client):
        """注册接口不需要 Token（未登录即可调用）"""
        resp = register_client.post("/api/v1/auth/register", json={
            "username": "no_token_user",
            "password": "Pass1234",
            "confirm_password": "Pass1234",
        })
        assert resp.status_code == 200


# ============================================================
#  补充：注册成功后不返回 token（需显式登录）
# ============================================================

class TestNoAutoLogin:
    def test_register_does_not_return_token(self, register_client):
        """注册成功后不返回 token，需用户显式登录"""
        resp = register_client.post("/api/v1/auth/register", json={
            "username": "no_autologin",
            "password": "Pass1234",
            "confirm_password": "Pass1234",
        })
        assert resp.status_code == 200
        data = resp.json()["data"]
        assert "token" not in data
        assert "account_id" not in data
        assert "role" not in data


class TestRegistrationInvites:
    invite = "test-invite-for-isolated-tests"
    invite_hash = hashlib.sha256(invite.encode("utf-8")).hexdigest()

    @pytest.mark.parametrize("invite_code", [None, "", "   ", "wrong-invite"])
    def test_missing_or_wrong_invite_is_rejected_before_work(self, register_client, monkeypatch, invite_code):
        from api.services.db import accounts

        monkeypatch.setattr(settings, "registration_invite_hash", self.invite_hash)
        monkeypatch.setattr(auth, "hash_password", lambda _: pytest.fail("invalid invite must not run bcrypt"))
        monkeypatch.setattr(accounts, "create_account_with_default_member",
                            lambda *_: pytest.fail("invalid invite must not start an account transaction"))
        before = db.count_accounts()
        payload = {"username": "invited_friend", "password": "Pass1234", "confirm_password": "Pass1234"}
        if invite_code is not None:
            payload["invite_code"] = invite_code
        response = register_client.post("/api/v1/auth/register", json=payload)
        assert response.status_code == 403
        assert response.json()["detail"] == "邀请码缺失或无效，请向邀请人获取正确的邀请码后再注册"
        assert self.invite_hash not in response.text
        assert self.invite not in response.text
        assert "wrong-invite" not in response.text
        assert db.count_accounts() == before

    def test_correct_invite_creates_ordinary_account_and_login_works(self, register_client, monkeypatch):
        monkeypatch.setattr(settings, "registration_invite_hash", self.invite_hash)
        response = register_client.post("/api/v1/auth/register", json={
            "username": "invited_friend", "password": "Pass1234", "confirm_password": "Pass1234",
            "invite_code": "  " + self.invite + "\n",
        })
        assert response.status_code == 200
        assert self.invite not in response.text and self.invite_hash not in response.text
        account = db.get_account_by_username("invited_friend")
        assert account["role"] == "user"
        assert account["consent_at"] is None and account["consent_version"] is None
        members = db.get_members(account_id=account["id"])
        assert len(members) == 1 and members[0]["name"] == "我"
        assert members[0]["account_id"] == account["id"]
        login = register_client.post("/api/v1/auth/login", json={"username": "invited_friend", "password": "Pass1234"})
        assert login.status_code == 200
        assert login.json()["data"]["role"] == "user" and login.json()["data"]["token"]

    @pytest.mark.parametrize("invite_required", [False, True])
    def test_public_policy_returns_only_invite_requirement(self, register_client, monkeypatch, invite_required):
        monkeypatch.setattr(settings, "registration_invite_hash", self.invite_hash if invite_required else "")
        response = register_client.get("/api/v1/auth/registration-policy")
        assert response.status_code == 200
        assert response.json() == {"code": 0, "message": "ok", "data": {"invite_required": invite_required}}
        assert self.invite not in response.text and self.invite_hash not in response.text

    def test_empty_hash_keeps_existing_registration_compatible(self, register_client):
        assert settings.registration_invite_hash == ""
        response = register_client.post("/api/v1/auth/register", json={
            "username": "local_friend", "password": "Pass1234", "confirm_password": "Pass1234",
        })
        assert response.status_code == 200

    def test_config_normalizes_valid_uppercase_hash(self):
        configured = Settings(_env_file=None, registration_invite_hash=self.invite_hash.upper())
        assert configured.registration_invite_hash == self.invite_hash

    @pytest.mark.parametrize("bad_hash", [" ", "not-a-hash", "a" * 63, "a" * 65, "g" * 64])
    def test_invalid_nonempty_hash_fails_configuration(self, bad_hash):
        with pytest.raises(ValidationError):
            Settings(_env_file=None, registration_invite_hash=bad_hash)
