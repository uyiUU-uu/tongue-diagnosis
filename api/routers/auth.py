# -*- coding: utf-8 -*-
"""
鉴权路由

POST /api/v1/auth/login   登录（用户名+密码 → JWT），限速 5 次/分钟
POST /api/v1/auth/register 注册新用户（用户名+密码+确认密码），限速 3 次/分钟
GET  /api/v1/auth/registration-policy 查询是否需要注册邀请码
GET  /api/v1/auth/me      当前登录账号信息
PATCH /api/v1/auth/me     更新当前账号昵称
POST /api/v1/auth/change-password 修改当前账号密码，限速 3 次/分钟
POST /api/v1/auth/logout  退出登录（使当前账号所有 token 失效）
POST /api/v1/auth/consent 记录用户同意数据处理（支持 version 参数）
GET  /api/v1/auth/consent/status  查询当前用户同意状态
"""
import hashlib
import hmac
import re

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field

from api.config import settings
from api.rate_limit import limiter
from api.services import auth, database

router = APIRouter(prefix="/api/v1/auth", tags=["auth"])


class LoginBody(BaseModel):
    username: str
    password: str


class RegisterBody(BaseModel):
    """注册请求体。

    安全约束：
    - extra="forbid" 拒绝客户端传入 role / is_admin / account_id 等敏感字段，
      避免越权注册管理员账号。
    - username / password 长度在 Field 层校验，路由层额外限制密码不超过 72 个 UTF-8 字节。
    """
    model_config = {"extra": "forbid"}

    username: str = Field(min_length=3, max_length=32)
    password: str = Field(min_length=8, max_length=128)
    confirm_password: str
    invite_code: str = Field(default="", max_length=128)


class UpdateMeBody(BaseModel):
    """更新当前账号信息请求体。

    安全约束：
    - extra="forbid" 拒绝客户端传入 role / account_id / password 等敏感字段，
      避免越权修改。
    - nickname 允许 None（清空昵称，前端显示用户名）；strip 后最长 32 字符。
    """
    model_config = {"extra": "forbid"}

    nickname: str | None = Field(default=None, max_length=32)


class ChangePasswordBody(BaseModel):
    """修改密码请求体。

    安全约束：
    - extra="forbid" 拒绝额外字段
    - 密码长度 8-128 在 Field 层校验，路由层额外限制不超过 72 个 UTF-8 字节
    """
    model_config = {"extra": "forbid"}

    current_password: str
    new_password: str = Field(min_length=8, max_length=128)
    confirm_password: str


class ConsentBody(BaseModel):
    """同意数据处理请求体。

    version 用于支持条款版本演进：当隐私政策更新时，
    前端传入新版本号，后端记录该版本，便于后续审计与合规追溯。
    """
    version: str = Field(default="1.0", description="同意的条款版本号")


# 用户名规则：3-32 字符，只允许字母、数字、下划线
_USERNAME_RE = re.compile(r"^[A-Za-z0-9_]+$")


def _validate_password_bytes(password: str) -> None:
    """bcrypt 的上限按 UTF-8 字节计算，不能靠字符数校验或静默截断。"""
    if len(password.encode("utf-8")) > 72:
        raise HTTPException(422, "密码不能超过 72 个 UTF-8 字节（英文字母、数字各占 1 字节，中文通常占 3 字节）")


@router.post("/login")
@limiter.limit("5/minute")
async def login(request: Request, body: LoginBody):
    account = database.get_account_by_username(body.username)
    # 用户名不存在与密码错误返回同一提示，避免枚举用户名
    if not account or not auth.verify_password(body.password, account["password_hash"]):
        raise HTTPException(401, "用户名或密码错误")
    # 将账号角色写入 token payload；旧账号无 role 列时默认 "user"
    role = account.get("role", "user")
    # 携带 token_version：修改密码 / 退出登录后旧 token 立即失效
    token_version = account.get("token_version", 0) or 0
    token = auth.create_token(
        account["id"], account["username"], role, token_version=token_version
    )
    return {
        "code": 0,
        "message": "ok",
        "data": {
            "token": token,
            "username": account["username"],
            "account_id": account["id"],
            "role": role,
        },
    }


@router.get("/registration-policy")
async def registration_policy():
    """公开注册规则，只返回是否需要邀请码，不泄露邀请码或其摘要。"""
    return {"code": 0, "message": "ok", "data": {"invite_required": bool(settings.registration_invite_hash)}}


@router.post("/register")
@limiter.limit("3/minute")
async def register(request: Request, body: RegisterBody):
    """用户自主注册。

    流程：
      1. 用户名 strip + 格式校验（3-32 字符，字母数字下划线）
      2. 密码强度校验（至少 8 字符、不超过 72 个 UTF-8 字节，含字母和数字）
      3. 确认密码一致
      4. 哈希密码（bcrypt）
      5. 事务创建账号（role 固定 user）+ 默认成员
      6. 不自动记录同意（consent_at 留空）
      7. 返回成功（不含密码/哈希）

    安全：
      - Pydantic extra=forbid 拒绝 role / is_admin 等额外字段
      - 利用 DB 唯一约束处理并发同名注册
      - 不返回 token，注册后需用户显式登录
      - 不打印/不存储明文密码
    """
    # 邀请码在密码哈希和账号事务之前校验；摘要配置不合法会在 Settings 初始化时拒绝启动。
    if settings.registration_invite_hash:
        invite = body.invite_code.strip()
        candidate_hash = hashlib.sha256(invite.encode("utf-8")).hexdigest()
        if not invite or not hmac.compare_digest(candidate_hash, settings.registration_invite_hash):
            raise HTTPException(403, "邀请码缺失或无效，请向邀请人获取正确的邀请码后再注册")

    # 1. 用户名规范化与格式校验
    username = body.username.strip()
    if not (3 <= len(username) <= 32):
        raise HTTPException(422, "用户名长度需为 3-32 个字符")
    if not _USERNAME_RE.match(username):
        raise HTTPException(422, "用户名只能包含字母、数字和下划线")

    # 2. 密码强度校验
    password = body.password
    if not re.search(r"[A-Za-z]", password) or not re.search(r"[0-9]", password):
        raise HTTPException(422, "密码需至少包含一个字母和一个数字")

    # 3. 确认密码一致
    if body.confirm_password != password:
        raise HTTPException(422, "两次输入的密码不一致")

    # 4. 哈希密码
    _validate_password_bytes(password)
    password_hash = auth.hash_password(password)

    # 5. 事务创建账号 + 默认成员
    from api.services.db.accounts import (
        create_account_with_default_member, UsernameAlreadyExists,
    )
    try:
        create_account_with_default_member(username, password_hash)
    except UsernameAlreadyExists:
        raise HTTPException(409, "用户名已被占用")

    # 6. 不自动记录同意；7. 返回成功（不含密码/哈希）
    return {
        "code": 0,
        "message": "注册成功",
        "data": {"username": username},
    }


@router.get("/me")
async def me(user: dict = Depends(auth.get_current_user)):
    """返回当前登录账号完整信息（不含 password_hash / token_version 等敏感字段）。

    操作对象由当前登录身份决定，不接受客户端传入 account_id。
    """
    from api.services.db.accounts import get_account_profile

    profile = get_account_profile(user["id"])
    if not profile:
        raise HTTPException(404, "账号不存在")
    return {"code": 0, "message": "ok", "data": profile}


@router.patch("/me")
async def update_me(
    body: UpdateMeBody,
    user: dict = Depends(auth.get_current_user),
):
    """更新当前账号昵称。

    - nickname strip 后最长 32 字符（Pydantic 已校验）
    - 空字符串 / None 将存为 None（前端显示用户名）
    - extra="forbid" 拒绝 role / account_id 等额外字段
    - 操作对象由当前登录身份决定，不接受客户端传入 account_id
    """
    from api.services.db.accounts import update_account_nickname, get_account_profile

    nickname = body.nickname.strip() if body.nickname else None
    if nickname and len(nickname) > 32:
        raise HTTPException(422, "昵称最长 32 个字符")

    ok = update_account_nickname(user["id"], nickname)
    if not ok:
        raise HTTPException(404, "账号不存在")
    profile = get_account_profile(user["id"])
    return {"code": 0, "message": "已保存", "data": profile}


@router.post("/change-password")
@limiter.limit("3/minute")
async def change_password(
    request: Request,
    body: ChangePasswordBody,
    user: dict = Depends(auth.get_current_user),
):
    """修改当前账号密码。

    流程：
      1. 验证当前密码正确
      2. 新密码不能与当前密码相同
      3. 复用注册端密码策略：8-128 字符且至少含一个字母和一个数字
      4. 确认密码一致
      5. 哈希新密码并更新（同时 token_version + 1，使所有旧 token 失效）

    安全：
      - 不打印 / 不记录明文密码
      - 操作对象由当前登录身份决定，不接受客户端传入 account_id
      - 限流 3 次/分钟，防暴力破解
    """
    from api.services.db.accounts import (
        get_account, update_account_password,
    )

    account = get_account(user["id"])
    if not account:
        raise HTTPException(404, "账号不存在")

    # 1. 验证当前密码
    if not auth.verify_password(body.current_password, account["password_hash"]):
        raise HTTPException(401, "当前密码错误")

    # 2. 新密码不能与当前密码相同
    if body.new_password == body.current_password:
        raise HTTPException(422, "新密码不能与当前密码相同")

    # 3. 密码强度校验（复用注册端策略）
    if not re.search(r"[A-Za-z]", body.new_password) or not re.search(r"[0-9]", body.new_password):
        raise HTTPException(422, "密码需至少包含一个字母和一个数字")

    # 4. 确认密码一致
    if body.confirm_password != body.new_password:
        raise HTTPException(422, "两次输入的密码不一致")

    # 5. 哈希新密码并更新（token_version + 1 使所有旧 token 失效）
    _validate_password_bytes(body.new_password)
    new_hash = auth.hash_password(body.new_password)
    update_account_password(user["id"], new_hash)

    return {"code": 0, "message": "密码已修改，请重新登录", "data": None}


@router.post("/logout")
async def logout(user: dict = Depends(auth.get_current_user)):
    """退出登录。

    后端调用 increment_token_version 使当前账号所有 token 立即失效；
    前端同时清除 localStorage 中的 token / username。
    """
    from api.services.db.accounts import increment_token_version

    increment_token_version(user["id"])
    return {"code": 0, "message": "已退出登录", "data": None}


@router.post("/consent")
async def record_user_consent(
    body: ConsentBody | None = None,
    user: dict = Depends(auth.get_current_user),
):
    """记录当前用户同意数据处理（隐私合规）。

    支持传入 version 字段记录所同意的条款版本；不传时默认 "1.0"，
    保持对旧前端（无 body）的向后兼容。
    """
    from api.services.db.accounts import record_consent, get_consent_info

    version = "1.0"
    if body is not None and body.version:
        version = body.version
    ok = record_consent(user["id"], version=version)
    if not ok:
        raise HTTPException(404, "账号不存在，无法记录同意")
    info = get_consent_info(user["id"])
    return {
        "code": 0,
        "message": "同意已记录",
        "data": {
            "version": info["version"],
            "consent_at": info["consent_at"],
        },
    }


@router.get("/consent/status")
async def get_consent_status(user: dict = Depends(auth.get_current_user)):
    """查询当前用户的同意状态。

    返回:
        - has_consent: bool  是否已同意
        - version: str | None  同意条款版本
        - consent_at: str | None  同意时间
        - require_user_consent: bool  系统是否启用同意校验
    """
    from api.services.db.accounts import get_consent_info

    info = get_consent_info(user["id"])
    return {
        "code": 0,
        "message": "ok",
        "data": {
            "has_consent": info["has_consent"],
            "version": info["version"],
            "consent_at": info["consent_at"],
            "require_user_consent": settings.require_user_consent,
        },
    }
