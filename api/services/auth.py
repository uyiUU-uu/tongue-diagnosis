# -*- coding: utf-8 -*-
"""
用户鉴权服务

- 密码哈希: bcrypt
- 令牌: JWT (HS256)，密钥来自 TONGUE_SECRET_KEY，
  未配置时自动生成并持久化到 data_root/.secret_key（重启不失效）
- FastAPI 依赖: get_current_user — 支持 Authorization: Bearer 头与 ?token= 查询参数
  （后者用于 <img> / WebSocket 等无法携带请求头的场景）
- 首次启动: ensure_bootstrap_account() 创建初始管理员账号，
  存量家庭成员数据自动归属该账号（members.account_id 默认 1）
"""
import logging
import secrets
from datetime import datetime, timedelta, timezone
from typing import Optional

import bcrypt
import jwt
from fastapi import Depends, HTTPException, Request

from api.config import settings
from api.services import database

logger = logging.getLogger(__name__)

_ALGO = "HS256"


# ============================================================
#  密码哈希
# ============================================================

def hash_password(password: str) -> str:
    return bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")


def verify_password(password: str, password_hash: str) -> bool:
    try:
        return bcrypt.checkpw(password.encode("utf-8"), password_hash.encode("utf-8"))
    except ValueError:
        return False


# ============================================================
#  JWT 签发 / 校验
# ============================================================

def _get_secret() -> str:
    """获取 JWT 密钥；未配置时生成随机密钥并落盘持久化"""
    if settings.secret_key:
        if len(settings.secret_key.encode("utf-8")) < 32:
            logger.error("[Auth] TONGUE_SECRET_KEY 不足 32 字节，已忽略（请配置更长的密钥）")
        else:
            return settings.secret_key
    secret_file = settings.data_root / ".secret_key"
    if secret_file.exists():
        return secret_file.read_text(encoding="utf-8").strip()
    secret_file.parent.mkdir(parents=True, exist_ok=True)
    secret = secrets.token_urlsafe(32)
    secret_file.write_text(secret, encoding="utf-8")
    logger.info(f"[Auth] 已生成随机 JWT 密钥并保存到 {secret_file}")
    return secret


def create_token(
    account_id: int,
    username: str,
    role: Optional[str] = None,
    token_version: Optional[int] = None,
) -> str:
    """签发 JWT。

    Args:
        account_id: 账号 ID
        username: 用户名
        role: 角色。为 None 时不写入 payload（向后兼容旧调用方式，
              此类 token 在 decode_token 中会查数据库获取真实 role，
              查询失败时回退到最低权限 "user"）。
        token_version: 账号当前 token_version。传入后会写入 payload["ver"]，
              decode_token 会与数据库中的最新 token_version 对比，不一致则
              视为已失效（修改密码 / 退出登录后旧 token 立即作废）。
              为 None 时不写入 ver 字段（向后兼容旧 token，不校验版本）。
    """
    now = datetime.now(timezone.utc)
    payload = {
        "sub": str(account_id),
        "username": username,
        "iat": now,
        "exp": now + timedelta(hours=settings.token_expire_hours),
    }
    if role is not None:
        payload["role"] = role
    if token_version is not None:
        payload["ver"] = int(token_version)
    return jwt.encode(payload, _get_secret(), algorithm=_ALGO)


def decode_token(token: str) -> dict:
    """校验 token，返回 {id, username, role}；失败抛 HTTPException(401)。

    安全策略：
    - 旧 token（无 role 字段）不默认 "admin"，而是查数据库获取真实 role；
      数据库查询失败或账号不存在时回退到最低权限 "user"，避免越权。
    - 携带 ver 字段的 token 会与数据库中当前 token_version 对比，不一致
      视为已失效（修改密码 / 退出登录后旧 token 立即作废），返回 401
      "登录状态已失效，请重新登录"。
    """
    try:
        payload = jwt.decode(token, _get_secret(), algorithms=[_ALGO])
    except jwt.ExpiredSignatureError:
        raise HTTPException(401, "登录已过期，请重新登录")
    except jwt.InvalidTokenError:
        raise HTTPException(401, "无效的登录凭证")

    user_id = int(payload["sub"])
    username = payload.get("username", "")
    role = payload.get("role")  # 不默认 admin
    token_ver = payload.get("ver")  # 旧 token 无 ver 字段时不校验版本

    # token 中无 role（旧 token）时查数据库获取真实角色
    if role is None:
        try:
            from api.services.db.accounts import get_account_role
            role = get_account_role(user_id)
        except Exception:
            # 数据库查询失败，默认最低权限，避免越权
            role = "user"

    # token_version 会话失效校验：携带 ver 字段的 token 必须与数据库一致
    if token_ver is not None:
        try:
            from api.services.db.accounts import get_token_version
            current_ver = get_token_version(user_id)
            if int(token_ver) != int(current_ver):
                raise HTTPException(401, "登录状态已失效，请重新登录")
        except HTTPException:
            raise
        except Exception:
            # 数据库查询失败时不放行（避免越权），按失效处理
            raise HTTPException(401, "登录状态已失效，请重新登录")

    return {
        "id": user_id,
        "username": username,
        "role": role,
    }


# ============================================================
#  FastAPI 依赖
# ============================================================

def _extract_token(request: Request) -> str:
    auth = request.headers.get("Authorization", "")
    if auth.startswith("Bearer "):
        return auth[7:]
    return request.query_params.get("token", "")


async def get_current_user(request: Request) -> dict:
    """当前登录用户。auth_enabled=False 时返回本地默认账号（仅限本地调试）"""
    if not settings.auth_enabled:
        return {"id": 1, "username": "local", "role": "admin"}
    token = _extract_token(request)
    if not token:
        raise HTTPException(401, "未登录或登录已过期")
    return decode_token(token)


def require_role(allowed_roles: set):
    """FastAPI 依赖工厂：要求当前用户角色在 allowed_roles 中，否则 403。

    用法::

        @router.post("/docs/upload",
                     dependencies=[Depends(require_role({"admin", "curator"}))])
        async def upload_doc(...):
            ...

    安全策略：user dict 中无 role 字段时默认按 "user" 处理（最低权限），
    避免旧 token 或异常情况获得越权访问。
    auth_enabled=False 本地调试模式由 get_current_user 直接返回 admin，不受此默认值影响。
    """
    async def _check_role(user: dict = Depends(get_current_user)) -> dict:
        user_role = user.get("role", "user")
        if user_role not in allowed_roles:
            raise HTTPException(403, "权限不足，无法执行此操作")
        return user
    return _check_role


def verify_member_access(member_id: int, user: dict, *, allow_inactive: bool = False) -> None:
    """校验成员归属当前账号，越权/不存在统一 404（避免枚举他人成员 ID）"""
    if not database.member_belongs_to_account(member_id, user["id"], allow_inactive=allow_inactive):
        raise HTTPException(404, "成员不存在")


def get_account_member_ids(user: dict, *, include_inactive: bool = False) -> list:
    """当前账号下全部成员 ID（用于账号范围的数据过滤）"""
    return [m["id"] for m in database.get_members(account_id=user["id"], include_inactive=include_inactive)]


# ============================================================
#  首次启动初始化
# ============================================================

def ensure_bootstrap_account() -> None:
    """无账号时创建初始管理员账号（密码未配置则随机生成，仅在日志显示一次）。

    同时确保 bootstrap 账号的 role 为 'admin'（覆盖旧库升级场景：
    accounts.role 列新增后默认 'user'，需在此提升为管理员）。
    """
    username = settings.bootstrap_username
    if database.count_accounts() == 0:
        password = settings.bootstrap_password
        generated = not password
        if generated:
            password = secrets.token_urlsafe(8)
        database.create_account(username, hash_password(password))
        if generated:
            logger.warning(
                "=" * 60 + "\n"
                f"[Auth] 初始管理员账号已创建（仅此一次显示，请立即记录）\n"
                f"[Auth]   用户名: {username}\n"
                f"[Auth]   密码:   {password}\n"
                "[Auth] 如需指定密码，请在 .env 配置 TONGUE_BOOTSTRAP_PASSWORD\n"
                + "=" * 60
            )
        else:
            logger.info(f"[Auth] 初始管理员账号已创建: {username}")

    # 确保 bootstrap 账号具有 admin 角色（兼容旧库升级与角色列新增场景）
    account = database.get_account_by_username(username)
    if account and account.get("role") != "admin":
        database.update_account_role(account["id"], "admin")
        logger.info(f"[Auth] 已将 bootstrap 账号 {username} 的角色提升为 admin")
