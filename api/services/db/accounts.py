# -*- coding: utf-8 -*-
"""
账号（database.py 拆分产物，P3 结构治理）
"""
import sqlite3
import json
import logging
import contextlib
from datetime import datetime
from pathlib import Path
from typing import Iterator
from collections import Counter

from api.config import settings

logger = logging.getLogger(__name__)

from api.services.db.connection import _get_conn, conn_ctx, DB_PATH
from api.services.db.connection import _get_conn, init_db, _IS_POSTGRES


def count_accounts() -> int:
    """账号总数（用于判断是否首次启动）"""
    init_db()
    conn = _get_conn()
    row = conn.execute("SELECT COUNT(*) as cnt FROM accounts").fetchone()
    conn.close()
    return row["cnt"] if row else 0


def create_account(username: str, password_hash: str) -> dict:
    """创建账号，返回账号行"""
    init_db()
    conn = _get_conn()
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    cursor = conn.execute(
        "INSERT INTO accounts (username, password_hash, created_at) VALUES (?, ?, ?)",
        (username, password_hash, now),
    )
    account_id = cursor.lastrowid
    conn.commit()
    conn.close()
    return get_account(account_id)


def get_account(account_id: int) -> dict:
    """按 ID 获取账号"""
    init_db()
    conn = _get_conn()
    row = conn.execute("SELECT * FROM accounts WHERE id = ?", (account_id,)).fetchone()
    conn.close()
    return dict(row) if row else None


def get_account_by_username(username: str) -> dict:
    """按用户名获取账号（登录用）"""
    init_db()
    conn = _get_conn()
    row = conn.execute("SELECT * FROM accounts WHERE username = ?", (username,)).fetchone()
    conn.close()
    return dict(row) if row else None

# ============================================================
#  角色与同意记录（数据权限完善 Phase 4）
# ============================================================

def get_account_role(account_id: int) -> str:
    """获取用户角色。账号不存在时返回默认角色 'user'。"""
    init_db()
    conn = _get_conn()
    row = conn.execute("SELECT role FROM accounts WHERE id = ?", (account_id,)).fetchone()
    conn.close()
    return row["role"] if row else "user"


# ============================================================
#  账号管理（任务 ID 26）：profile / nickname / password / token_version
# ============================================================

def get_account_profile(account_id: int) -> dict | None:
    """获取账号公开信息（不含 password_hash / token_version 等敏感字段）。

    Returns:
        dict | None: 账号不存在时返回 None。存在时返回
            {id, username, nickname, role, created_at, consent_at, consent_version}
    """
    init_db()
    conn = _get_conn()
    row = conn.execute(
        "SELECT id, username, nickname, role, created_at, "
        "consent_at, consent_version FROM accounts WHERE id = ?",
        (account_id,),
    ).fetchone()
    conn.close()
    return dict(row) if row else None


def update_account_nickname(account_id: int, nickname: str | None) -> bool:
    """更新账号昵称。

    Args:
        account_id: 账号 ID
        nickname: 新昵称；None 或空字符串将存为 None（前端显示用户名）

    Returns:
        True 表示更新成功（账号存在），False 表示账号不存在。
    """
    init_db()
    # 空字符串统一存为 None，避免前端展示空字符串
    value = nickname if nickname else None
    conn = _get_conn()
    cursor = conn.execute(
        "UPDATE accounts SET nickname = ? WHERE id = ?",
        (value, account_id),
    )
    conn.commit()
    conn.close()
    return cursor.rowcount > 0


def update_account_password(account_id: int, new_password_hash: str) -> bool:
    """更新账号密码哈希，同时 token_version + 1 使所有旧 token 失效。

    Returns:
        True 表示更新成功（账号存在），False 表示账号不存在。
    """
    init_db()
    conn = _get_conn()
    cursor = conn.execute(
        "UPDATE accounts SET password_hash = ?, token_version = token_version + 1 "
        "WHERE id = ?",
        (new_password_hash, account_id),
    )
    conn.commit()
    conn.close()
    return cursor.rowcount > 0


def increment_token_version(account_id: int) -> int | None:
    """token_version + 1，返回新的 token_version。

    用于退出登录 / 修改密码场景，使该账号所有已签发 token 立即失效。

    Returns:
        新的 token_version；账号不存在时返回 None。
    """
    init_db()
    conn = _get_conn()
    cursor = conn.execute(
        "UPDATE accounts SET token_version = token_version + 1 WHERE id = ?",
        (account_id,),
    )
    conn.commit()
    if cursor.rowcount == 0:
        conn.close()
        return None
    row = conn.execute(
        "SELECT token_version FROM accounts WHERE id = ?", (account_id,)
    ).fetchone()
    conn.close()
    return row["token_version"] if row else None


def get_token_version(account_id: int) -> int:
    """获取账号当前 token_version。账号不存在时返回 0。"""
    init_db()
    conn = _get_conn()
    row = conn.execute(
        "SELECT token_version FROM accounts WHERE id = ?", (account_id,)
    ).fetchone()
    conn.close()
    return row["token_version"] if row else 0


def update_account_role(account_id: int, role: str) -> bool:
    """更新用户角色（仅管理员可调用）。

    Returns:
        True 表示更新成功（账号存在），False 表示账号不存在。
    """
    init_db()
    conn = _get_conn()
    cursor = conn.execute(
        "UPDATE accounts SET role = ? WHERE id = ?", (role, account_id)
    )
    conn.commit()
    conn.close()
    return cursor.rowcount > 0


def record_consent(account_id: int, version: str = "1.0") -> bool:
    """记录用户同意数据处理。

    Returns:
        True 表示记录成功（账号存在），False 表示账号不存在。
    """
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    init_db()
    conn = _get_conn()
    cursor = conn.execute(
        "UPDATE accounts SET consent_at = ?, consent_version = ? WHERE id = ?",
        (now, version, account_id),
    )
    conn.commit()
    conn.close()
    return cursor.rowcount > 0


def has_consent(account_id: int) -> bool:
    """检查用户是否已同意数据处理。"""
    init_db()
    conn = _get_conn()
    row = conn.execute(
        "SELECT consent_at FROM accounts WHERE id = ?", (account_id,)
    ).fetchone()
    conn.close()
    return row is not None and row["consent_at"] is not None

def get_consent_info(account_id: int) -> dict:
    """获取用户同意详情。

    Returns:
        dict:
            - has_consent: bool  是否已同意
            - version: str | None  同意条款版本
            - consent_at: str | None  同意时间(YYYY-MM-DD HH:MM:SS)
            - account_id: int  账号 ID（不存在时为传入值）
    """
    init_db()
    conn = _get_conn()
    row = conn.execute(
        "SELECT consent_at, consent_version FROM accounts WHERE id = ?",
        (account_id,),
    ).fetchone()
    conn.close()
    if row is None:
        return {
            "has_consent": False,
            "version": None,
            "consent_at": None,
            "account_id": account_id,
        }
    return {
        "has_consent": row["consent_at"] is not None,
        "version": row["consent_version"],
        "consent_at": row["consent_at"],
        "account_id": account_id,
    }

# ============================================================
#  注册：账号 + 默认成员事务创建（任务 ID 25）
# ============================================================

class UsernameAlreadyExists(Exception):
    """用户名已存在（注册时由路由层捕获并转 409）。"""

    def __init__(self, username: str):
        super().__init__(f"username already exists: {username}")
        self.username = username


def create_account_with_default_member(username: str, password_hash: str) -> dict:
    """在单个事务内创建账号和默认成员。

    - 账号 role 固定为 "user"（不接受客户端传入的角色）
    - 创建属于该账号的默认成员（name="我", nickname="默认成员"）
    - 不自动记录同意（consent_at 留空，需用户显式同意）
    - 失败时整体回滚
    - 利用 accounts.username 唯一约束处理并发：并发插入同一用户名时
      数据库抛出 IntegrityError，本函数将其转换为 UsernameAlreadyExists

    Args:
        username: 已校验合法的用户名（3-32 字符，字母数字下划线）
        password_hash: 已经过 hash_password() 哈希的密码

    Returns:
        新创建的账号 dict（含 id/username/role 等字段）

    Raises:
        UsernameAlreadyExists: 用户名已被占用
    """
    init_db()
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    conn = _get_conn()
    try:
        # 1. 插入账号（role 固定 user，consent_at 留空）
        try:
            cursor = conn.execute(
                "INSERT INTO accounts (username, password_hash, role, created_at) "
                "VALUES (?, ?, 'user', ?)",
                (username, password_hash, now),
            )
        except sqlite3.IntegrityError as exc:
            # SQLite 唯一约束冲突
            raise UsernameAlreadyExists(username) from exc
        except Exception as exc:
            # PostgreSQL 唯一约束冲突（psycopg.errors.UniqueViolation）或其他
            exc_name = type(exc).__name__
            if "UniqueViolation" in exc_name or "unique" in str(exc).lower():
                raise UsernameAlreadyExists(username) from exc
            raise

        account_id = cursor.lastrowid

        # 2. 插入默认成员（属于该账号）
        conn.execute(
            "INSERT INTO members "
            "(name, nickname, age, gender, health_focus, account_id, "
            " is_active, created_at, updated_at) "
            "VALUES (?, ?, NULL, '', '', ?, 1, ?, ?)",
            ("我", "默认成员", account_id, now, now),
        )

        conn.commit()
    except UsernameAlreadyExists:
        conn.rollback()
        conn.close()
        raise
    except Exception:
        conn.rollback()
        conn.close()
        raise
    conn.close()
    return get_account(account_id)
