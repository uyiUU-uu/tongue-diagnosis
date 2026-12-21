# -*- coding: utf-8 -*-
"""
家庭成员档案（database.py 拆分产物，P3 结构治理）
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
from api.services.db.connection import _get_conn, init_db


def get_members(account_id: int = None, include_inactive: bool = False) -> list:
    """获取家庭成员，可按账号过滤"""
    init_db()
    conn = _get_conn()
    if account_id is not None:
        rows = conn.execute("""
            SELECT m.*, (
                SELECT COUNT(*) FROM history h WHERE h.member_id = m.id AND h.rejected = 0
            ) as record_count
            FROM members m
            WHERE m.account_id = ? AND (? = 1 OR m.is_active = 1)
            ORDER BY m.id ASC
        """, (account_id, int(include_inactive))).fetchall()
    else:
        rows = conn.execute("""
            SELECT m.*, (
                SELECT COUNT(*) FROM history h WHERE h.member_id = m.id AND h.rejected = 0
            ) as record_count
            FROM members m
            WHERE (? = 1 OR m.is_active = 1)
            ORDER BY m.id ASC
        """, (int(include_inactive),)).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_member(member_id: int) -> dict:
    """获取单个成员"""
    init_db()
    conn = _get_conn()
    row = conn.execute("SELECT * FROM members WHERE id = ?", (member_id,)).fetchone()
    conn.close()
    return dict(row) if row else None


def member_belongs_to_account(member_id: int, account_id: int, *, allow_inactive: bool = False) -> bool:
    """校验成员是否属于指定账号（越权访问返回 False，调用方统一按 404 处理）"""
    member = get_member(member_id)
    if not member:
        return False
    return member.get("account_id") == account_id and (allow_inactive or bool(member.get("is_active", 1)))


def add_member(name: str, nickname: str = "", age: int = None,
               gender: str = "", health_focus: str = "", account_id: int = 1) -> dict:
    """添加家庭成员"""
    init_db()
    conn = _get_conn()
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    cursor = conn.execute("""
        INSERT INTO members (name, nickname, age, gender, health_focus, account_id, created_at, updated_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    """, (name, nickname, age, gender, health_focus, account_id, now, now))
    member_id = cursor.lastrowid
    conn.commit()
    conn.close()
    return get_member(member_id)


def update_member(member_id: int, name: str = "", nickname: str = "",
                  age: int = None, gender: str = "", health_focus: str = "") -> dict:
    """更新成员信息"""
    init_db()
    conn = _get_conn()
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    conn.execute("""
        UPDATE members
        SET name = ?, nickname = ?, age = ?, gender = ?, health_focus = ?, updated_at = ?
        WHERE id = ? AND is_active = 1
    """, (name, nickname, age, gender, health_focus, now, member_id))
    conn.commit()
    conn.close()
    return get_member(member_id)


def delete_member(member_id: int) -> bool:
    """归档成员，保留历史和图片的原有账号关联。"""
    if member_id == 1:
        return False
    init_db()
    conn = _get_conn()
    cursor = conn.execute("UPDATE members SET is_active=0, updated_at=? WHERE id=? AND is_active=1",
                          (datetime.now().strftime("%Y-%m-%d %H:%M:%S"), member_id))
    conn.commit()
    deleted = cursor.rowcount > 0
    conn.close()
    return deleted
