# -*- coding: utf-8 -*-
"""报告草稿 / 审签版本存储

医生在报告页修改的内容不回写原始诊断记录（history 表保持只读），
而是按版本追加到 report_drafts：

    version 1  ← 第一次修改
    version 2  ← 再改一次
    version 3  ← 审签（signed_at 非空）

读取时取版本号最大的一行。这样既能「改了就是改了」，
也能追溯谁在什么时候改了什么、有没有签。
"""
from __future__ import annotations

import json
from datetime import datetime

from api.services.db.connection import _get_conn, init_db


def _row_to_dict(row) -> dict:
    data = dict(row)
    try:
        data['fields'] = json.loads(data.get('fields_json') or '{}')
    except (TypeError, ValueError):
        data['fields'] = {}
    data.pop('fields_json', None)
    return data


def get_latest_draft(history_id: int) -> dict | None:
    """取该记录版本号最大的草稿；没有则返回 None。"""
    init_db()
    conn = _get_conn()
    row = conn.execute(
        "SELECT * FROM report_drafts WHERE history_id = ? ORDER BY version DESC LIMIT 1",
        (history_id,),
    ).fetchone()
    conn.close()
    return _row_to_dict(row) if row else None


def list_draft_versions(history_id: int, limit: int = 20) -> list:
    """按版本倒序列出修改历史。"""
    init_db()
    conn = _get_conn()
    rows = conn.execute(
        "SELECT * FROM report_drafts WHERE history_id = ? ORDER BY version DESC LIMIT ?",
        (history_id, limit),
    ).fetchall()
    conn.close()
    return [_row_to_dict(row) for row in rows]


def save_draft(history_id: int, fields: dict, editor: str = '',
               reviewer_name: str | None = None, reviewer_title: str | None = None,
               signed_at: str | None = None) -> dict:
    """追加一个新版本，返回该行。

    Args:
        history_id:     对应的历史记录 ID
        fields:         需要覆盖的字段（只存被改动的少量字段，不存整份报告）
        editor:         操作人（账号用户名或昵称）
        reviewer_name:  审核医师姓名；签名时必填
        reviewer_title: 审核医师职称
        signed_at:      签名时间；None 表示只是保存草稿，未签
    """
    init_db()
    now = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    conn = _get_conn()
    try:
        row = conn.execute(
            "SELECT MAX(version) AS v FROM report_drafts WHERE history_id = ?",
            (history_id,),
        ).fetchone()
        current = (dict(row).get('v') if row else 0) or 0
        version = int(current) + 1

        conn.execute("""
            INSERT INTO report_drafts (
                history_id, version, fields_json, editor,
                reviewer_name, reviewer_title, signed_at, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            history_id,
            version,
            json.dumps(fields or {}, ensure_ascii=False),
            editor or '',
            reviewer_name or None,
            reviewer_title or None,
            signed_at or None,
            now,
        ))
        conn.commit()
    finally:
        conn.close()

    return {
        'history_id': history_id,
        'version': version,
        'fields': fields or {},
        'editor': editor or '',
        'reviewer_name': reviewer_name,
        'reviewer_title': reviewer_title,
        'signed_at': signed_at,
        'created_at': now,
    }


def sign_report(history_id: int, reviewer_name: str, reviewer_title: str = '',
                editor: str = '') -> dict:
    """审签：在最新草稿基础上追加一个 signed 版本（不改变已保存的字段）。"""
    latest = get_latest_draft(history_id) or {}
    fields = latest.get('fields') or {}
    now = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    return save_draft(
        history_id,
        fields,
        editor=editor,
        reviewer_name=reviewer_name,
        reviewer_title=reviewer_title,
        signed_at=now,
    )


def delete_drafts(history_id: int) -> int:
    """删除某记录的全部草稿（历史记录被删除时级联清理）。"""
    init_db()
    conn = _get_conn()
    cursor = conn.execute("DELETE FROM report_drafts WHERE history_id = ?", (history_id,))
    conn.commit()
    deleted = cursor.rowcount or 0
    conn.close()
    return deleted
