# -*- coding: utf-8 -*-
"""
异常样本池（database.py 拆分产物，P3 结构治理）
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


def get_anomaly_list(status: str = None, task: str = None, limit: int = 100,
                     account_id: int = None) -> list:
    """列出异常样本池，联表推理快照带出图片路径，最新在前"""
    init_db()
    conn = _get_conn()
    sql = """
        SELECT p.id, p.inference_id, p.member_id, p.task, p.anomaly_type,
               p.auto_label, p.human_label, p.status, p.review_by, p.review_at,
               p.review_note, p.created_at,
               i.image_url, i.segmented_path, i.gradcam_path
        FROM anomaly_pool p
        LEFT JOIN inference_records i ON p.inference_id = i.id
        JOIN members m ON p.member_id = m.id
        WHERE 1=1
    """
    args = []
    if account_id is not None:
        sql += " AND m.account_id = ?"
        args.append(account_id)
    if status:
        sql += " AND p.status = ?"
        args.append(status)
    if task:
        sql += " AND p.task = ?"
        args.append(task)
    sql += " ORDER BY p.id DESC LIMIT ?"
    args.append(limit)
    rows = conn.execute(sql, args).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_anomaly_stats(account_id: int = None) -> dict:
    """异常池统计（按状态、任务分布）"""
    init_db()
    conn = _get_conn()
    scope = "FROM anomaly_pool p JOIN members m ON m.id=p.member_id"
    args = ()
    if account_id is not None:
        scope += " WHERE m.account_id=?"
        args = (account_id,)
    by_status = [dict(r) for r in conn.execute(
        f"SELECT p.status, COUNT(*) as cnt {scope} GROUP BY p.status ORDER BY cnt DESC", args
    ).fetchall()]
    by_task = [dict(r) for r in conn.execute(
        f"SELECT p.task, COUNT(*) as cnt {scope} GROUP BY p.task ORDER BY cnt DESC", args
    ).fetchall()]
    total = conn.execute(f"SELECT COUNT(*) as c {scope}", args).fetchone()["c"]
    conn.close()
    return {"total": total, "by_status": by_status, "by_task": by_task}


def annotate_anomaly(pool_id: int, human_label: str, review_by: str = "",
                     review_note: str = "", status: str = "confirmed") -> bool:
    """人工复核异常样本，回填人工标签"""
    init_db()
    conn = _get_conn()
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    cursor = conn.execute("""
        UPDATE anomaly_pool
        SET human_label = ?, review_by = ?, review_note = ?, review_at = ?, status = ?
        WHERE id = ?
    """, (human_label, review_by, review_note, now, status, pool_id))
    conn.commit()
    updated = cursor.rowcount > 0
    conn.close()
    return updated
