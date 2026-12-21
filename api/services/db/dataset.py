# -*- coding: utf-8 -*-
"""
数据集导出与模型版本（database.py 拆分产物，P3 结构治理）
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
from api.services.db.connection import _get_conn, conn_ctx, init_db


def export_anomaly_samples(task: str) -> dict:
    """把某任务已确认（confirmed）的异常样本导出为训练目录

    导出到 project_root/data/train_exports/<task>_<date>/<human_label>/，
    不污染现有训练集，由训练者决定何时合并。
    """
    import os
    import shutil

    # 读：查询已确认样本（读后即关，避免文件复制期间持有写事务）
    with conn_ctx() as conn:
        rows = conn.execute("""
            SELECT p.id, p.human_label, i.segmented_path
            FROM anomaly_pool p
            LEFT JOIN inference_records i ON p.inference_id = i.id
            WHERE p.task = ? AND p.status = 'confirmed'
              AND p.human_label IS NOT NULL AND p.human_label != ''
              AND i.segmented_path IS NOT NULL AND i.segmented_path != ''
        """, (task,)).fetchall()

    if not rows:
        return {"task": task, "exported": 0, "path": "", "message": "无已确认样本"}

    date_str = datetime.now().strftime("%Y%m%d")
    export_dir = settings.project_root / "data" / "train_exports" / f"{task}_{date_str}"

    count = 0
    source_ids = []
    for r in rows:
        src = r["segmented_path"]
        if not src or not os.path.exists(src):
            continue
        label_dir = export_dir / r["human_label"]
        label_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, label_dir / os.path.basename(src))
        count += 1
        source_ids.append(r["id"])

    # 写：标记已导出（自动 commit）
    with conn_ctx() as conn:
        for pid in source_ids:
            conn.execute("UPDATE anomaly_pool SET status='exported', exported_to=0 WHERE id=?", (pid,))

    export_id = record_dataset_export(task, "folder", count, str(export_dir), source_ids)
    return {"task": task, "exported": count, "path": str(export_dir), "export_id": export_id}


def record_dataset_export(task: str, format: str, sample_count: int,
                          path: str, source_ids: list) -> int:
    """记录一次训练集导出批次"""
    init_db()
    conn = _get_conn()
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    cursor = conn.execute("""
        INSERT INTO dataset_exports (task, format, sample_count, path, source_ids, created_at)
        VALUES (?, ?, ?, ?, ?, ?)
    """, (task, format, sample_count, path, json.dumps(source_ids, ensure_ascii=False), now))
    eid = cursor.lastrowid
    # 回填 anomaly_pool.exported_to
    if source_ids:
        conn.executemany(
            "UPDATE anomaly_pool SET exported_to = ? WHERE id = ?",
            [(eid, pid) for pid in source_ids]
        )
    conn.commit()
    conn.close()
    return eid


def record_model_version(task: str, version_hash: str, weight_path: str,
                         train_batch_id: int = None, metrics: dict = None,
                         is_active: bool = False) -> int:
    """记录一个模型权重版本（训练闭环出口）"""
    init_db()
    conn = _get_conn()
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    if is_active:
        conn.execute("UPDATE model_versions SET is_active = 0 WHERE task = ?", (task,))
    cursor = conn.execute("""
        INSERT INTO model_versions
            (task, version_hash, weight_path, train_batch_id, metrics_json, deployed_at, is_active)
        VALUES (?, ?, ?, ?, ?, ?, ?)
    """, (task, version_hash, weight_path, train_batch_id,
          json.dumps(metrics or {}, ensure_ascii=False), now, 1 if is_active else 0))
    mid = cursor.lastrowid
    conn.commit()
    conn.close()
    return mid


def list_model_versions(task: str = None) -> list:
    """列出模型版本"""
    init_db()
    conn = _get_conn()
    if task:
        rows = conn.execute(
            "SELECT * FROM model_versions WHERE task = ? ORDER BY id DESC", (task,)
        ).fetchall()
    else:
        rows = conn.execute("SELECT * FROM model_versions ORDER BY id DESC").fetchall()
    conn.close()
    out = []
    for r in rows:
        d = dict(r)
        d["metrics"] = json.loads(d.get("metrics_json") or "{}")
        out.append(d)
    return out
