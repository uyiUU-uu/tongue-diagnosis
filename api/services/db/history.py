# -*- coding: utf-8 -*-
"""
舌诊历史与推理快照（database.py 拆分产物，P3 结构治理）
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

from api.services.db.connection import _get_conn, conn_ctx, DB_PATH, init_db


def save_history(record: dict) -> int:
    """保存一条舌诊历史记录，返回记录 ID"""
    init_db()
    conn = _get_conn()
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    member_id = record.get("member_id", 1)
    cursor = conn.execute("""
        INSERT INTO history (
            member_id, created_at, image_url,
            color_name, color_raw, color_conf,
            coated_name, coated_raw, coated_conf,
            crack_name, crack_raw, crack_conf,
            indent_name, indent_raw, indent_conf,
            suggestion, constitution, rejected, health_report, detection_summary,
            segmented_url, gradcam_url
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        member_id,
        now,
        record.get("image_url", ""),
        record.get("color_name", ""),
        record.get("color_raw", ""),
        record.get("color_conf", 0),
        record.get("coated_name", ""),
        record.get("coated_raw", ""),
        record.get("coated_conf", 0),
        record.get("crack_name", ""),
        record.get("crack_raw", ""),
        record.get("crack_conf", 0),
        record.get("indent_name", ""),
        record.get("indent_raw", ""),
        record.get("indent_conf", 0),
        record.get("suggestion", ""),
        record.get("constitution", ""),
        1 if record.get("rejected", False) else 0,
        json.dumps(record.get("health_report", {}), ensure_ascii=False),
        record.get("detection_summary", ""),
        record.get("segmented_url", ""),
        record.get("gradcam_url", ""),
    ))
    record_id = cursor.lastrowid
    conn.commit()
    conn.close()
    return record_id


def compute_anomaly_flags(record: dict) -> list:
    """根据推理快照计算异常标志（稀缺信号，用于异常样本沉淀）

    判据（v1）——刻意不用低置信度（它在当前模型下是常态，占 96%）：
      - rejected=True                        → "rejected"
      - 任一任务 tta_diff > 0.4              → "tta_unstable_<task>"
      - crack/indent 分类与 YOLO 冲突        → "conflict_<task>"
    """
    flags = []
    if record.get("rejected"):
        flags.append("rejected")
    for task in ["color", "coated", "crack", "indent"]:
        d = record.get(f"{task}_tta_diff")
        if d is not None and d > 0.4:
            flags.append(f"tta_unstable_{task}")
    for task in ["crack", "indent"]:
        if record.get(f"{task}_conflict"):
            flags.append(f"conflict_{task}")
    return flags


def _parse_anomaly_flag(flag: str) -> tuple:
    """解析异常标志 → (task, anomaly_type)"""
    if flag == "rejected":
        return ("multi", "rejected")
    if flag.startswith("tta_unstable_"):
        return (flag[len("tta_unstable_"):], "tta_unstable")
    if flag.startswith("conflict_"):
        return (flag[len("conflict_"):], "conflict")
    return ("multi", flag)


def save_inference_record(record: dict) -> int:
    """保存一条推理快照（数据资产层），返回记录 ID

    与 history 解耦：即使诊断被拒绝（rejected=True）也会落一条，
    用于后续异常样本沉淀与针对性训练。
    推理快照与异常入池在同一事务内完成。
    """
    with conn_ctx() as conn:
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        def _probs_to_json(v):
            if v is None:
                return None
            if isinstance(v, (list, tuple)):
                return json.dumps([round(float(x), 4) for x in v], ensure_ascii=False)
            return json.dumps(v, ensure_ascii=False)

        anomaly_flags = compute_anomaly_flags(record)

        cursor = conn.execute("""
            INSERT INTO inference_records (
                request_id, history_id, member_id, image_url,
                segmented_path, gradcam_path, detection_path,
                color_probs, coated_probs, crack_probs, indent_probs,
                color_tta_diff, coated_tta_diff, crack_tta_diff, indent_tta_diff,
                crack_conflict, indent_conflict, detection_json, rejected,
                anomaly_flags, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            record.get("request_id", ""),
            record.get("history_id"),
            record.get("member_id", 1),
            record.get("image_url", ""),
            record.get("segmented_path", ""),
            record.get("gradcam_path", ""),
            record.get("detection_path", ""),
            _probs_to_json(record.get("color_probs")),
            _probs_to_json(record.get("coated_probs")),
            _probs_to_json(record.get("crack_probs")),
            _probs_to_json(record.get("indent_probs")),
            record.get("color_tta_diff"),
            record.get("coated_tta_diff"),
            record.get("crack_tta_diff"),
            record.get("indent_tta_diff"),
            record.get("crack_conflict", ""),
            record.get("indent_conflict", ""),
            json.dumps(record.get("detection_json", {}), ensure_ascii=False),
            1 if record.get("rejected", False) else 0,
            json.dumps(anomaly_flags, ensure_ascii=False),
            now,
        ))
        record_id = cursor.lastrowid

        # 异常自动入池（稀缺信号命中时）
        if anomaly_flags:
            auto_labels = {
                "color": record.get("color_raw", ""),
                "coated": record.get("coated_raw", ""),
                "crack": record.get("crack_raw", ""),
                "indent": record.get("indent_raw", ""),
            }
            for flag in anomaly_flags:
                task, anomaly_type = _parse_anomaly_flag(flag)
                conn.execute("""
                    INSERT INTO anomaly_pool
                        (inference_id, member_id, task, anomaly_type, auto_label, status, created_at)
                    VALUES (?, ?, ?, ?, ?, 'pending', ?)
                """, (record_id, record.get("member_id", 1), task, anomaly_type,
                      auto_labels.get(task, ""), now))

        return record_id


def get_history_list(limit: int = 50, member_id: int = None, member_ids: list = None) -> list:
    """获取历史记录列表（最新在前），可按成员或成员集合（账号隔离）筛选"""
    init_db()
    conn = _get_conn()
    where, params = "", []
    if member_id:
        where, params = "WHERE member_id = ?", [member_id]
    elif member_ids is not None:
        if not member_ids:
            conn.close()
            return []
        placeholders = ",".join("?" * len(member_ids))
        where, params = f"WHERE member_id IN ({placeholders})", list(member_ids)
    rows = conn.execute(f"""
        SELECT id, member_id, created_at, image_url,
               color_name, color_conf,
               coated_name, coated_conf,
               crack_name, crack_conf,
               indent_name, indent_conf,
               suggestion, constitution, rejected
        FROM history
        {where}
        ORDER BY created_at DESC
        LIMIT ?
    """, (*params, limit)).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_history_stats(member_id: int = None, member_ids: list = None) -> dict:
    """Aggregate all matching records without the list endpoint's pagination.

    Callers must supply the authorised member scope. An empty scope must never
    fall through to an account-wide/global query. Rejected attempts are counted
    separately, while the latest attempt remains the latest even if rejected.
    """
    empty = {"total_records": 0, "usable_records": 0, "rejected_records": 0,
             "latest_record": None}
    if member_id is None and member_ids is not None and not member_ids:
        return empty
    init_db()
    conn = _get_conn()
    try:
        where, params = "", []
        if member_id is not None:
            where, params = "WHERE member_id = ?", [member_id]
        elif member_ids is not None:
            placeholders = ",".join("?" for _ in member_ids)
            where, params = f"WHERE member_id IN ({placeholders})", list(member_ids)
        counts = conn.execute(f"""
            SELECT COUNT(*) AS total_records,
                   COALESCE(SUM(CASE WHEN COALESCE(rejected, 0) = 0 THEN 1 ELSE 0 END), 0) AS usable_records,
                   COALESCE(SUM(CASE WHEN COALESCE(rejected, 0) <> 0 THEN 1 ELSE 0 END), 0) AS rejected_records
            FROM history {where}
        """, params).fetchone()
        latest = conn.execute(f"""
            SELECT id, member_id, created_at, constitution, rejected,
                   (SELECT name FROM members WHERE members.id = history.member_id) AS member_name
            FROM history {where}
            ORDER BY created_at DESC, id DESC LIMIT 1
        """, params).fetchone()
        result = {key: int(counts[key]) for key in
                  ("total_records", "usable_records", "rejected_records")}
        result["latest_record"] = dict(latest) if latest else None
        if result["latest_record"]:
            result["latest_record"]["rejected"] = bool(result["latest_record"]["rejected"])
            if result["latest_record"]["rejected"]:
                # Historical rejected reports can contain old inferred text.
                result["latest_record"]["constitution"] = ""
        return result
    finally:
        conn.close()


def get_history_detail(history_id: int) -> dict:
    """获取单条历史记录详情"""
    init_db()
    conn = _get_conn()
    row = conn.execute("SELECT * FROM history WHERE id = ?", (history_id,)).fetchone()
    conn.close()
    if row:
        d = dict(row)
        d["health_report"] = json.loads(d.get("health_report") or "{}")
        d["rejected"] = bool(d.get("rejected", 0))
        return d
    return None


def get_trend(limit: int = 20, member_id: int = None, member_ids: list = None) -> list:
    """获取趋势数据（最早在前，用于绘图），可按成员或成员集合（账号隔离）筛选"""
    init_db()
    conn = _get_conn()
    where, params = "WHERE rejected = 0", []
    if member_id:
        where, params = "WHERE rejected = 0 AND member_id = ?", [member_id]
    elif member_ids is not None:
        if not member_ids:
            conn.close()
            return []
        placeholders = ",".join("?" * len(member_ids))
        where, params = f"WHERE rejected = 0 AND member_id IN ({placeholders})", list(member_ids)
    rows = conn.execute(f"""
        SELECT id, created_at,
               color_name, color_raw, color_conf,
               coated_name, coated_raw, coated_conf,
               crack_name, crack_raw, crack_conf,
               indent_name, indent_raw, indent_conf,
               constitution
        FROM history
        {where}
        ORDER BY created_at DESC, id DESC
        LIMIT ?
    """, (*params, limit)).fetchall()
    conn.close()
    return [dict(r) for r in reversed(rows)]


def delete_history(history_id: int) -> bool:
    """删除一条历史记录（连带清理报告草稿与审签版本）"""
    init_db()
    conn = _get_conn()
    cursor = conn.execute("DELETE FROM history WHERE id = ?", (history_id,))
    # 报告草稿依附于诊断记录，记录删除后一并清理，避免孤儿版本
    conn.execute("DELETE FROM report_drafts WHERE history_id = ?", (history_id,))
    conn.commit()
    deleted = cursor.rowcount > 0
    conn.close()
    return deleted


def get_history_count(member_id: int = None) -> int:
    """获取历史记录总数，可按成员筛选"""
    init_db()
    conn = _get_conn()
    if member_id:
        row = conn.execute(
            "SELECT COUNT(*) as cnt FROM history WHERE member_id = ? AND rejected = 0",
            (member_id,)
        ).fetchone()
    else:
        row = conn.execute(
            "SELECT COUNT(*) as cnt FROM history WHERE rejected = 0"
        ).fetchone()
    conn.close()
    return row["cnt"] if row else 0
