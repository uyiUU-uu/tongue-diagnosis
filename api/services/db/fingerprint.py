# -*- coding: utf-8 -*-
"""
舌象指纹（database.py 拆分产物，P3 结构治理）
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


def get_fingerprint(member_id: int) -> dict:
    """聚合成员的舌象特征档案（舌象指纹早期形态）

    统计最近 N 次有效舌诊的各项特征分布，生成特征摘要。
    不涉及 256D 向量或身份识别，纯统计聚合。
    """
    init_db()
    conn = _get_conn()
    rows = conn.execute("""
        SELECT color_raw, color_name, color_conf,
               coated_raw, coated_name, coated_conf,
               crack_raw, crack_name, crack_conf,
               indent_raw, indent_name, indent_conf,
               constitution
        FROM history
        WHERE member_id = ? AND rejected = 0
        ORDER BY created_at DESC
        LIMIT 30
    """, (member_id,)).fetchall()
    conn.close()

    if not rows:
        return {
            "member_id": member_id,
            "total_records": 0,
            "dominant": None,
            "feature_distribution": None,
            "avg_confidence": None,
            "latest_constitution": None,
            "fingerprint_id": None,
        }

    records = [dict(r) for r in rows]

    def _tally(field_raw, field_name):
        """统计某维度的分布"""
        counter_raw = Counter(r[field_raw] for r in records if r[field_raw])
        counter_name = Counter(r[field_name] for r in records if r[field_name])
        if not counter_raw:
            return []
        top_raw, top_count = counter_raw.most_common(1)[0]
        top_name = counter_name.most_common(1)[0][0] if counter_name else top_raw
        return {
            "dominant_raw": top_raw,
            "dominant_name": top_name,
            "dominant_count": top_count,
            "total": len(records),
            "ratio": round(top_count / len(records), 2),
            "distribution": [
                {"name": k, "count": v} for k, v in counter_name.most_common()
            ],
        }

    # 各维度统计
    color_stats = _tally("color_raw", "color_name")
    coated_stats = _tally("coated_raw", "coated_name")
    crack_stats = _tally("crack_raw", "crack_name")
    indent_stats = _tally("indent_raw", "indent_name")

    # 体质分布
    constitution_counter = Counter(r["constitution"] for r in records if r["constitution"])

    # 平均置信度
    all_confs = []
    for r in records:
        all_confs.extend([r["color_conf"], r["coated_conf"], r["crack_conf"], r["indent_conf"]])
    avg_conf = round(sum(all_confs) / len(all_confs), 4) if all_confs else 0

    # 生成指纹 ID（基于特征组合 + 记录数的简单哈希，非加密）
    import hashlib
    fp_seed = f"{member_id}_{color_stats['dominant_raw']}_{coated_stats['dominant_raw']}_{crack_stats['dominant_raw']}_{indent_stats['dominant_raw']}_{len(records)}"
    fingerprint_id = hashlib.md5(fp_seed.encode()).hexdigest()[:12].upper()

    return {
        "member_id": member_id,
        "total_records": len(records),
        "fingerprint_id": fingerprint_id,
        "feature_distribution": {
            "color": color_stats,
            "coated": coated_stats,
            "crack": crack_stats,
            "indent": indent_stats,
        },
        "constitution_distribution": [
            {"name": k, "count": v} for k, v in constitution_counter.most_common()
        ],
        "avg_confidence": avg_conf,
        "latest_constitution": records[0].get("constitution", "") if records else "",
        "latest_date": None,  # 前端从 history 列表获取
    }
