# -*- coding: utf-8 -*-
"""
健康提醒（database.py 拆分产物，P3 结构治理）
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


# ============================================================
#  健康提醒
# ============================================================

# 异常特征规则表
ALERT_RULES = [
    {
        "id": "consecutive_indent",
        "field": "indent_raw",
        "value": "indentation",
        "min_consecutive": 2,
        "level": "warning",
        "title": "齿痕持续出现",
        "message": "最近 {n} 次舌诊均检出齿痕，提示脾虚湿困倾向持续存在。建议关注脾胃调理，减少生冷食物，适当运动促进运化。如持续不改善，建议就诊中医师。",
    },
    {
        "id": "consecutive_yellow_coat",
        "field": "coated_raw",
        "value": "yellow",
        "min_consecutive": 2,
        "level": "warning",
        "title": "苔色持续偏黄",
        "message": "最近 {n} 次舌诊均检出黄苔，提示体内热象或湿热持续。建议饮食清淡，避免辛辣油腻，多饮温水。如伴有口苦、便秘等症状，建议及时就诊。",
    },
    {
        "id": "consecutive_crack",
        "field": "crack_raw",
        "value": "crack",
        "min_consecutive": 2,
        "level": "warning",
        "title": "裂纹持续存在",
        "message": "最近 {n} 次舌诊均检出裂纹，提示阴液亏虚倾向持续。建议注意养阴润燥，避免熬夜和辛辣饮食，适量补充水分。如裂纹加深，建议就诊中医师。",
    },
    {
        "id": "consecutive_pale",
        "field": "color_raw",
        "value": "white",
        "min_consecutive": 2,
        "level": "warning",
        "title": "舌色持续淡白",
        "message": "最近 {n} 次舌诊舌色均为淡白，提示气血不足或阳虚倾向。建议注意营养补充，适当食用红枣、桂圆等养血食物。如伴有头晕、乏力，建议检查血常规。",
    },
    {
        "id": "consecutive_crimson",
        "field": "color_raw",
        "value": "crimson",
        "min_consecutive": 2,
        "level": "severe",
        "title": "舌色持续深红",
        "message": "最近 {n} 次舌诊舌色均为深红，提示热盛或阴虚火旺持续。建议尽快就诊中医师进行辨证调理，避免延误。",
    },
    {
        "id": "no_recent_checkup",
        "field": None,
        "value": None,
        "min_consecutive": 0,
        "min_days_gap": 30,
        "level": "info",
        "title": "久未复查",
        "message": "距上次舌诊已超过 {days} 天，建议定期复查舌象以持续追踪健康变化。",
    },
]


def get_alerts(member_id: int) -> list:
    """根据成员近期历史记录生成健康提醒"""
    init_db()
    conn = _get_conn()
    rows = conn.execute("""
        SELECT color_raw, coated_raw, crack_raw, indent_raw, created_at
        FROM history
        WHERE member_id = ? AND rejected = 0
        ORDER BY created_at DESC
        LIMIT 10
    """, (member_id,)).fetchall()
    conn.close()

    if not rows:
        return []

    records = [dict(r) for r in rows]
    alerts = []

    # 检查连续异常特征
    for rule in ALERT_RULES:
        if rule["field"] is None:
            continue

        consecutive = 0
        for r in records:
            if r.get(rule["field"]) == rule["value"]:
                consecutive += 1
            else:
                break

        if consecutive >= rule["min_consecutive"]:
            alerts.append({
                "id": rule["id"],
                "level": rule["level"],
                "title": rule["title"],
                "message": rule["message"].format(n=consecutive),
                "consecutive_count": consecutive,
            })

    # 检查久未复查
    last_date_str = records[0].get("created_at", "")
    if last_date_str:
        try:
            last_date = datetime.strptime(last_date_str, "%Y-%m-%d %H:%M:%S")
            days_gap = (datetime.now() - last_date).days
            if days_gap >= 30:
                # 找到对应规则
                rule = next((r for r in ALERT_RULES if r["id"] == "no_recent_checkup"), None)
                if rule:
                    alerts.append({
                        "id": rule["id"],
                        "level": rule["level"],
                        "title": rule["title"],
                        "message": rule["message"].format(days=days_gap),
                        "days_gap": days_gap,
                    })
        except ValueError:
            logger.debug(f"[Alerts] 无法解析 last_date={last_date_str}，跳过久未复查提醒")

    return alerts
