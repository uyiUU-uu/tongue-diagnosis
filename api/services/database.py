# -*- coding: utf-8 -*-
"""
本地 SQLite 数据库模块

存储家庭成员档案、舌诊历史记录、舌象指纹、健康提醒。
不上云，不依赖外部服务。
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

DB_PATH = settings.db_path

# schema 是否已建（init_db 只真正建表一次，之后走 O(1) 快路径）
_schema_ready = False


def _get_conn() -> sqlite3.Connection:
    """获取数据库连接（每次调用创建新连接，SQLite 轻量足够）"""
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    return conn


@contextlib.contextmanager
def conn_ctx() -> Iterator[sqlite3.Connection]:
    """带自动提交/关闭的连接上下文

    - 写操作在 with 块结束时自动 commit，异常自动 rollback
    - 消除每个函数手写 init_db + conn.commit + conn.close 的样板
    用法:
        with conn_ctx() as conn:
            conn.execute("...")
    """
    init_db()  # 快路径：schema 已建时 O(1)
    conn = _get_conn()
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db():
    """初始化数据库表

    幂等且带缓存：只真正执行建表一次，后续调用 O(1) 返回。
    （所有建表均带 IF NOT EXISTS，即便并发重入也安全）
    """
    global _schema_ready
    if _schema_ready:
        return
    conn = _get_conn()

    # 成员表
    conn.execute("""
        CREATE TABLE IF NOT EXISTS members (
            id           INTEGER PRIMARY KEY AUTOINCREMENT,
            name         TEXT NOT NULL DEFAULT '',
            nickname     TEXT DEFAULT '',
            age          INTEGER,
            gender       TEXT DEFAULT '',
            health_focus TEXT DEFAULT '',
            created_at   TEXT,
            updated_at   TEXT
        )
    """)

    # 历史记录表
    conn.execute("""
        CREATE TABLE IF NOT EXISTS history (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            member_id       INTEGER DEFAULT 1,
            created_at      TEXT NOT NULL,
            image_url       TEXT,
            color_name      TEXT,
            color_raw       TEXT,
            color_conf      REAL,
            coated_name     TEXT,
            coated_raw      TEXT,
            coated_conf     REAL,
            crack_name      TEXT,
            crack_raw       TEXT,
            crack_conf      REAL,
            indent_name     TEXT,
            indent_raw      TEXT,
            indent_conf     REAL,
            suggestion      TEXT,
            constitution    TEXT,
            rejected        INTEGER DEFAULT 0,
            health_report   TEXT,
            detection_summary TEXT
        )
    """)

    # 推理快照表（数据资产层：完整概率 + TTA 差异 + 冲突标志 + 图片路径 + 异常标记）
    conn.execute("""
        CREATE TABLE IF NOT EXISTS inference_records (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            request_id      TEXT UNIQUE,
            history_id      INTEGER,
            member_id       INTEGER DEFAULT 1,
            image_url       TEXT,
            segmented_path  TEXT,
            gradcam_path    TEXT,
            detection_path  TEXT,
            color_probs     TEXT,
            coated_probs    TEXT,
            crack_probs     TEXT,
            indent_probs    TEXT,
            color_tta_diff  REAL,
            coated_tta_diff REAL,
            crack_tta_diff  REAL,
            indent_tta_diff REAL,
            crack_conflict  TEXT,
            indent_conflict TEXT,
            detection_json  TEXT,
            rejected        INTEGER DEFAULT 0,
            anomaly_flags   TEXT,
            created_at      TEXT
        )
    """)

    # 给旧版 inference_records 表补充新增列（幂等）
    for _col, _dtype in [
        ("segmented_path", "TEXT"),
        ("gradcam_path", "TEXT"),
        ("detection_path", "TEXT"),
        ("anomaly_flags", "TEXT"),
    ]:
        try:
            conn.execute(f"ALTER TABLE inference_records ADD COLUMN {_col} {_dtype}")
        except sqlite3.OperationalError:
            logger.debug(f"[Schema] inference_records.{_col} 已存在，跳过迁移")

    # 异常样本池（数据资产层：异常样本归集 + 人工复核 + 训练导出）
    conn.execute("""
        CREATE TABLE IF NOT EXISTS anomaly_pool (
            id            INTEGER PRIMARY KEY AUTOINCREMENT,
            inference_id  INTEGER,
            member_id     INTEGER DEFAULT 1,
            task          TEXT,
            anomaly_type  TEXT,
            auto_label    TEXT,
            human_label   TEXT,
            status        TEXT DEFAULT 'pending',
            review_by     TEXT,
            review_at     TEXT,
            review_note   TEXT,
            exported_to   INTEGER,
            created_at    TEXT
        )
    """)
    conn.execute("CREATE INDEX IF NOT EXISTS idx_anomaly_status ON anomaly_pool(status)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_anomaly_task ON anomaly_pool(task)")

    # 训练集导出批次 + 模型版本（训练闭环出口）
    conn.execute("""
        CREATE TABLE IF NOT EXISTS dataset_exports (
            id           INTEGER PRIMARY KEY AUTOINCREMENT,
            task         TEXT,
            format       TEXT,
            sample_count INTEGER,
            path         TEXT,
            source_ids   TEXT,
            created_at   TEXT
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS model_versions (
            id             INTEGER PRIMARY KEY AUTOINCREMENT,
            task           TEXT,
            version_hash   TEXT,
            weight_path    TEXT,
            train_batch_id INTEGER,
            metrics_json   TEXT,
            deployed_at    TEXT,
            is_active      INTEGER DEFAULT 0
        )
    """)

    # 给旧表添加 detection_summary 列（如果不存在）
    try:
        conn.execute("ALTER TABLE history ADD COLUMN detection_summary TEXT")
    except sqlite3.OperationalError:
        logger.debug("[Schema] history.detection_summary 已存在，跳过迁移")

    # 给旧表添加 member_id 列（如果不存在）
    try:
        conn.execute("ALTER TABLE history ADD COLUMN member_id INTEGER DEFAULT 1")
    except sqlite3.OperationalError:
        logger.debug("[Schema] history.member_id 已存在，跳过迁移")

    # 插入默认成员（如果表为空）
    existing = conn.execute("SELECT COUNT(*) as cnt FROM members").fetchone()
    if existing["cnt"] == 0:
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        conn.execute("""
            INSERT INTO members (id, name, nickname, created_at, updated_at)
            VALUES (1, '我', '默认成员', ?, ?)
        """, (now, now))

    conn.commit()
    conn.close()
    _schema_ready = True



# ============================================================
#  家庭成员
# ============================================================

def get_members() -> list:
    """获取所有家庭成员"""
    init_db()
    conn = _get_conn()
    rows = conn.execute("""
        SELECT m.*, (
            SELECT COUNT(*) FROM history h WHERE h.member_id = m.id AND h.rejected = 0
        ) as record_count
        FROM members m
        ORDER BY m.id ASC
    """).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_member(member_id: int) -> dict:
    """获取单个成员"""
    init_db()
    conn = _get_conn()
    row = conn.execute("SELECT * FROM members WHERE id = ?", (member_id,)).fetchone()
    conn.close()
    return dict(row) if row else None


def add_member(name: str, nickname: str = "", age: int = None,
               gender: str = "", health_focus: str = "") -> dict:
    """添加家庭成员"""
    init_db()
    conn = _get_conn()
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    cursor = conn.execute("""
        INSERT INTO members (name, nickname, age, gender, health_focus, created_at, updated_at)
        VALUES (?, ?, ?, ?, ?, ?, ?)
    """, (name, nickname, age, gender, health_focus, now, now))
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
        WHERE id = ?
    """, (name, nickname, age, gender, health_focus, now, member_id))
    conn.commit()
    conn.close()
    return get_member(member_id)


def delete_member(member_id: int) -> bool:
    """删除成员（不允许删除 id=1 默认成员）"""
    if member_id == 1:
        return False
    init_db()
    conn = _get_conn()
    # 将该成员的历史记录归到默认成员
    conn.execute("UPDATE history SET member_id = 1 WHERE member_id = ?", (member_id,))
    cursor = conn.execute("DELETE FROM members WHERE id = ?", (member_id,))
    conn.commit()
    deleted = cursor.rowcount > 0
    conn.close()
    return deleted


# ============================================================
#  历史记录
# ============================================================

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
            suggestion, constitution, rejected, health_report, detection_summary
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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


def get_history_list(limit: int = 50, member_id: int = None) -> list:
    """获取历史记录列表（最新在前），可按成员筛选"""
    init_db()
    conn = _get_conn()
    if member_id:
        rows = conn.execute("""
            SELECT id, member_id, created_at, image_url,
                   color_name, color_conf,
                   coated_name, coated_conf,
                   crack_name, crack_conf,
                   indent_name, indent_conf,
                   suggestion, constitution, rejected
            FROM history
            WHERE member_id = ?
            ORDER BY created_at DESC
            LIMIT ?
        """, (member_id, limit)).fetchall()
    else:
        rows = conn.execute("""
            SELECT id, member_id, created_at, image_url,
                   color_name, color_conf,
                   coated_name, coated_conf,
                   crack_name, crack_conf,
                   indent_name, indent_conf,
                   suggestion, constitution, rejected
            FROM history
            ORDER BY created_at DESC
            LIMIT ?
        """, (limit,)).fetchall()
    conn.close()
    return [dict(r) for r in rows]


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


def get_trend(limit: int = 20, member_id: int = None) -> list:
    """获取趋势数据（最早在前，用于绘图），可按成员筛选"""
    init_db()
    conn = _get_conn()
    if member_id:
        rows = conn.execute("""
            SELECT id, created_at,
                   color_name, color_raw, color_conf,
                   coated_name, coated_raw, coated_conf,
                   crack_name, crack_raw, crack_conf,
                   indent_name, indent_raw, indent_conf,
                   constitution
            FROM history
            WHERE rejected = 0 AND member_id = ?
            ORDER BY created_at ASC
            LIMIT ?
        """, (member_id, limit)).fetchall()
    else:
        rows = conn.execute("""
            SELECT id, created_at,
                   color_name, color_raw, color_conf,
                   coated_name, coated_raw, coated_conf,
                   crack_name, crack_raw, crack_conf,
                   indent_name, indent_raw, indent_conf,
                   constitution
            FROM history
            WHERE rejected = 0
            ORDER BY created_at ASC
            LIMIT ?
        """, (limit,)).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def delete_history(history_id: int) -> bool:
    """删除一条历史记录"""
    init_db()
    conn = _get_conn()
    cursor = conn.execute("DELETE FROM history WHERE id = ?", (history_id,))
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


# ============================================================
#  舌象特征档案（舌象指纹）
# ============================================================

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


# ============================================================
#  异常样本池（P1：归集 + 查询）
# ============================================================

def get_anomaly_list(status: str = None, task: str = None, limit: int = 100) -> list:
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
        WHERE 1=1
    """
    args = []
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


def get_anomaly_stats() -> dict:
    """异常池统计（按状态、任务分布）"""
    init_db()
    conn = _get_conn()
    by_status = [dict(r) for r in conn.execute(
        "SELECT status, COUNT(*) as cnt FROM anomaly_pool GROUP BY status ORDER BY cnt DESC"
    ).fetchall()]
    by_task = [dict(r) for r in conn.execute(
        "SELECT task, COUNT(*) as cnt FROM anomaly_pool GROUP BY task ORDER BY cnt DESC"
    ).fetchall()]
    total = conn.execute("SELECT COUNT(*) as c FROM anomaly_pool").fetchone()["c"]
    conn.close()
    return {"total": total, "by_status": by_status, "by_task": by_task}


# ============================================================
#  人工标注（P2：回填 + 状态流转）
# ============================================================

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


# ============================================================
#  训练导出 + 模型版本（P3）
# ============================================================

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


# ============================================================
#  数据备份（P5）
# ============================================================

def backup_database(backup_root: str = None) -> str:
    """备份数据库 + 图片到 <data_root>/backup/<timestamp>/，返回备份目录"""
    import os
    import shutil

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    if backup_root is None:
        backup_root = str(settings.data_root / "backup")
    backup_dir = os.path.join(backup_root, ts)
    os.makedirs(backup_dir, exist_ok=True)

    if os.path.exists(str(settings.db_path)):
        shutil.copy2(str(settings.db_path), os.path.join(backup_dir, "tongue_health.db"))
    img_src = str(settings.image_dir)
    if os.path.isdir(img_src):
        shutil.copytree(img_src, os.path.join(backup_dir, "images"), dirs_exist_ok=True)
    return backup_dir
