# -*- coding: utf-8 -*-
"""
数据库连接模块 — 双引擎抽象层（SQLite / PostgreSQL）

根据 settings.db_engine 选择后端：
  - sqlite      : 保持原有 sqlite3 直连逻辑（WAL、Row factory）
  - postgresql  : 使用 psycopg (v3) + psycopg_pool 连接池

通过 DBConnection / DBCursor 包装类自动适配 SQL 方言：
  - 占位符 ? → %s (psycopg)
  - INSERT OR IGNORE → INSERT ... ON CONFLICT DO NOTHING
  - INSERT ... → INSERT ... RETURNING id (自动追加，用于 lastrowid)
  - INTEGER PRIMARY KEY AUTOINCREMENT → SERIAL PRIMARY KEY

向后兼容：db_engine="sqlite" 时行为与原代码完全一致。
"""
import sqlite3
import json
import logging
import contextlib
import re
from datetime import datetime
from pathlib import Path
from typing import Iterator, Any, Sequence

from api.config import settings

logger = logging.getLogger(__name__)

DB_PATH = settings.db_path

# ---------------------------------------------------------------------------
# 引擎选择
# ---------------------------------------------------------------------------
_IS_POSTGRES = settings.db_engine == "postgresql"
_pool = None  # PostgreSQL 连接池（仅 postgresql 模式创建）

if _IS_POSTGRES:
    if not settings.db_url:
        logger.warning(
            "[DB] db_engine=postgresql 但 db_url 为空，回退到 SQLite 模式"
        )
        _IS_POSTGRES = False
    else:
        try:
            import psycopg  # noqa: F401
            from psycopg_pool import ConnectionPool

            _min_size = max(1, settings.db_pool_size)
            _max_size = _min_size + settings.db_pool_max_overflow
            _pool = ConnectionPool(
                conninfo=settings.db_url,
                min_size=_min_size,
                max_size=_max_size,
                kwargs={
                    "autocommit": False,
                    "row_factory": __import__(
                        "psycopg.rows", fromlist=["dict_row"]
                    ).dict_row,
                },
            )
            logger.info(
                "[DB] PostgreSQL 连接池已创建 (min=%d, max=%d)",
                _min_size, _max_size,
            )
        except ImportError as exc:
            raise ImportError(
                "PostgreSQL 模式需要 psycopg[binary] 和 psycopg_pool，"
                "请执行 pip install 'psycopg[binary]' psycopg_pool"
            ) from exc

# 主键类型：PostgreSQL 用 SERIAL，SQLite 用 AUTOINCREMENT
PK_TYPE = "SERIAL PRIMARY KEY" if _IS_POSTGRES else "INTEGER PRIMARY KEY AUTOINCREMENT"

# schema 是否已建（init_db 只真正建表一次，之后走 O(1) 快路径）
_schema_ready = False

# INSERT 语句正则（用于自动追加 RETURNING id）
_INSERT_RE = re.compile(r"^\s*INSERT\s+INTO\s", re.IGNORECASE)
_INSERT_OR_IGNORE_RE = re.compile(
    r"INSERT\s+OR\s+IGNORE\s+INTO", re.IGNORECASE
)


# ---------------------------------------------------------------------------
# SQL 方言适配
# ---------------------------------------------------------------------------
def adapt_sql(sql: str) -> str:
    """将 SQLite 风格的 SQL 适配为当前引擎的语法。

    - PostgreSQL: ? → %s, INSERT OR IGNORE → INSERT ... ON CONFLICT DO NOTHING,
      datetime('now', 'localtime') → CURRENT_TIMESTAMP
    - SQLite: 原样返回
    """
    if not _IS_POSTGRES:
        return sql
    # 占位符
    sql = sql.replace("?", "%s")
    # SQLite 特有的本地时间函数 → PostgreSQL CURRENT_TIMESTAMP
    sql = sql.replace("datetime('now', 'localtime')", "CURRENT_TIMESTAMP")
    # INSERT OR IGNORE → ON CONFLICT DO NOTHING
    if _INSERT_OR_IGNORE_RE.search(sql):
        sql = _INSERT_OR_IGNORE_RE.sub("INSERT INTO", sql)
        sql = sql.rstrip()
        if sql.endswith(";"):
            sql = sql[:-1]
        sql = sql + " ON CONFLICT DO NOTHING"
    return sql


def _adapt_ddl(sql: str) -> str:
    """适配建表 DDL 中的自增主键语法。"""
    if _IS_POSTGRES:
        return sql.replace(
            "INTEGER PRIMARY KEY AUTOINCREMENT", "SERIAL PRIMARY KEY"
        )
    return sql


# ---------------------------------------------------------------------------
# 游标包装器
# ---------------------------------------------------------------------------
class DBCursor:
    """游标包装器，提供跨引擎的 lastrowid / rowcount / fetch 接口。

    PostgreSQL 模式下 lastrowid 由 DBConnection.execute 通过
    自动追加 RETURNING id 并 fetchone 获取后注入。
    """

    def __init__(self, cursor, is_postgres: bool, lastrowid: Any = None):
        self._cursor = cursor
        self._is_postgres = is_postgres
        self._lastrowid = lastrowid

    @property
    def lastrowid(self):
        if self._is_postgres:
            return self._lastrowid
        return self._cursor.lastrowid

    @property
    def rowcount(self):
        return self._cursor.rowcount

    def fetchone(self):
        return self._cursor.fetchone()

    def fetchall(self):
        return self._cursor.fetchall()

    def fetchmany(self, size: int):
        return self._cursor.fetchmany(size)

    def __iter__(self):
        return iter(self._cursor)

    def __getattr__(self, name: str):
        return getattr(self._cursor, name)


# ---------------------------------------------------------------------------
# 连接包装器
# ---------------------------------------------------------------------------
class DBConnection:
    """数据库连接包装器，自动适配 SQL 方言。

    - execute / executemany 自动将 ? 替换为 %s（PostgreSQL）
    - INSERT 语句自动追加 RETURNING id，使 cursor.lastrowid 跨引擎可用
    - INSERT OR IGNORE 自动转换为 ON CONFLICT DO NOTHING
    - 未知属性/方法透传到底层连接（如 backup）
    """

    def __init__(self, conn, is_postgres: bool):
        self._conn = conn
        self._is_postgres = is_postgres

    def execute(self, sql: str, params: Sequence = ()):
        if self._is_postgres:
            sql = adapt_sql(sql)
            # 对单行 INSERT 自动追加 RETURNING id（用于 lastrowid）
            if (
                _INSERT_RE.match(sql)
                and "RETURNING" not in sql.upper()
            ):
                tail = sql.rstrip()
                if tail.endswith(";"):
                    tail = tail[:-1]
                cursor = self._conn.execute(tail + " RETURNING id", params)
                row = cursor.fetchone()
                # psycopg 配置了 dict_row，fetchone 返回字典，用 row["id"] 而非 row[0]
                return DBCursor(
                    cursor, True,
                    lastrowid=row["id"] if row else None,
                )
            cursor = self._conn.execute(sql, params)
            return DBCursor(cursor, True)
        cursor = self._conn.execute(sql, params)
        return DBCursor(cursor, False)

    def executemany(self, sql: str, params_seq):
        if self._is_postgres:
            sql = adapt_sql(sql)
            # psycopg.Connection 没有 executemany 方法，需要通过 cursor 执行
            with self._conn.cursor() as cur:
                cur.executemany(sql, params_seq)
                return cur.rowcount
        return self._conn.executemany(sql, params_seq)

    def commit(self):
        return self._conn.commit()

    def rollback(self):
        return self._conn.rollback()

    def close(self):
        """关闭/归还连接。

        - PostgreSQL: 归还到连接池
        - SQLite: 关闭连接
        """
        if self._is_postgres and _pool is not None:
            _pool.putconn(self._conn)
        else:
            self._conn.close()

    def __enter__(self):
        """支持 ``with conn:`` 事务上下文（与 sqlite3.Connection 行为一致）。"""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """退出上下文：无异常时 commit，有异常时 rollback。"""
        if exc_type is None:
            self.commit()
        else:
            self.rollback()

    @property
    def row_factory(self):
        return self._conn.row_factory

    @row_factory.setter
    def row_factory(self, value):
        self._conn.row_factory = value

    def __getattr__(self, name: str):
        """透传未知属性到底层连接（如 backup、executescript）。"""
        return getattr(self._conn, name)


# ---------------------------------------------------------------------------
# 辅助函数
# ---------------------------------------------------------------------------
def get_last_id(cursor, table: str = "", id_col: str = "id"):
    """获取最后插入行的 ID（跨引擎兼容）。

    - SQLite: 返回 cursor.lastrowid
    - PostgreSQL: 返回 cursor.lastrowid（由 RETURNING id 自动填充）
    """
    return cursor.lastrowid


def _column_exists(conn, table: str, column: str) -> bool:
    """检查表中是否存在某列（跨引擎）。"""
    if _IS_POSTGRES:
        row = conn.execute(
            "SELECT 1 FROM information_schema.columns "
            "WHERE table_name=? AND column_name=?",
            (table, column),
        ).fetchone()
        return row is not None
    else:
        return column in {
            r[1] for r in conn.execute(f"PRAGMA table_info({table})")
        }


def _add_column_if_not_exists(conn, table: str, column_def: str) -> None:
    """幂等添加列。

    column_def 示例: 'account_id INTEGER DEFAULT 1'
    """
    col_name = column_def.split()[0]
    if _column_exists(conn, table, col_name):
        logger.debug(f"[Schema] {table}.{col_name} 已存在，跳过迁移")
        return
    if _IS_POSTGRES:
        conn.execute(
            f"ALTER TABLE {table} ADD COLUMN IF NOT EXISTS {column_def}"
        )
    else:
        try:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {column_def}")
        except sqlite3.OperationalError:
            logger.debug(f"[Schema] {table}.{col_name} 已存在，跳过迁移")


def _reset_sequence(conn, table: str) -> None:
    """重置 PostgreSQL SERIAL 序列到当前最大值（仅 PostgreSQL）。"""
    if not _IS_POSTGRES:
        return
    try:
        conn.execute(
            f"SELECT setval('{table}_id_seq', "
            f"COALESCE((SELECT MAX(id) FROM {table}), 1))"
        )
    except Exception as exc:
        logger.debug(f"[Schema] 重置 {table}_id_seq 序列失败: {exc}")


# ---------------------------------------------------------------------------
# 连接获取
# ---------------------------------------------------------------------------
def _get_conn() -> DBConnection:
    """获取数据库连接。

    - PostgreSQL: 从连接池获取
    - SQLite: 新建连接（WAL + Row factory）
    """
    if _IS_POSTGRES:
        conn = _pool.getconn()
        return DBConnection(conn, True)
    else:
        DB_PATH.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(DB_PATH))
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        return DBConnection(conn, False)


@contextlib.contextmanager
def conn_ctx() -> Iterator[DBConnection]:
    """带自动提交/关闭的连接上下文。

    - 写操作在 with 块结束时自动 commit，异常自动 rollback
    - PostgreSQL: 从连接池借出/归还
    - SQLite: 创建/关闭连接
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


# ---------------------------------------------------------------------------
# 建表
# ---------------------------------------------------------------------------
def init_db(skip_seed: bool = False):
    """初始化数据库表（幂等且带缓存）。

    Args:
        skip_seed: True 时只建表结构，不插入默认成员种子数据。
                   用于迁移脚本等需要空表结构的场景。
    """
    global _schema_ready
    if _schema_ready:
        return
    conn = _get_conn()

    # 成员表
    conn.execute(_adapt_ddl(f"""
        CREATE TABLE IF NOT EXISTS members (
            id           {PK_TYPE},
            name         TEXT NOT NULL DEFAULT '',
            nickname     TEXT DEFAULT '',
            age          INTEGER,
            gender       TEXT DEFAULT '',
            health_focus TEXT DEFAULT '',
            created_at   TEXT,
            updated_at   TEXT
        )
    """))

    # 账号表
    conn.execute(_adapt_ddl(f"""
        CREATE TABLE IF NOT EXISTS accounts (
            id            {PK_TYPE},
            username      TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            created_at    TEXT
        )
    """))

    # 给 accounts 表添加角色和同意记录列（数据权限完善 Phase 4）
    _add_column_if_not_exists(conn, "accounts", "role TEXT NOT NULL DEFAULT 'user'")
    _add_column_if_not_exists(conn, "accounts", "consent_at TEXT")
    _add_column_if_not_exists(conn, "accounts", "consent_version TEXT")
    # 账号管理（任务 ID 26）：账号昵称 + token 版本号（会话失效机制）
    _add_column_if_not_exists(conn, "accounts", "nickname TEXT")
    _add_column_if_not_exists(conn, "accounts", "token_version INTEGER NOT NULL DEFAULT 0")

    # 给旧版 members 表补充账号归属列
    _add_column_if_not_exists(conn, "members", "account_id INTEGER DEFAULT 1")

    if not _column_exists(conn, "members", "is_active"):
        conn.execute(
            "ALTER TABLE members ADD COLUMN is_active INTEGER NOT NULL DEFAULT 1"
        )

    # 图片资产表
    conn.execute(_adapt_ddl(f"""
        CREATE TABLE IF NOT EXISTS image_assets (
            id {PK_TYPE},
            account_id INTEGER NOT NULL,
            member_id INTEGER,
            path TEXT NOT NULL,
            url TEXT UNIQUE NOT NULL,
            kind TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
    """))
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_assets_account ON image_assets(account_id)"
    )

    # 历史记录表
    conn.execute(_adapt_ddl(f"""
        CREATE TABLE IF NOT EXISTS history (
            id              {PK_TYPE},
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
            detection_summary TEXT,
            segmented_url   TEXT,
            gradcam_url     TEXT
        )
    """))

    # 推理快照表
    conn.execute(_adapt_ddl(f"""
        CREATE TABLE IF NOT EXISTS inference_records (
            id              {PK_TYPE},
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
    """))

    # 给旧版 inference_records 表补充新增列
    for _col, _dtype in [
        ("segmented_path", "TEXT"),
        ("gradcam_path", "TEXT"),
        ("detection_path", "TEXT"),
        ("anomaly_flags", "TEXT"),
    ]:
        _add_column_if_not_exists(conn, "inference_records", f"{_col} {_dtype}")

    # 异常样本池
    conn.execute(_adapt_ddl(f"""
        CREATE TABLE IF NOT EXISTS anomaly_pool (
            id            {PK_TYPE},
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
    """))
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_anomaly_status ON anomaly_pool(status)"
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_anomaly_task ON anomaly_pool(task)"
    )

    # 训练集导出批次
    conn.execute(_adapt_ddl(f"""
        CREATE TABLE IF NOT EXISTS dataset_exports (
            id           {PK_TYPE},
            task         TEXT,
            format       TEXT,
            sample_count INTEGER,
            path         TEXT,
            source_ids   TEXT,
            created_at   TEXT
        )
    """))

    # 模型版本表
    conn.execute(_adapt_ddl(f"""
        CREATE TABLE IF NOT EXISTS model_versions (
            id             {PK_TYPE},
            task           TEXT,
            version_hash   TEXT,
            weight_path    TEXT,
            train_batch_id INTEGER,
            metrics_json   TEXT,
            deployed_at    TEXT,
            is_active      INTEGER DEFAULT 0
        )
    """))

    # 给旧表补充列
    _add_column_if_not_exists(conn, "history", "detection_summary TEXT")
    _add_column_if_not_exists(conn, "history", "member_id INTEGER DEFAULT 1")
    # A4 报告需要分割图 / 热力图地址；旧记录为空时报告对应图位整块隐藏
    _add_column_if_not_exists(conn, "history", "segmented_url TEXT")
    _add_column_if_not_exists(conn, "history", "gradcam_url TEXT")

    # 报告草稿（医生修改后按版本留存，原始诊断记录只读）
    conn.execute(_adapt_ddl(f"""
        CREATE TABLE IF NOT EXISTS report_drafts (
            id            {PK_TYPE},
            history_id    INTEGER NOT NULL,
            version       INTEGER NOT NULL,
            fields_json   TEXT NOT NULL,
            editor        TEXT,
            reviewer_name TEXT,
            reviewer_title TEXT,
            signed_at     TEXT,
            created_at    TEXT NOT NULL
        )
    """))
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_report_drafts_history ON report_drafts(history_id)"
    )

    # 插入默认成员（如果表为空且未要求跳过种子）
    if not skip_seed:
        existing = conn.execute(
            "SELECT COUNT(*) as cnt FROM members"
        ).fetchone()
        if existing["cnt"] == 0:
            now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            conn.execute("""
                INSERT INTO members (id, name, nickname, created_at, updated_at)
                VALUES (1, '我', '默认成员', ?, ?)
            """, (now, now))
            # PostgreSQL: 显式插入 id=1 后需重置序列，避免后续自增冲突
            _reset_sequence(conn, "members")

    # 只为有可靠成员关联的旧图片回填所有者；无主临时图片不公开。
    # skip_seed=True 时跳过回填（用于迁移脚本等需要纯空表结构的场景）
    if not skip_seed:
        from api.services.db.assets import migrate_legacy_image_assets
        migrate_legacy_image_assets(conn)

    conn.commit()
    conn.close()
    _schema_ready = True
