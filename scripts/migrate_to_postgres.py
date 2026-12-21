#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
SQLite → PostgreSQL 数据迁移脚本（安全版）

将现有 SQLite 数据库中的全部表数据导入 PostgreSQL。
默认 dry-run 预检查模式，需要显式 --execute 才执行写入。

用法:
    # 预检查（默认，不写入任何数据）
    python scripts/migrate_to_postgres.py \
        --sqlite local_data/tongue_health.db \
        --pg-url "postgresql://user:pass@localhost:5432/tongue_health"

    # 实际执行迁移（目标库必须为空，否则拒绝）
    python scripts/migrate_to_postgres.py \
        --sqlite local_data/tongue_health.db \
        --pg-url "postgresql://user:pass@localhost:5432/tongue_health" \
        --execute

    # 强制迁移到非空目标库（跳过非空检查，冲突记录用 ON CONFLICT DO NOTHING 跳过）
    python scripts/migrate_to_postgres.py \
        --sqlite local_data/tongue_health.db \
        --pg-url "postgresql://user:pass@localhost:5432/tongue_health" \
        --execute --force

前置条件:
    1. PostgreSQL 已创建目标数据库（空库即可，表结构由 init_db 自动创建）
    2. 已安装 psycopg[binary] 和 psycopg_pool

安全特性:
    - 源 SQLite 以只读方式打开（mode=ro），杜绝误写源库
    - 默认 dry-run 预检查，不执行任何写入（不建表、不插种子、不重置序列）
    - 非空目标库默认拒绝迁移（--force 可覆盖）
    - 不再清空目标表（已移除 DELETE FROM），改为拒绝非空目标
    - 使用 cursor.executemany 修复 psycopg v3 API（Connection 无 executemany）
    - 覆盖知识库表：knowledge_docs、rule_refs
    - 操作阶段分离：dry_run(只读) → ensure_pg_schema(建表) →
      migrate_table(迁移) → seed_default_data(种子) → 验证 → commit
    - 完整性验证在 commit 之前，验证失败 rollback 全部更改
    - 迁移在单事务中执行，失败自动 rollback
"""
import argparse
import sqlite3
import sys
import logging
import os
from pathlib import Path

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger("migrate")

# 需要迁移的表（顺序：先迁无外键依赖的表）
# 业务表 + 知识库表（knowledge_docs 先于 rule_refs，因 rule_refs.doc_id → knowledge_docs.id）
TABLES = [
    "members",
    "accounts",
    "image_assets",
    "history",
    "inference_records",
    "anomaly_pool",
    "dataset_exports",
    "model_versions",
    # 知识库表
    "knowledge_docs",
    "rule_refs",
]

# 外键关联完整性检查：(子表, 子列, 父表, 父列)
# 迁移后验证：子表中每条记录的子列值（非空）都能在父表找到对应父列
REFERENTIAL_CHECKS = [
    ("members", "account_id", "accounts", "id"),
    ("image_assets", "account_id", "accounts", "id"),
    ("image_assets", "member_id", "members", "id"),
    ("history", "member_id", "members", "id"),
    ("inference_records", "history_id", "history", "id"),
    ("inference_records", "member_id", "members", "id"),
    ("anomaly_pool", "inference_id", "inference_records", "id"),
    ("anomaly_pool", "member_id", "members", "id"),
    ("model_versions", "train_batch_id", "dataset_exports", "id"),
    ("rule_refs", "doc_id", "knowledge_docs", "id"),
]

# 批量插入的批次大小
BATCH_SIZE = 500


# ---------------------------------------------------------------------------
# SQLite 只读连接
# ---------------------------------------------------------------------------
def open_sqlite_readonly(db_path: Path) -> sqlite3.Connection:
    """以只读方式打开 SQLite 数据库（mode=ro），避免误写源库。

    使用 URI 形式 `file:<path>?mode=ro`，SQLite 会在尝试写入时报错。
    """
    # as_posix() 保证 Windows 路径分隔符兼容 URI 格式
    uri = f"file:{db_path.as_posix()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    conn.row_factory = sqlite3.Row
    return conn


# ---------------------------------------------------------------------------
# 元数据查询
# ---------------------------------------------------------------------------
def get_sqlite_tables(sqlite_conn: sqlite3.Connection) -> list:
    """获取 SQLite 中实际存在的表。"""
    rows = sqlite_conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
    ).fetchall()
    return [r[0] for r in rows]


def get_sqlite_columns(sqlite_conn: sqlite3.Connection, table: str) -> list:
    """获取 SQLite 表的列名列表。"""
    return [r[1] for r in sqlite_conn.execute(f"PRAGMA table_info({table})")]


def get_pg_columns(pg_conn, table: str) -> list:
    """获取 PostgreSQL 表的列名列表。"""
    with pg_conn.cursor() as cur:
        cur.execute(
            "SELECT column_name FROM information_schema.columns "
            "WHERE table_schema = 'public' AND table_name = %s "
            "ORDER BY ordinal_position",
            (table,),
        )
        return [r[0] for r in cur.fetchall()]


def get_pg_tables(pg_conn) -> set:
    """获取 PostgreSQL public schema 中实际存在的表。"""
    with pg_conn.cursor() as cur:
        cur.execute(
            "SELECT table_name FROM information_schema.tables "
            "WHERE table_schema = 'public'"
        )
        return {r[0] for r in cur.fetchall()}


def get_sqlite_count(sqlite_conn: sqlite3.Connection, table: str) -> int:
    """获取 SQLite 表行数。"""
    return sqlite_conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]


def get_pg_count(pg_conn, table: str) -> int:
    """获取 PostgreSQL 表行数。"""
    with pg_conn.cursor() as cur:
        cur.execute(f"SELECT COUNT(*) FROM {table}")
        return cur.fetchone()[0]


# ---------------------------------------------------------------------------
# 预检查
# ---------------------------------------------------------------------------
def check_source(sqlite_conn: sqlite3.Connection) -> dict:
    """预检查源 SQLite：返回 {表名: 行数或 None(表不存在)}。"""
    existing = set(get_sqlite_tables(sqlite_conn))
    result = {}
    for table in TABLES:
        if table not in existing:
            logger.warning("[预检查] SQLite 中无表 %s", table)
            result[table] = None
            continue
        result[table] = get_sqlite_count(sqlite_conn, table)
    return result


def check_target(pg_conn) -> dict:
    """预检查目标 PostgreSQL：返回 {表名: 行数或 None(表不存在)}。"""
    existing = get_pg_tables(pg_conn)
    result = {}
    for table in TABLES:
        if table not in existing:
            logger.warning("[预检查] PostgreSQL 中无表 %s", table)
            result[table] = None
            continue
        result[table] = get_pg_count(pg_conn, table)
    return result


def check_column_mapping(sqlite_conn, pg_conn, table: str) -> bool:
    """检查源/目标表的列映射是否匹配（源列必须都存在于目标）。"""
    src_cols = get_sqlite_columns(sqlite_conn, table)
    dst_cols = get_pg_columns(pg_conn, table)
    if not src_cols:
        logger.warning("[预检查] 表 %s 源无列", table)
        return False
    missing = set(src_cols) - set(dst_cols)
    extra = set(dst_cols) - set(src_cols)
    if missing:
        logger.error(
            "[预检查] 表 %s 目标缺少列: %s", table, sorted(missing)
        )
        return False
    if extra:
        logger.warning(
            "[预检查] 表 %s 目标多出列（可接受）: %s", table, sorted(extra)
        )
    return True


def check_source_referential(sqlite_conn: sqlite3.Connection) -> bool:
    """源侧关联完整性预检（仅提示孤儿记录，不阻塞迁移）。"""
    all_ok = True
    for child, col, parent, pcol in REFERENTIAL_CHECKS:
        try:
            orphan = sqlite_conn.execute(
                f"SELECT COUNT(*) FROM {child} c "
                f"WHERE c.{col} IS NOT NULL "
                f"AND NOT EXISTS (SELECT 1 FROM {parent} p WHERE p.{pcol} = c.{col})"
            ).fetchone()[0]
        except sqlite3.Error as exc:
            logger.debug("  跳过源侧 %s.%s 检查: %s", child, col, exc)
            continue
        if orphan > 0:
            logger.warning(
                "  [源侧孤儿] %s.%s → %s.%s: %d 条孤儿记录（将原样迁移）",
                child, col, parent, pcol, orphan,
            )
            all_ok = False
        else:
            logger.info("  %s.%s → %s.%s: OK", child, col, parent, pcol)
    return all_ok


def dry_run(sqlite_conn, pg_conn) -> bool:
    """预检查模式：检查源/目标状态，不执行任何写入。

    严格只读：
      - 不调用 ensure_pg_schema（不建表、不插种子、不重置序列）
      - 只检查源表行数、目标表是否存在/非空、列映射
      - 目标表缺失时列出待创建结构（不实际创建）

    返回 True 表示预检查通过（可安全执行迁移）。
    """
    logger.info("=== Dry-run 预检查（不写入任何数据，不建表，不插种子）===")
    all_ok = True

    # 1. 源表行数
    logger.info("--- 源 SQLite 表行数 ---")
    src_counts = check_source(sqlite_conn)
    total_src = 0
    for table, cnt in src_counts.items():
        if cnt is None:
            continue
        logger.info("  %s: %d 行", table, cnt)
        total_src += cnt
    logger.info("  源合计: %d 行", total_src)

    # 2. 目标表状态
    logger.info("--- 目标 PostgreSQL 表状态 ---")
    dst_counts = check_target(pg_conn)
    missing_targets = []
    non_empty_targets = []
    for table, cnt in dst_counts.items():
        if cnt is None:
            missing_targets.append(table)
            continue
        logger.info("  %s: %d 行", table, cnt)
        if cnt > 0:
            non_empty_targets.append(table)

    # 目标表缺失：列出待创建结构（不实际创建）
    if missing_targets:
        logger.warning(
            "[预检查] 目标缺失表（dry-run 不创建，--execute 模式由 init_db 创建）: %s",
            missing_targets,
        )
        for table in missing_targets:
            logger.info(
                "  待创建: %s（结构由 api.services.db.connection.init_db 定义）",
                table,
            )

    if non_empty_targets:
        logger.warning(
            "[预检查] 目标表非空: %s。"
            "执行迁移会被拒绝，需 --force 覆盖（冲突记录跳过）",
            non_empty_targets,
        )

    # 3. 列映射检查（仅对源和目标都存在的表）
    logger.info("--- 列映射检查 ---")
    for table in TABLES:
        if src_counts.get(table) is None or dst_counts.get(table) is None:
            continue
        if not check_column_mapping(sqlite_conn, pg_conn, table):
            all_ok = False

    # 4. 源侧关联完整性预检
    logger.info("--- 源侧关联完整性预检 ---")
    check_source_referential(sqlite_conn)

    return all_ok


# ---------------------------------------------------------------------------
# 迁移执行
# ---------------------------------------------------------------------------
def migrate_table(sqlite_conn, pg_conn, table: str, on_conflict: bool = False) -> int:
    """迁移单个表，返回迁移行数。

    使用 cursor.executemany 批量插入（psycopg v3 API：Connection 无 executemany）。
    调用方负责事务 commit/rollback。

    Args:
        on_conflict: True 时追加 ON CONFLICT (id) DO NOTHING（用于 --force 模式）。
    """
    columns = get_sqlite_columns(sqlite_conn, table)
    if not columns:
        logger.warning("表 %s 无列，跳过", table)
        return 0

    # 读取 SQLite 数据
    col_list = ", ".join(columns)
    rows = sqlite_conn.execute(f"SELECT {col_list} FROM {table}").fetchall()
    if not rows:
        logger.info("表 %s 为空，跳过", table)
        return 0

    # 构造 INSERT 语句（使用 cursor.executemany，修复 psycopg v3 API）
    placeholders = ", ".join("%s" for _ in columns)
    insert_sql = f"INSERT INTO {table} ({col_list}) VALUES ({placeholders})"
    if on_conflict:
        insert_sql += " ON CONFLICT (id) DO NOTHING"

    total = 0
    with pg_conn.cursor() as cur:
        for i in range(0, len(rows), BATCH_SIZE):
            batch = [tuple(r) for r in rows[i : i + BATCH_SIZE]]
            cur.executemany(insert_sql, batch)
            total += len(batch)

    logger.info("表 %s: 迁移 %d 行", table, total)
    return total


def reset_sequences(pg_conn) -> None:
    """重置所有 SERIAL 序列到当前最大值（调用方负责 commit）。

    对每张表先检查是否存在，避免对 init_db 未建的表（如 knowledge_docs、
    rule_refs 由 knowledge_base 模块单独建）执行 setval 导致事务 aborted。
    """
    with pg_conn.cursor() as cur:
        for table in TABLES:
            try:
                # 先检查表是否存在，不存在则跳过（避免事务 aborted）
                cur.execute(
                    "SELECT to_regclass(%s) IS NOT NULL",
                    (f"public.{table}",),
                )
                if cur.fetchone()[0] is False:
                    logger.debug("表 %s 不存在，跳过序列重置", table)
                    continue
                cur.execute(
                    f"SELECT setval('{table}_id_seq', "
                    f"COALESCE((SELECT MAX(id) FROM {table}), 1))"
                )
            except Exception as exc:
                logger.debug("重置 %s 序列失败: %s", table, exc)


# ---------------------------------------------------------------------------
# 验证
# ---------------------------------------------------------------------------
def verify_row_count(sqlite_conn, pg_conn, table: str) -> bool:
    """验证表行数一致。

    对 PostgreSQL 侧先检查表是否存在，不存在则跳过（knowledge_docs、
    rule_refs 由 knowledge_base 模块单独建，init_db 不建）。
    """
    # 先检查 PG 侧表是否存在
    with pg_conn.cursor() as cur:
        cur.execute("SELECT to_regclass(%s) IS NOT NULL", (f"public.{table}",))
        if cur.fetchone()[0] is False:
            logger.info("表 %s: PostgreSQL 侧不存在，跳过行数验证", table)
            return True
    sqlite_count = get_sqlite_count(sqlite_conn, table)
    pg_count = get_pg_count(pg_conn, table)
    if sqlite_count != pg_count:
        logger.error(
            "表 %s 行数不一致: SQLite=%d, PostgreSQL=%d",
            table, sqlite_count, pg_count,
        )
        return False
    logger.info("表 %s: 行数一致 (%d)", table, sqlite_count)
    return True


def verify_referential_integrity(pg_conn) -> bool:
    """验证 PostgreSQL 目标库的外键关联完整性。

    检查每条子表记录的非空外键值都能在父表找到对应记录。
    对不存在的表（如 knowledge_docs、rule_refs）跳过检查，避免事务 aborted。
    """
    logger.info("--- 关联完整性验证 ---")
    all_ok = True
    for child, col, parent, pcol in REFERENTIAL_CHECKS:
        try:
            # 先检查子表和父表是否存在
            with pg_conn.cursor() as cur:
                cur.execute(
                    "SELECT to_regclass(%s) IS NOT NULL AND to_regclass(%s) IS NOT NULL",
                    (f"public.{child}", f"public.{parent}"),
                )
                if cur.fetchone()[0] is False:
                    logger.info("  跳过 %s.%s → %s.%s: 表不存在", child, col, parent, pcol)
                    continue
                cur.execute(
                    f"SELECT COUNT(*) FROM {child} c "
                    f"WHERE c.{col} IS NOT NULL "
                    f"AND NOT EXISTS (SELECT 1 FROM {parent} p WHERE p.{pcol} = c.{col})"
                )
                orphan = cur.fetchone()[0]
        except Exception as exc:
            logger.warning("  跳过 %s.%s 关联检查: %s", child, col, exc)
            continue
        if orphan > 0:
            logger.error(
                "  [孤儿记录] %s.%s → %s.%s: %d 条子记录在父表中找不到对应",
                child, col, parent, pcol, orphan,
            )
            all_ok = False
        else:
            logger.info("  %s.%s → %s.%s: OK", child, col, parent, pcol)
    return all_ok


# ---------------------------------------------------------------------------
# PostgreSQL 表结构初始化
# ---------------------------------------------------------------------------
def ensure_pg_schema(pg_url: str, pg_conn) -> None:
    """在 PostgreSQL 中创建表结构（通过 init_db，幂等）。

    仅在 --execute 模式调用。dry-run 模式不调用本函数。

    使用 init_db(skip_seed=True) 只建表结构，不插入默认成员种子数据。
    种子数据由 seed_default_data 单独负责，在迁移后按需插入。

    建表作为独立事务提交，不受后续迁移事务影响。
    """
    # 临时设置环境变量让 init_db 使用 PostgreSQL
    os.environ["TONGUE_DB_ENGINE"] = "postgresql"
    os.environ["TONGUE_DB_URL"] = pg_url

    # 重新加载配置和 connection 模块
    import importlib
    import api.config
    importlib.reload(api.config)
    from api.config import settings
    # 手动设置配置
    settings.db_engine = "postgresql"
    settings.db_url = pg_url

    import api.services.db.connection as conn_mod
    importlib.reload(conn_mod)
    # skip_seed=True: 只建表结构，不插入默认成员，避免种子副作用
    conn_mod.init_db(skip_seed=True)
    logger.info("PostgreSQL 表结构已创建（init_db skip_seed=True，无种子数据）")
    pg_conn.commit()


def seed_default_data(pg_conn) -> bool:
    """插入默认成员（如果 members 表为空）。

    仅在 --execute 模式且迁移后 members 表为空时调用。
    调用方负责事务 commit/rollback。

    返回 True 表示插入了默认成员，False 表示跳过（members 非空）。
    """
    with pg_conn.cursor() as cur:
        cur.execute("SELECT COUNT(*) FROM members")
        count = cur.fetchone()[0]
        if count > 0:
            logger.info("members 表非空（%d 行），跳过种子数据插入", count)
            return False

        from datetime import datetime
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        cur.execute(
            "INSERT INTO members (id, name, nickname, created_at, updated_at) "
            "VALUES (1, %s, %s, %s, %s)",
            ("我", "默认成员", now, now),
        )
        # 重置序列，避免后续自增冲突
        cur.execute(
            "SELECT setval('members_id_seq', "
            "COALESCE((SELECT MAX(id) FROM members), 1))"
        )
        logger.info("已插入默认成员（id=1, name='我', nickname='默认成员'）")
        return True


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="将 SQLite 数据安全迁移到 PostgreSQL（默认 dry-run 预检查）"
    )
    parser.add_argument(
        "--sqlite",
        default="local_data/tongue_health.db",
        help="SQLite 数据库路径",
    )
    parser.add_argument(
        "--pg-url",
        required=True,
        help="PostgreSQL 连接 URL，如 postgresql://user:pass@host:5432/dbname",
    )
    # 模式互斥：--dry-run（默认）或 --execute
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--dry-run",
        action="store_true",
        help="预检查模式（默认）：检查源/目标状态，不执行写入",
    )
    mode.add_argument(
        "--execute",
        action="store_true",
        help="执行模式：实际执行迁移（目标库必须为空，否则需 --force）",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="强制迁移到非空目标库（跳过非空检查，冲突记录用 ON CONFLICT DO NOTHING 跳过）",
    )
    args = parser.parse_args()

    sqlite_path = Path(args.sqlite)
    if not sqlite_path.exists():
        logger.error("SQLite 数据库不存在: %s", sqlite_path)
        sys.exit(1)

    try:
        import psycopg  # noqa: F401
    except ImportError:
        logger.error("需要 psycopg: pip install 'psycopg[binary]'")
        sys.exit(1)

    # ---- 连接 SQLite（只读模式，避免误写源库）----
    try:
        sqlite_conn = open_sqlite_readonly(sqlite_path)
    except sqlite3.OperationalError as exc:
        logger.error("无法以只读方式打开 SQLite: %s", exc)
        sys.exit(1)
    logger.info("已连接 SQLite (只读): %s", sqlite_path)

    # ---- 连接 PostgreSQL ----
    pg_conn = psycopg.connect(args.pg_url, autocommit=False)
    logger.info("已连接 PostgreSQL")

    try:
        existing_tables = set(get_sqlite_tables(sqlite_conn))

        # ============ Dry-run 预检查（默认，严格只读）=============
        # 不调用 ensure_pg_schema（不建表、不插种子、不重置序列）
        pre_ok = dry_run(sqlite_conn, pg_conn)

        if not args.execute:
            # 默认 dry-run 模式，不写入
            logger.info(
                "=== Dry-run 完成（未写入任何数据，未建表，未插种子）==="
            )
            if pre_ok:
                logger.info("预检查通过，可使用 --execute 执行迁移")
                sys.exit(0)
            else:
                logger.error("预检查发现问题，请修复后再执行迁移")
                sys.exit(1)

        # ============ Execute 模式：实际迁移 =============
        logger.info("=== Execute 模式：开始迁移 ===")

        # 阶段 1：非空目标库检查（除非 --force）— 必须在建表之前
        # 先检查目标是否已有业务数据，避免建表副作用修改非空目标
        logger.info("--- 阶段 1/4：非空目标检查（建表前）---")
        if not args.force:
            dst_counts_pre = check_target(pg_conn)
            non_empty_pre = [t for t, c in dst_counts_pre.items() if c and c > 0]
            if non_empty_pre:
                logger.error(
                    "目标表非空，拒绝迁移: %s。"
                    "如需强制，请使用 --force（不会清空目标表，"
                    "冲突记录用 ON CONFLICT DO NOTHING 跳过）",
                    non_empty_pre,
                )
                sys.exit(1)
            logger.info("目标库为空（或仅有空表），可以安全迁移")
        else:
            logger.warning(
                "已启用 --force，跳过非空目标库检查；"
                "冲突记录将用 ON CONFLICT (id) DO NOTHING 跳过"
            )

        # 阶段 2：建表（skip_seed=True，不插种子不回填，纯表结构）
        logger.info("--- 阶段 2/4：创建目标表结构 ---")
        ensure_pg_schema(args.pg_url, pg_conn)

        # 阶段 3：单事务迁移所有表，失败自动回滚全部
        logger.info("--- 阶段 3/4：迁移数据 ---")
        total_migrated = 0
        try:
            for table in TABLES:
                if table not in existing_tables:
                    logger.warning("SQLite 中无表 %s，跳过", table)
                    continue
                total_migrated += migrate_table(
                    sqlite_conn, pg_conn, table,
                    on_conflict=args.force,
                )

            # 重置序列（调用方负责 commit）
            reset_sequences(pg_conn)
            logger.info("已重置所有 SERIAL 序列")

            # 阶段 4：完整性验证（在 commit 之前）
            logger.info("--- 阶段 4/4：验证数据完整性（commit 前）---")
            all_ok = True
            for table in TABLES:
                if table not in existing_tables:
                    continue
                if not verify_row_count(sqlite_conn, pg_conn, table):
                    all_ok = False

            if not verify_referential_integrity(pg_conn):
                all_ok = False

            if not all_ok:
                # 验证失败：回滚全部更改，不留部分数据
                pg_conn.rollback()
                logger.error(
                    "=== 验证失败，已回滚全部更改（目标库保持迁移前状态）==="
                )
                sys.exit(1)

            # 验证通过：插入种子数据（仅当 members 表为空且非 --force）
            # 种子数据在验证之后插入，不参与行数验证（源 SQLite 无此记录）
            if not args.force:
                seed_default_data(pg_conn)

            # 验证通过 + 种子完成：提交事务
            pg_conn.commit()
            logger.info("事务已提交")
            logger.info(
                "=== 迁移完成: 共 %d 行，验证通过 ===", total_migrated
            )
        except Exception as exc:
            # 迁移或验证过程中抛异常：回滚全部更改
            pg_conn.rollback()
            logger.error(
                "迁移失败，已回滚全部更改（目标库保持迁移前状态）: %s", exc
            )
            sys.exit(1)
    finally:
        sqlite_conn.close()
        pg_conn.close()


if __name__ == "__main__":
    main()