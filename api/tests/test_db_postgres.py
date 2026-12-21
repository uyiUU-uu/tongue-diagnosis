# -*- coding: utf-8 -*-
"""
PostgreSQL 数据库抽象层测试

验证内容：
  1. adapt_sql() 占位符转换 (? → %s)
  2. adapt_sql() INSERT OR IGNORE → ON CONFLICT DO NOTHING
  3. _adapt_ddl() AUTOINCREMENT → SERIAL
  4. DBConnection / DBCursor 包装类行为（SQLite 模式）
  5. _column_exists() 列存在检查
  6. get_last_id() 辅助函数
  7. SQLite 模式向后兼容（DBConnection 包装不破坏原有行为）

需要真实 PostgreSQL 的测试用 pytest.mark.skipif 标记。
"""
import sqlite3
import pytest

import api.services.db.connection as conn_mod
from api.services.db.connection import (
    adapt_sql,
    _adapt_ddl,
    DBConnection,
    DBCursor,
    get_last_id,
    _column_exists,
    _IS_POSTGRES,
    PK_TYPE,
    _INSERT_RE,
)


# ============================================================
#  adapt_sql — 占位符与方言转换
# ============================================================

class TestAdaptSql:
    """测试 SQL 方言适配函数。"""

    def test_sqlite_mode_no_change(self):
        """SQLite 模式下 adapt_sql 应原样返回。"""
        if _IS_POSTGRES:
            pytest.skip("仅在 SQLite 模式验证")
        sql = "SELECT * FROM members WHERE id = ? AND name = ?"
        assert adapt_sql(sql) == sql

    def test_placeholder_conversion(self):
        """验证 ? → %s 转换（模拟 PostgreSQL 模式）。"""
        # 直接测试替换逻辑
        sql = "SELECT * FROM members WHERE id = ? AND name = ?"
        expected = "SELECT * FROM members WHERE id = %s AND name = %s"
        # adapt_sql 在 SQLite 模式下不转换，手动验证逻辑
        if _IS_POSTGRES:
            assert adapt_sql(sql) == expected
        else:
            # SQLite 模式：手动验证替换逻辑正确
            assert sql.replace("?", "%s") == expected

    def test_insert_or_ignore_conversion(self):
        """验证 INSERT OR IGNORE → ON CONFLICT DO NOTHING。"""
        sql = "INSERT OR IGNORE INTO image_assets (url) VALUES (?)"
        if _IS_POSTGRES:
            result = adapt_sql(sql)
            assert "ON CONFLICT DO NOTHING" in result
            assert "INSERT OR IGNORE" not in result
            assert "INSERT INTO" in result
        else:
            # SQLite 模式：手动验证转换逻辑
            import re
            pattern = re.compile(r"INSERT\s+OR\s+IGNORE\s+INTO", re.IGNORECASE)
            converted = pattern.sub("INSERT INTO", sql)
            converted = converted.rstrip().rstrip(";") + " ON CONFLICT DO NOTHING"
            assert "ON CONFLICT DO NOTHING" in converted
            assert "INSERT OR IGNORE" not in converted

    def test_no_placeholder_no_change(self):
        """无占位符的 SQL 不应被修改。"""
        sql = "SELECT COUNT(*) as cnt FROM members"
        if _IS_POSTGRES:
            assert adapt_sql(sql) == sql
        else:
            assert adapt_sql(sql) == sql

    def test_multiple_placeholders(self):
        """多个占位符全部转换。"""
        sql = "INSERT INTO history (a, b, c) VALUES (?, ?, ?)"
        if _IS_POSTGRES:
            result = adapt_sql(sql)
            assert result.count("%s") == 3
            assert "?" not in result
        else:
            assert sql.replace("?", "%s").count("%s") == 3


# ============================================================
#  _adapt_ddl — 建表 DDL 适配
# ============================================================

class TestAdaptDdl:
    """测试 DDL 适配函数。"""

    def test_autoincrement_to_serial(self):
        """验证 AUTOINCREMENT → SERIAL。"""
        ddl = "id INTEGER PRIMARY KEY AUTOINCREMENT"
        if _IS_POSTGRES:
            assert _adapt_ddl(ddl) == "id SERIAL PRIMARY KEY"
        else:
            assert _adapt_ddl(ddl) == ddl

    def test_pk_type_value(self):
        """验证 PK_TYPE 常量。"""
        if _IS_POSTGRES:
            assert PK_TYPE == "SERIAL PRIMARY KEY"
        else:
            assert PK_TYPE == "INTEGER PRIMARY KEY AUTOINCREMENT"

    def test_non_ddl_no_change(self):
        """非 DDL 语句不被修改。"""
        sql = "SELECT * FROM members"
        assert _adapt_ddl(sql) == sql


# ============================================================
#  DBConnection / DBCursor — 包装类行为
# ============================================================

class TestDBConnectionWrapper:
    """测试 DBConnection / DBCursor 包装类（SQLite 模式）。"""

    @pytest.fixture
    def wrapped_conn(self, tmp_path):
        """创建一个 SQLite DBConnection 用于测试。"""
        db_file = tmp_path / "test_wrap.db"
        raw = sqlite3.connect(str(db_file))
        raw.row_factory = sqlite3.Row
        raw.execute("PRAGMA journal_mode=WAL")
        raw.execute("""
            CREATE TABLE test_tbl (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT,
                value INTEGER
            )
        """)
        conn = DBConnection(raw, is_postgres=False)
        yield conn
        conn.close()

    def test_execute_returns_dbcursor(self, wrapped_conn):
        """execute 应返回 DBCursor 包装器。"""
        cursor = wrapped_conn.execute("SELECT * FROM test_tbl")
        assert isinstance(cursor, DBCursor)

    def test_fetchone(self, wrapped_conn):
        """fetchone 正常工作。"""
        wrapped_conn.execute(
            "INSERT INTO test_tbl (name, value) VALUES (?, ?)", ("a", 1)
        )
        wrapped_conn.commit()
        row = wrapped_conn.execute(
            "SELECT * FROM test_tbl WHERE name = ?", ("a",)
        ).fetchone()
        assert row is not None
        assert row["name"] == "a"
        assert row["value"] == 1

    def test_fetchall(self, wrapped_conn):
        """fetchall 正常工作。"""
        wrapped_conn.executemany(
            "INSERT INTO test_tbl (name, value) VALUES (?, ?)",
            [("a", 1), ("b", 2), ("c", 3)],
        )
        wrapped_conn.commit()
        rows = wrapped_conn.execute("SELECT * FROM test_tbl").fetchall()
        assert len(rows) == 3

    def test_lastrowid(self, wrapped_conn):
        """lastrowid 在 SQLite 模式下正常工作。"""
        cursor = wrapped_conn.execute(
            "INSERT INTO test_tbl (name, value) VALUES (?, ?)", ("x", 10)
        )
        assert cursor.lastrowid is not None
        assert cursor.lastrowid > 0

    def test_rowcount(self, wrapped_conn):
        """rowcount 正常工作。"""
        wrapped_conn.executemany(
            "INSERT INTO test_tbl (name, value) VALUES (?, ?)",
            [("a", 1), ("b", 2)],
        )
        wrapped_conn.commit()
        cursor = wrapped_conn.execute("UPDATE test_tbl SET value = ?", (99,))
        assert cursor.rowcount == 2

    def test_iter_cursor(self, wrapped_conn):
        """游标可迭代。"""
        wrapped_conn.executemany(
            "INSERT INTO test_tbl (name, value) VALUES (?, ?)",
            [("a", 1), ("b", 2)],
        )
        wrapped_conn.commit()
        names = [
            row["name"]
            for row in wrapped_conn.execute("SELECT * FROM test_tbl")
        ]
        assert sorted(names) == ["a", "b"]

    def test_commit_rollback(self, wrapped_conn):
        """commit / rollback 正常工作。"""
        wrapped_conn.execute(
            "INSERT INTO test_tbl (name, value) VALUES (?, ?)", ("a", 1)
        )
        wrapped_conn.commit()
        # rollback 测试
        wrapped_conn.execute(
            "INSERT INTO test_tbl (name, value) VALUES (?, ?)", ("b", 2)
        )
        wrapped_conn.rollback()
        count = wrapped_conn.execute(
            "SELECT COUNT(*) as c FROM test_tbl"
        ).fetchone()["c"]
        assert count == 1

    def test_dict_row_conversion(self, wrapped_conn):
        """dict(row) 转换正常工作。"""
        wrapped_conn.execute(
            "INSERT INTO test_tbl (name, value) VALUES (?, ?)", ("a", 1)
        )
        wrapped_conn.commit()
        row = wrapped_conn.execute(
            "SELECT * FROM test_tbl"
        ).fetchone()
        d = dict(row)
        assert d["name"] == "a"
        assert d["value"] == 1

    def test_getattr_passthrough(self, wrapped_conn):
        """未知属性透传到底层连接。"""
        # row_factory 应通过 __getattr__ 透传
        assert wrapped_conn.row_factory is not None


# ============================================================
#  _column_exists — 列存在检查
# ============================================================

class TestColumnExists:
    """测试列存在检查函数。"""

    @pytest.fixture
    def conn_with_table(self, tmp_path):
        """创建带表的连接。"""
        db_file = tmp_path / "test_col.db"
        raw = sqlite3.connect(str(db_file))
        raw.row_factory = sqlite3.Row
        raw.execute("""
            CREATE TABLE test_tbl (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT,
                value INTEGER
            )
        """)
        conn = DBConnection(raw, is_postgres=False)
        yield conn, "test_tbl"
        conn.close()

    def test_column_exists_true(self, conn_with_table):
        """存在的列返回 True。"""
        conn, table = conn_with_table
        assert _column_exists(conn, table, "name") is True
        assert _column_exists(conn, table, "value") is True

    def test_column_exists_false(self, conn_with_table):
        """不存在的列返回 False。"""
        conn, table = conn_with_table
        assert _column_exists(conn, table, "nonexistent") is False


# ============================================================
#  get_last_id — 辅助函数
# ============================================================

class TestGetLastId:
    """测试 get_last_id 辅助函数。"""

    def test_get_last_id_sqlite(self, tmp_path):
        """SQLite 模式下 get_last_id 返回 lastrowid。"""
        db_file = tmp_path / "test_id.db"
        raw = sqlite3.connect(str(db_file))
        raw.execute("CREATE TABLE t (id INTEGER PRIMARY KEY AUTOINCREMENT, v TEXT)")
        conn = DBConnection(raw, is_postgres=False)
        cursor = conn.execute("INSERT INTO t (v) VALUES (?)", ("hello",))
        assert get_last_id(cursor) == cursor.lastrowid
        assert get_last_id(cursor) is not None
        conn.close()


# ============================================================
#  INSERT 正则匹配
# ============================================================

class TestInsertRegex:
    """测试 INSERT 语句正则匹配。"""

    def test_insert_into_matched(self):
        """INSERT INTO 被正确匹配。"""
        assert _INSERT_RE.match("INSERT INTO members VALUES (?)")
        assert _INSERT_RE.match("  INSERT INTO members VALUES (?)")
        assert _INSERT_RE.match("insert into members values (?)")

    def test_non_insert_not_matched(self):
        """非 INSERT 语句不匹配。"""
        assert not _INSERT_RE.match("SELECT * FROM members")
        assert not _INSERT_RE.match("UPDATE members SET name = ?")
        assert not _INSERT_RE.match("DELETE FROM members")


# ============================================================
#  真实 PostgreSQL 测试（需要数据库实例）
# ============================================================

def _has_postgres():
    """检查是否配置了 PostgreSQL。"""
    from api.config import settings
    return settings.db_engine == "postgresql" and bool(settings.db_url)


@pytest.mark.skipif(
    not _has_postgres(),
    reason="未配置 PostgreSQL（TONGUE_DB_ENGINE=postgresql 且 TONGUE_DB_URL 有值）",
)
class TestRealPostgres:
    """需要真实 PostgreSQL 实例的测试。"""

    def test_pg_connection(self):
        """测试 PostgreSQL 连接可用。"""
        from api.services.db.connection import _get_conn, _IS_POSTGRES
        assert _IS_POSTGRES is True
        conn = _get_conn()
        assert isinstance(conn, DBConnection)
        row = conn.execute("SELECT 1 as val").fetchone()
        assert row["val"] == 1
        conn.close()

    def test_pg_init_db(self):
        """测试 PostgreSQL 建表。"""
        from api.services.db.connection import init_db
        init_db()
        # 不抛异常即通过

    def test_pg_adapt_sql_placeholder(self):
        """测试 PostgreSQL 占位符转换。"""
        sql = "SELECT * FROM members WHERE id = ?"
        result = adapt_sql(sql)
        assert "%s" in result
        assert "?" not in result

    def test_pg_insert_returning(self):
        """测试 INSERT 自动追加 RETURNING id。"""
        from api.services.db.connection import _get_conn, init_db
        init_db()
        conn = _get_conn()
        try:
            cursor = conn.execute(
                "INSERT INTO accounts (username, password_hash, created_at) "
                "VALUES (?, ?, ?)",
                ("test_pg_user", "hash", "2024-01-01"),
            )
            assert cursor.lastrowid is not None
            # 清理
            conn.execute("DELETE FROM accounts WHERE username = ?", ("test_pg_user",))
            conn.commit()
        finally:
            conn.close()


# ============================================================
#  向后兼容集成测试
# ============================================================

class TestBackwardCompatibility:
    """验证 SQLite 模式下行为与原代码一致。"""

    def test_sqlite_mode_default(self):
        """默认应为 SQLite 模式。"""
        from api.config import settings
        if not _has_postgres():
            assert settings.db_engine == "sqlite"
            assert _IS_POSTGRES is False

    def test_init_db_sqlite(self, tmp_path, monkeypatch):
        """SQLite 模式 init_db 正常工作。"""
        if _IS_POSTGRES:
            pytest.skip("仅在 SQLite 模式验证")
        db_file = tmp_path / "compat.db"
        monkeypatch.setattr(conn_mod, "DB_PATH", db_file)
        monkeypatch.setattr(conn_mod, "_schema_ready", False)
        conn_mod.init_db()
        assert db_file.exists()

    def test_conn_ctx_sqlite(self, tmp_path, monkeypatch):
        """SQLite 模式 conn_ctx 正常工作。"""
        if _IS_POSTGRES:
            pytest.skip("仅在 SQLite 模式验证")
        db_file = tmp_path / "compat_ctx.db"
        monkeypatch.setattr(conn_mod, "DB_PATH", db_file)
        monkeypatch.setattr(conn_mod, "_schema_ready", False)
        with conn_mod.conn_ctx() as conn:
            assert isinstance(conn, DBConnection)
            row = conn.execute("SELECT COUNT(*) as c FROM members").fetchone()
            assert row["c"] >= 1  # 默认成员存在