# -*- coding: utf-8 -*-
"""
PostgreSQL 备份/恢复测试 (api/services/db/backup.py)

测试分层：
  1. 纯函数单元测试：URL 解析、脱敏、连接参数构造（不依赖真实 PG）
  2. mock subprocess.run：验证 pg_dump / psql 调用逻辑、参数、环境变量、错误处理
  3. 集成测试（需要真实 PostgreSQL，skipif 标记）：
     合成记录 → pg_dump 备份 → psql 恢复到专用测试库 → 比较数据完整性

凭据安全验证：
  - 密码不出现在命令行 argv
  - 密码不出现在日志/返回值
  - PGPASSWORD 通过环境变量传入子进程
"""
import os
import subprocess
import sqlite3
from datetime import datetime
from pathlib import Path
from unittest.mock import patch, MagicMock

import pytest

import api.services.db.backup as backup_mod
from api.services.db.backup import (
    _parse_pg_url,
    _safe_pg_url,
    _pg_connect_args,
    _pg_env,
    _backup_postgres,
    _backup_sqlite,
    restore_db,
    backup_db_only,
    backup_database,
    _normalize_pg_url,
)
from api.config import settings


# ============================================================
#  纯函数：URL 解析与脱敏
# ============================================================

class TestPgUrlParsing:
    """PostgreSQL URL 解析与脱敏。"""

    def test_parse_full_url(self):
        info = _parse_pg_url("postgresql://user:secret@host:5432/mydb")
        assert info["user"] == "user"
        assert info["password"] == "secret"
        assert info["host"] == "host"
        assert info["port"] == "5432"
        assert info["dbname"] == "mydb"

    def test_parse_url_no_password(self):
        info = _parse_pg_url("postgresql://user@host:5432/mydb")
        assert info["password"] == ""
        assert info["user"] == "user"

    def test_parse_url_default_port(self):
        info = _parse_pg_url("postgresql://user:pass@host/mydb")
        assert info["port"] == "5432"

    def test_parse_url_postgres_scheme(self):
        info = _parse_pg_url("postgres://user:pass@host:5432/mydb")
        assert info["dbname"] == "mydb"

    def test_parse_empty_url_raises(self):
        with pytest.raises(ValueError):
            _parse_pg_url("")

    def test_parse_wrong_scheme_raises(self):
        with pytest.raises(ValueError):
            _parse_pg_url("mysql://user:pass@host/db")

    def test_parse_missing_host_raises(self):
        with pytest.raises(ValueError):
            _parse_pg_url("postgresql://user:pass@/mydb")

    def test_parse_missing_dbname_raises(self):
        with pytest.raises(ValueError):
            _parse_pg_url("postgresql://user:pass@host:5432/")


class TestSafePgUrl:
    """URL 脱敏 — 密码不得出现在输出中。"""

    def test_password_masked(self):
        safe = _safe_pg_url("postgresql://user:secret@host:5432/mydb")
        assert "secret" not in safe
        assert "***" in safe
        assert "user" in safe
        assert "host" in safe
        assert "mydb" in safe

    def test_no_password_unchanged(self):
        url = "postgresql://user@host:5432/mydb"
        assert _safe_pg_url(url) == url

    def test_empty_url(self):
        assert _safe_pg_url("") == ""


class TestPgConnectArgs:
    """pg_dump / psql 连接参数 — 密码不得出现在 argv 中。"""

    def test_args_no_password(self, monkeypatch):
        monkeypatch.setattr(settings, "db_url", "postgresql://user:secret@host:5432/mydb")
        args = _pg_connect_args()
        # 拼接成字符串检查密码不泄漏
        joined = " ".join(args)
        assert "secret" not in joined
        assert "--dbname" in args
        assert "mydb" in joined
        assert "host" in joined

    def test_args_no_user(self, monkeypatch):
        monkeypatch.setattr(settings, "db_url", "postgresql://host:5432/mydb")
        args = _pg_connect_args()
        joined = " ".join(args)
        assert "mydb" in joined

    def test_args_empty_url_raises(self, monkeypatch):
        monkeypatch.setattr(settings, "db_url", None)
        with pytest.raises(ValueError):
            _pg_connect_args()


class TestPgEnv:
    """PGPASSWORD 环境变量注入。"""

    def test_password_in_env(self, monkeypatch):
        monkeypatch.setattr(settings, "db_url", "postgresql://user:secret@host:5432/mydb")
        env = _pg_env()
        assert env["PGPASSWORD"] == "secret"

    def test_no_password_no_env_key(self, monkeypatch):
        monkeypatch.setattr(settings, "db_url", "postgresql://user@host:5432/mydb")
        # 清理可能继承的环境
        monkeypatch.delenv("PGPASSWORD", raising=False)
        env = _pg_env()
        assert "PGPASSWORD" not in env or env["PGPASSWORD"] == ""

    def test_env_inherits_os_environ(self, monkeypatch):
        monkeypatch.setattr(settings, "db_url", "postgresql://user:pass@host:5432/mydb")
        monkeypatch.setenv("MY_TEST_VAR", "hello")
        env = _pg_env()
        assert env["MY_TEST_VAR"] == "hello"


class TestNormalizePgUrl:
    """URL 规范化用于相等比较。"""

    def test_same_url_equal(self):
        u1 = "postgresql://user:pass1@host:5432/mydb"
        u2 = "postgresql://user:pass2@host:5432/mydb"
        # 不同密码但规范化后相等（用于检测目标库是否等于源库）
        assert _normalize_pg_url(u1) == _normalize_pg_url(u2)

    def test_different_db_not_equal(self):
        u1 = "postgresql://user:pass@host:5432/db1"
        u2 = "postgresql://user:pass@host:5432/db2"
        assert _normalize_pg_url(u1) != _normalize_pg_url(u2)


# ============================================================
#  _backup_postgres — mock subprocess.run
# ============================================================

@pytest.fixture
def pg_mode(monkeypatch):
    """强制进入 PostgreSQL 模式，并配置 db_url。"""
    monkeypatch.setattr(backup_mod, "_IS_POSTGRES", True)
    monkeypatch.setattr(settings, "db_url", "postgresql://testuser:testpass@localhost:5432/testdb")
    yield


class TestBackupPostgresMocked:
    """mock subprocess.run 验证 pg_dump 调用逻辑。"""

    def test_pg_dump_called_with_correct_args(self, pg_mode, tmp_path):
        """验证 pg_dump 命令包含 --format plain 和 --file。"""
        dst = tmp_path / "backup.sql"

        def fake_run(cmd, env, capture_output, text, timeout):
            # cmd 形如 ['pg_dump', '--dbname', '...', '--format', 'plain', '--file', '...']
            assert cmd[0] == "pg_dump"
            assert "--format" in cmd
            assert "plain" in cmd
            assert "--file" in cmd
            file_idx = cmd.index("--file")
            # 写一个合法的 SQL 备份文件
            Path(cmd[file_idx + 1]).write_text(
                "-- backup\nCREATE TABLE members (id SERIAL PRIMARY KEY);\n"
                "COPY members (id) FROM stdin;\n1\n\\.\n",
                encoding="utf-8",
            )
            return MagicMock(returncode=0, stderr="", stdout="")

        with patch("api.services.db.backup.subprocess.run", side_effect=fake_run) as mock_run:
            _backup_postgres(dst)
        assert mock_run.called
        assert dst.exists()
        assert dst.stat().st_size > 0

    def test_password_not_in_argv(self, pg_mode, tmp_path):
        """密码不得出现在 subprocess.run 的 cmd 参数中。"""
        dst = tmp_path / "backup.sql"
        captured_cmd = []

        def fake_run(cmd, env, capture_output, text, timeout):
            captured_cmd.extend(cmd)
            Path(cmd[cmd.index("--file") + 1]).write_text(
                "CREATE TABLE t (id SERIAL PRIMARY KEY);\n", encoding="utf-8"
            )
            return MagicMock(returncode=0, stderr="", stdout="")

        with patch("api.services.db.backup.subprocess.run", side_effect=fake_run):
            _backup_postgres(dst)

        joined = " ".join(captured_cmd)
        assert "testpass" not in joined

    def test_password_in_env(self, pg_mode, tmp_path):
        """PGPASSWORD 应通过环境变量传入。"""
        dst = tmp_path / "backup.sql"
        captured_env = {}

        def fake_run(cmd, env, capture_output, text, timeout):
            captured_env.update(env)
            Path(cmd[cmd.index("--file") + 1]).write_text(
                "CREATE TABLE t (id SERIAL PRIMARY KEY);\n", encoding="utf-8"
            )
            return MagicMock(returncode=0, stderr="", stdout="")

        with patch("api.services.db.backup.subprocess.run", side_effect=fake_run):
            _backup_postgres(dst)

        assert captured_env.get("PGPASSWORD") == "testpass"

    def test_pg_dump_failure_raises(self, pg_mode, tmp_path):
        """pg_dump 返回非零时应抛错且不留下空文件。"""
        dst = tmp_path / "backup.sql"

        def fake_run(cmd, env, capture_output, text, timeout):
            # 写一个空文件模拟 pg_dump 失败
            Path(cmd[cmd.index("--file") + 1]).write_text("", encoding="utf-8")
            return MagicMock(returncode=1, stderr="connection refused", stdout="")

        with patch("api.services.db.backup.subprocess.run", side_effect=fake_run):
            with pytest.raises(RuntimeError, match="pg_dump 失败"):
                _backup_postgres(dst)
        assert not dst.exists()

    def test_empty_backup_raises(self, pg_mode, tmp_path):
        """pg_dump 返回 0 但文件为空时也应抛错。"""
        dst = tmp_path / "backup.sql"

        def fake_run(cmd, env, capture_output, text, timeout):
            Path(cmd[cmd.index("--file") + 1]).write_text("", encoding="utf-8")
            return MagicMock(returncode=0, stderr="", stdout="")

        with patch("api.services.db.backup.subprocess.run", side_effect=fake_run):
            with pytest.raises(RuntimeError, match="为空"):
                _backup_postgres(dst)
        assert not dst.exists()

    def test_invalid_content_raises(self, pg_mode, tmp_path):
        """备份文件缺少 CREATE TABLE / COPY / INSERT 时抛错。"""
        dst = tmp_path / "backup.sql"

        def fake_run(cmd, env, capture_output, text, timeout):
            Path(cmd[cmd.index("--file") + 1]).write_text(
                "-- this is not a valid backup\n-- just comments\n",
                encoding="utf-8",
            )
            return MagicMock(returncode=0, stderr="", stdout="")

        with patch("api.services.db.backup.subprocess.run", side_effect=fake_run):
            with pytest.raises(RuntimeError, match="缺少"):
                _backup_postgres(dst)

    def test_pg_dump_not_found(self, pg_mode, tmp_path):
        """pg_dump 不在 PATH 中时抛出明确错误。"""
        dst = tmp_path / "backup.sql"

        def fake_run(cmd, env, capture_output, text, timeout):
            raise FileNotFoundError("pg_dump not found")

        with patch("api.services.db.backup.subprocess.run", side_effect=fake_run):
            with pytest.raises(RuntimeError, match="pg_dump 未找到"):
                _backup_postgres(dst)

    def test_pg_dump_timeout(self, pg_mode, tmp_path):
        """pg_dump 超时时抛出明确错误。"""
        dst = tmp_path / "backup.sql"

        def fake_run(cmd, env, capture_output, text, timeout):
            raise subprocess.TimeoutExpired(cmd, timeout)

        with patch("api.services.db.backup.subprocess.run", side_effect=fake_run):
            with pytest.raises(RuntimeError, match="超时"):
                _backup_postgres(dst)

    def test_not_pg_mode_raises(self, monkeypatch, tmp_path):
        """非 PG 模式调用 _backup_postgres 应抛 NotImplementedError。"""
        monkeypatch.setattr(backup_mod, "_IS_POSTGRES", False)
        with pytest.raises(NotImplementedError):
            _backup_postgres(tmp_path / "x.sql")

    def test_no_db_url_raises(self, monkeypatch, tmp_path):
        """PG 模式但 db_url 为空时应抛错。"""
        monkeypatch.setattr(backup_mod, "_IS_POSTGRES", True)
        monkeypatch.setattr(settings, "db_url", None)
        with pytest.raises(ValueError):
            _backup_postgres(tmp_path / "x.sql")


# ============================================================
#  restore_db — mock subprocess.run
# ============================================================

class TestRestoreDbMocked:
    """mock subprocess.run 验证 psql 恢复逻辑。"""

    def test_restore_refuses_production_db(self, pg_mode, tmp_path):
        """恢复到与生产库相同 URL 时应拒绝。"""
        backup = tmp_path / "backup.sql"
        backup.write_text("CREATE TABLE t (id SERIAL PRIMARY KEY);\n", encoding="utf-8")
        with pytest.raises(ValueError, match="拒绝恢复"):
            restore_db(str(backup), "postgresql://testuser:testpass@localhost:5432/testdb")

    def test_restore_refuses_same_db_different_password(self, pg_mode, tmp_path):
        """即使密码不同，相同 host+port+dbname 仍视为同一库，拒绝恢复。"""
        backup = tmp_path / "backup.sql"
        backup.write_text("CREATE TABLE t (id SERIAL PRIMARY KEY);\n", encoding="utf-8")
        with pytest.raises(ValueError, match="拒绝恢复"):
            restore_db(str(backup), "postgresql://testuser:otherpass@localhost:5432/testdb")

    def test_restore_missing_file_raises(self, pg_mode, tmp_path):
        with pytest.raises(FileNotFoundError):
            restore_db(str(tmp_path / "nonexistent.sql"), "postgresql://u:p@h:5432/other")

    def test_restore_empty_file_raises(self, pg_mode, tmp_path):
        backup = tmp_path / "empty.sql"
        backup.write_text("")
        with pytest.raises(RuntimeError, match="为空"):
            restore_db(str(backup), "postgresql://u:p@h:5432/other")

    def test_restore_empty_target_url_raises(self, pg_mode, tmp_path):
        backup = tmp_path / "backup.sql"
        backup.write_text("CREATE TABLE t ();\n")
        with pytest.raises(ValueError):
            restore_db(str(backup), "")

    def test_restore_password_not_in_argv(self, pg_mode, tmp_path):
        """psql 命令行不得包含密码。"""
        backup = tmp_path / "backup.sql"
        backup.write_text("CREATE TABLE t (id SERIAL PRIMARY KEY);\n", encoding="utf-8")
        captured_cmd = []

        def fake_run(cmd, env, capture_output, text, timeout):
            captured_cmd.extend(cmd)
            return MagicMock(returncode=0, stderr="", stdout="")

        # mock _verify_restore 避免真实连接
        with patch("api.services.db.backup.subprocess.run", side_effect=fake_run), \
             patch("api.services.db.backup._verify_restore", return_value={"tables": 1, "total_rows": 0}):
            restore_db(str(backup), "postgresql://u:targetpass@h:5432/restore_db")

        joined = " ".join(captured_cmd)
        assert "targetpass" not in joined

    def test_restore_password_in_env(self, pg_mode, tmp_path):
        """目标库密码通过 PGPASSWORD 传入。"""
        backup = tmp_path / "backup.sql"
        backup.write_text("CREATE TABLE t (id SERIAL PRIMARY KEY);\n", encoding="utf-8")
        captured_env = {}

        def fake_run(cmd, env, capture_output, text, timeout):
            captured_env.update(env)
            return MagicMock(returncode=0, stderr="", stdout="")

        with patch("api.services.db.backup.subprocess.run", side_effect=fake_run), \
             patch("api.services.db.backup._verify_restore", return_value={"tables": 1, "total_rows": 0}):
            restore_db(str(backup), "postgresql://u:targetpass@h:5432/restore_db")

        assert captured_env.get("PGPASSWORD") == "targetpass"

    def test_restore_psql_failure_raises(self, pg_mode, tmp_path):
        """psql 返回非零时抛错。"""
        backup = tmp_path / "backup.sql"
        backup.write_text("CREATE TABLE t (id SERIAL PRIMARY KEY);\n", encoding="utf-8")

        def fake_run(cmd, env, capture_output, text, timeout):
            return MagicMock(returncode=1, stderr="database does not exist", stdout="")

        with patch("api.services.db.backup.subprocess.run", side_effect=fake_run):
            with pytest.raises(RuntimeError, match="psql 恢复失败"):
                restore_db(str(backup), "postgresql://u:p@h:5432/nonexistent_db")

    def test_restore_psql_not_found(self, pg_mode, tmp_path):
        backup = tmp_path / "backup.sql"
        backup.write_text("CREATE TABLE t (id SERIAL PRIMARY KEY);\n", encoding="utf-8")

        def fake_run(cmd, env, capture_output, text, timeout):
            raise FileNotFoundError("psql not found")

        with patch("api.services.db.backup.subprocess.run", side_effect=fake_run):
            with pytest.raises(RuntimeError, match="psql 未找到"):
                restore_db(str(backup), "postgresql://u:p@h:5432/other")

    def test_restore_success_returns_verify_result(self, pg_mode, tmp_path):
        """恢复成功后返回 _verify_restore 的结果。"""
        backup = tmp_path / "backup.sql"
        backup.write_text("CREATE TABLE t (id SERIAL PRIMARY KEY);\n", encoding="utf-8")

        def fake_run(cmd, env, capture_output, text, timeout):
            return MagicMock(returncode=0, stderr="", stdout="")

        expected = {"tables": 5, "total_rows": 42}
        with patch("api.services.db.backup.subprocess.run", side_effect=fake_run), \
             patch("api.services.db.backup._verify_restore", return_value=expected) as mock_verify:
            result = restore_db(str(backup), "postgresql://u:p@h:5432/restore_db")

        assert result == expected
        mock_verify.assert_called_once()


# ============================================================
#  backup_db_only / backup_database — PG 模式入口
# ============================================================

class TestBackupEntryPgMode:
    """验证 PG 模式下 backup_db_only / backup_database 走 _backup_postgres。"""

    def test_backup_db_only_pg_writes_sql(self, pg_mode, tmp_path):
        """PG 模式下 backup_db_only 生成 .sql 文件。"""
        backup_root = tmp_path / "backups"

        def fake_run(cmd, env, capture_output, text, timeout):
            Path(cmd[cmd.index("--file") + 1]).write_text(
                "CREATE TABLE members (id SERIAL PRIMARY KEY);\nCOPY members (id) FROM stdin;\n1\n\\.\n",
                encoding="utf-8",
            )
            return MagicMock(returncode=0, stderr="", stdout="")

        with patch("api.services.db.backup.subprocess.run", side_effect=fake_run):
            path = backup_db_only(str(backup_root), keep=3)

        assert path.endswith(".sql")
        assert "db_" in Path(path).name
        assert Path(path).exists()
        assert Path(path).stat().st_size > 0

    def test_backup_db_only_pg_keep_limit(self, pg_mode, tmp_path, monkeypatch):
        """PG 模式下 keep 限制生效。"""
        backup_root = tmp_path / "backups"
        backup_root.mkdir()

        def fake_run(cmd, env, capture_output, text, timeout):
            Path(cmd[cmd.index("--file") + 1]).write_text(
                "CREATE TABLE t (id SERIAL PRIMARY KEY);\n", encoding="utf-8"
            )
            return MagicMock(returncode=0, stderr="", stdout="")

        # 用递增时间戳避免同秒冲突，同时验证 keep 清理逻辑
        counter = {"i": 0}
        real_datetime = backup_mod.datetime

        class FakeDatetime:
            @classmethod
            def now(cls):
                counter["i"] += 1
                return real_datetime(2026, 1, 1, 0, 0, counter["i"])

        monkeypatch.setattr(backup_mod, "datetime", FakeDatetime)

        with patch("api.services.db.backup.subprocess.run", side_effect=fake_run):
            for _ in range(5):
                backup_db_only(str(backup_root), keep=2)

        sql_files = list(backup_root.glob("db_*.sql"))
        assert len(sql_files) == 2  # keep=2

    def test_backup_database_pg_writes_sql(self, pg_mode, tmp_path):
        """PG 模式下 backup_database 生成 tongue_health.sql。"""
        backup_root = tmp_path / "backups"

        def fake_run(cmd, env, capture_output, text, timeout):
            Path(cmd[cmd.index("--file") + 1]).write_text(
                "CREATE TABLE members (id SERIAL PRIMARY KEY);\nCOPY members (id) FROM stdin;\n1\n\\.\n",
                encoding="utf-8",
            )
            return MagicMock(returncode=0, stderr="", stdout="")

        with patch("api.services.db.backup.subprocess.run", side_effect=fake_run):
            backup_dir = backup_database(str(backup_root))

        sql_file = Path(backup_dir) / "tongue_health.sql"
        assert sql_file.exists()
        assert sql_file.stat().st_size > 0


# ============================================================
#  SQLite 模式回归 — 确保不破坏原有行为
# ============================================================

class TestSqliteModeRegression:
    """SQLite 模式下 backup_db_only / backup_database 行为不变。"""

    def test_backup_sqlite_raises_in_pg_mode(self, monkeypatch, tmp_path):
        """PG 模式下 _backup_sqlite 应抛 NotImplementedError。"""
        monkeypatch.setattr(backup_mod, "_IS_POSTGRES", True)
        with pytest.raises(NotImplementedError):
            _backup_sqlite(tmp_path / "x.db")

    def test_backup_db_only_sqlite(self, tmp_path, monkeypatch):
        """SQLite 模式下 backup_db_only 生成 .db 文件。"""
        import api.services.db.connection as conn_mod
        db_file = tmp_path / "src.db"
        monkeypatch.setattr(conn_mod, "DB_PATH", db_file)
        monkeypatch.setattr(conn_mod, "_schema_ready", False)
        monkeypatch.setattr(backup_mod, "_IS_POSTGRES", False)
        # 建一张表写一条数据
        from api.services.db.connection import init_db
        init_db()
        backup_root = tmp_path / "backups"
        path = backup_db_only(str(backup_root), keep=3)
        assert path.endswith(".db")
        assert Path(path).exists()


# ============================================================
#  真实 PostgreSQL 集成测试（需要 PG 实例 + pg_dump + psql）
# ============================================================

def _has_postgres():
    """检查是否配置了 PostgreSQL 且 pg_dump/psql 可用。"""
    if settings.db_engine != "postgresql" or not settings.db_url:
        return False
    for tool in ("pg_dump", "psql"):
        try:
            subprocess.run([tool, "--version"], capture_output=True, timeout=5)
        except (FileNotFoundError, subprocess.TimeoutExpired):
            return False
    return True


def _has_psycopg():
    try:
        import psycopg  # noqa: F401
        return True
    except ImportError:
        return False


@pytest.mark.skipif(
    not (_has_postgres() and _has_psycopg()),
    reason="需要真实 PostgreSQL + pg_dump + psql + psycopg",
)
class TestRealPostgresBackupRestore:
    """真实 PostgreSQL 备份→恢复→比较 端到端测试。

    流程：
      1. 在生产库写入合成记录（知识文档、角色、关联数据）
      2. pg_dump 备份
      3. 创建专用恢复测试库（命名 tongue_restore_test_<ts>）
      4. psql 恢复到测试库
      5. 连接测试库验证表与行数
      6. 清理测试库
    """

    def test_backup_restore_roundtrip(self, tmp_path):
        """合成记录 → 备份 → 恢复 → 比较。"""
        from api.services.db.connection import init_db, conn_ctx
        init_db()
        # 知识库表由 KnowledgeBase 单独管理，需显式初始化
        try:
            from api.services.knowledge_base import KnowledgeBase
            KnowledgeBase().init_table()
        except Exception:
            pytest.skip("KnowledgeBase 初始化失败，跳过知识文档验证")

        # 1. 写入合成记录
        with conn_ctx() as conn:
            # 知识文档
            conn.execute(
                "INSERT INTO knowledge_docs (title, content) VALUES (?, ?)",
                ("测试文档", "测试内容"),
            )
            # 角色账号
            conn.execute(
                "INSERT INTO accounts (username, password_hash, role, created_at) "
                "VALUES (?, ?, ?, ?)",
                ("restore_test_user", "hash", "admin", "2026-01-01"),
            )
            # 关联历史记录
            conn.execute(
                "INSERT INTO history (member_id, created_at, suggestion) VALUES (?, ?, ?)",
                (1, "2026-01-01 00:00:00", "恢复测试"),
            )

        # 2. 备份
        backup_path = backup_db_only(str(tmp_path / "backups"), keep=1)
        assert Path(backup_path).exists()
        assert Path(backup_path).stat().st_size > 0

        # 3. 创建专用恢复测试库
        info = _parse_pg_url(settings.db_url)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        test_dbname = f"tongue_restore_test_{ts}"
        import psycopg
        admin_conninfo = (
            f"host={info['host']} port={info['port']} "
            f"dbname=postgres user={info['user']} password={info['password']}"
        )
        with psycopg.connect(admin_conninfo, autocommit=True) as admin:
            with admin.cursor() as cur:
                cur.execute(f"CREATE DATABASE {test_dbname}")
        try:
            target_url = (
                f"postgresql://{info['user']}:{info['password']}"
                f"@{info['host']}:{info['port']}/{test_dbname}"
            )

            # 4. 恢复
            result = restore_db(backup_path, target_url)
            assert result["tables"] > 0
            assert result["total_rows"] > 0

            # 5. 验证合成记录已恢复
            with psycopg.connect(
                f"host={info['host']} port={info['port']} "
                f"dbname={test_dbname} user={info['user']} password={info['password']}"
            ) as verify:
                with verify.cursor() as cur:
                    # 知识文档保留
                    cur.execute("SELECT count(*) FROM knowledge_docs WHERE title='测试文档'")
                    assert cur.fetchone()[0] == 1
                    # 角色保留
                    cur.execute(
                        "SELECT role FROM accounts WHERE username='restore_test_user'"
                    )
                    assert cur.fetchone()[0] == "admin"
                    # 关联历史保留
                    cur.execute(
                        "SELECT count(*) FROM history WHERE suggestion='恢复测试'"
                    )
                    assert cur.fetchone()[0] == 1
        finally:
            # 6. 清理测试库
            with psycopg.connect(admin_conninfo, autocommit=True) as admin:
                with admin.cursor() as cur:
                    cur.execute(f"DROP DATABASE IF EXISTS {test_dbname}")

        # 清理合成记录
        with conn_ctx() as conn:
            conn.execute("DELETE FROM history WHERE suggestion='恢复测试'")
            conn.execute("DELETE FROM accounts WHERE username='restore_test_user'")
            conn.execute("DELETE FROM knowledge_docs WHERE title='测试文档'")