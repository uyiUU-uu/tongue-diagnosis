# -*- coding: utf-8 -*-
"""
备份与临时图片清理（database.py 拆分产物，P3 结构治理）

支持双引擎：
  - SQLite : 通过 sqlite3.Connection.backup() 一致快照
  - PostgreSQL : 通过 pg_dump / psql 命令行工具

凭据安全：
  - PostgreSQL 密码通过子进程环境变量 PGPASSWORD 传入，不出现在命令行 / 日志 / 报告中
  - 备份失败立即抛错并清理空文件，绝不生成空文件就宣称成功
  - restore_db 拒绝恢复到与当前生产库相同的 URL，避免覆盖原库
"""
import sqlite3
import json
import logging
import contextlib
import os
import shutil
import subprocess
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Iterator, Optional
from urllib.parse import urlparse, urlunparse
from collections import Counter

from api.config import settings

logger = logging.getLogger(__name__)

from api.services.db.connection import _get_conn, conn_ctx, DB_PATH, _IS_POSTGRES
from api.services.db.connection import _get_conn


# ---------------------------------------------------------------------------
# PostgreSQL 连接 URL 解析（不打印密码）
# ---------------------------------------------------------------------------
def _parse_pg_url(url: str) -> dict:
    """解析 postgresql://user:pass@host:port/dbname 形式的 URL。

    返回 dict(user, password, host, port, dbname)。
    不会记录密码；调用方应避免把返回值写入日志。
    """
    if not url:
        raise ValueError("PostgreSQL URL 为空")
    parsed = urlparse(url)
    if parsed.scheme not in ("postgresql", "postgres"):
        raise ValueError(f"不支持的 URL scheme: {parsed.scheme}")
    if not parsed.hostname:
        raise ValueError("PostgreSQL URL 缺少 host")
    dbname = (parsed.path or "/").lstrip("/")
    if not dbname:
        raise ValueError("PostgreSQL URL 缺少 dbname")
    return {
        "user": parsed.username or "",
        "password": parsed.password or "",
        "host": parsed.hostname,
        "port": str(parsed.port) if parsed.port else "5432",
        "dbname": dbname,
    }


def _safe_pg_url(url: str) -> str:
    """返回脱敏后的 URL（密码替换为 ***），用于日志/报告。"""
    if not url:
        return ""
    parsed = urlparse(url)
    if parsed.password:
        netloc = f"{parsed.username or ''}:***@{parsed.hostname or ''}"
        if parsed.port:
            netloc += f":{parsed.port}"
    else:
        netloc = parsed.netloc
    return urlunparse(parsed._replace(netloc=netloc))


def _pg_env(extra: Optional[dict] = None) -> dict:
    """构造 pg_dump / psql 子进程环境变量。

    PGPASSWORD 由 db_url 解析注入，不进入命令行参数。
    """
    env = os.environ.copy()
    if settings.db_url:
        info = _parse_pg_url(settings.db_url)
        if info["password"]:
            env["PGPASSWORD"] = info["password"]
    if extra:
        env.update(extra)
    return env


def _pg_connect_args(db_url: Optional[str] = None) -> list:
    """构造 pg_dump / psql 的连接参数（不含密码）。

    优先使用 --dbname=URL 形式（libpq 支持完整 URI）；
    若 URL 中含密码，pg_dump 也能解析，但我们已通过 PGPASSWORD 注入，
    因此这里传脱敏后的 URI，避免密码出现在子进程 argv。
    """
    url = db_url or settings.db_url
    if not url:
        raise ValueError("PostgreSQL URL 未配置（settings.db_url 为空）")
    info = _parse_pg_url(url)
    # 用脱敏 URI（无密码）+ PGPASSWORD 环境变量
    safe_uri = (
        f"postgresql://{info['user']}@{info['host']}:{info['port']}/{info['dbname']}"
        if info["user"]
        else f"postgresql://{info['host']}:{info['port']}/{info['dbname']}"
    )
    return ["--dbname", safe_uri]


# ---------------------------------------------------------------------------
# SQLite 备份
# ---------------------------------------------------------------------------
def _backup_sqlite(dst: Path) -> None:
    """SQLite 一致快照，包含 WAL 已提交内容，验证后才替换最终文件。"""
    if _IS_POSTGRES:
        raise NotImplementedError(
            "PostgreSQL 模式不支持 SQLite backup；请调用 _backup_postgres 或 backup_database()"
        )
    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=".sqlite_backup_", suffix=".db", dir=dst.parent)
    os.close(fd)
    try:
        with conn_ctx() as source:
            target = sqlite3.connect(temp_name)
            try:
                source.backup(target)
                checks = [row[0] for row in target.execute("PRAGMA integrity_check")]
                if checks != ["ok"]:
                    raise RuntimeError("SQLite 备份完整性检查失败")
            finally:
                target.close()
        os.replace(temp_name, dst)
    finally:
        Path(temp_name).unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# PostgreSQL 备份
# ---------------------------------------------------------------------------
def _backup_postgres(dst: Path) -> None:
    """使用 pg_dump 生成 PostgreSQL 纯文本 SQL 备份。

    要求：
      - pg_dump 可执行文件在 PATH 中
      - settings.db_url 已配置为 postgresql://...
      - 备份文件非空且包含 CREATE TABLE / COPY 等关键内容，否则视为失败

    失败时立即抛错并清理空文件，绝不生成空文件就宣称成功。
    """
    if not _IS_POSTGRES:
        raise NotImplementedError("当前非 PostgreSQL 模式，无法调用 _backup_postgres")
    if not settings.db_url:
        raise ValueError("PostgreSQL URL 未配置（settings.db_url 为空）")

    dst.parent.mkdir(parents=True, exist_ok=True)
    # 先写到临时文件，验证通过后再原子替换
    fd, temp_name = tempfile.mkstemp(prefix=".pg_backup_", suffix=".sql", dir=dst.parent)
    os.close(fd)
    temp_path = Path(temp_name)

    cmd = ["pg_dump", *_pg_connect_args(), "--format", "plain", "--file", str(temp_path)]
    try:
        proc = subprocess.run(
            cmd,
            env=_pg_env(),
            capture_output=True,
            text=True,
            timeout=600,
        )
        if proc.returncode != 0:
            err = (proc.stderr or "").strip()
            raise RuntimeError(
                f"pg_dump 失败 (returncode={proc.returncode}): {err[:500]}"
            )

        # 验证文件非空
        if not temp_path.exists() or temp_path.stat().st_size == 0:
            raise RuntimeError("pg_dump 返回成功但备份文件为空")

        # 验证包含预期内容（CREATE TABLE / COPY / INSERT 至少其一）
        head = temp_path.read_text(encoding="utf-8", errors="replace")[:8192]
        if "CREATE TABLE" not in head and "COPY" not in head and "INSERT" not in head:
            raise RuntimeError("备份文件缺少 CREATE TABLE / COPY / INSERT 内容，可能损坏")

        # 原子替换到目标
        os.replace(temp_path, dst)
        logger.info(
            "[备份] PostgreSQL pg_dump 成功: %s (%d bytes), 源=%s",
            dst.name, dst.stat().st_size, _safe_pg_url(settings.db_url),
        )
    except FileNotFoundError as exc:
        raise RuntimeError(
            "pg_dump 未找到，请确认 PostgreSQL 客户端工具已安装并在 PATH 中"
        ) from exc
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError("pg_dump 超时（>600s）") from exc
    finally:
        temp_path.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# PostgreSQL 恢复
# ---------------------------------------------------------------------------
def restore_db(backup_file: str, target_db_url: str) -> dict:
    """将备份文件恢复到指定 PostgreSQL 库。

    安全约束：
      - target_db_url 不得等于当前生产库 settings.db_url（避免覆盖原库）
      - target 库应已存在且为专用恢复测试库（调用方负责创建）
      - 不在日志/返回值中暴露密码

    返回 dict(tables, rows) 用于完整性校验。
    """
    backup_path = Path(backup_file)
    if not backup_path.exists():
        raise FileNotFoundError(f"备份文件不存在: {backup_file}")
    if backup_path.stat().st_size == 0:
        raise RuntimeError(f"备份文件为空: {backup_file}")
    if not target_db_url:
        raise ValueError("target_db_url 为空")

    # 拒绝恢复到生产库
    if settings.db_url and _normalize_pg_url(target_db_url) == _normalize_pg_url(settings.db_url):
        raise ValueError(
            "target_db_url 与当前生产库相同，拒绝恢复以避免覆盖原库；"
            "请使用专用恢复测试库"
        )

    info = _parse_pg_url(target_db_url)
    safe_target = _safe_pg_url(target_db_url)
    logger.info("[恢复] 开始恢复 %s → %s", backup_path.name, safe_target)

    # psql 读取 SQL 文件执行
    # 用脱敏 URI + PGPASSWORD
    safe_uri = (
        f"postgresql://{info['user']}@{info['host']}:{info['port']}/{info['dbname']}"
        if info["user"]
        else f"postgresql://{info['host']}:{info['port']}/{info['dbname']}"
    )
    cmd = ["psql", "--dbname", safe_uri, "--file", str(backup_path), "--set", "ON_ERROR_STOP=1"]

    # PGPASSWORD 用 target 库的密码
    env = os.environ.copy()
    if info["password"]:
        env["PGPASSWORD"] = info["password"]

    try:
        proc = subprocess.run(
            cmd,
            env=env,
            capture_output=True,
            text=True,
            timeout=600,
        )
    except FileNotFoundError as exc:
        raise RuntimeError(
            "psql 未找到，请确认 PostgreSQL 客户端工具已安装并在 PATH 中"
        ) from exc
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError("psql 恢复超时（>600s）") from exc

    if proc.returncode != 0:
        err = (proc.stderr or "").strip()
        raise RuntimeError(
            f"psql 恢复失败 (returncode={proc.returncode}): {err[:500]}"
        )

    # 验证恢复结果：连接 target 库统计表与行数
    result = _verify_restore(target_db_url)
    logger.info(
        "[恢复] 成功: %s → %s, tables=%d, total_rows=%d",
        backup_path.name, safe_target, result["tables"], result["total_rows"],
    )
    return result


def _normalize_pg_url(url: str) -> str:
    """规范化 PG URL 用于相等比较（忽略密码、末尾斜杠）。"""
    info = _parse_pg_url(url)
    return f"postgresql://{info['user']}@{info['host']}:{info['port']}/{info['dbname']}"


def _verify_restore(target_db_url: str) -> dict:
    """连接目标库，统计表数量与总行数，用于恢复完整性校验。"""
    try:
        import psycopg
    except ImportError as exc:
        raise RuntimeError(
            "恢复验证需要 psycopg，请执行 pip install 'psycopg[binary]'"
        ) from exc

    info = _parse_pg_url(target_db_url)
    conninfo = (
        f"host={info['host']} port={info['port']} "
        f"dbname={info['dbname']} user={info['user']} password={info['password']}"
    )
    with psycopg.connect(conninfo) as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT count(*) FROM information_schema.tables "
                "WHERE table_schema = 'public'"
            )
            tables = cur.fetchone()[0]
            # 统计每张表的行数总和
            cur.execute(
                "SELECT relname, n_live_tup "
                "FROM pg_stat_user_tables WHERE schemaname = 'public'"
            )
            rows = sum(r[1] or 0 for r in cur.fetchall())
    return {"tables": int(tables), "total_rows": int(rows)}


# ---------------------------------------------------------------------------
# 统一备份入口
# ---------------------------------------------------------------------------
def backup_db_only(backup_root: str = None, keep: int = 7) -> str:
    """仅备份数据库到 <data_root>/backup/，保留最近 keep 份。

    - SQLite : db_YYYYMMDD.db
    - PostgreSQL : db_YYYYMMDD_HHMMSS.sql（含时间戳，便于多次备份区分）

    每日自动备份用这个（数据库小、变动频繁）；
    图片全量备份体积大，走管理接口 backup_database() 手动触发。
    """
    root = Path(backup_root) if backup_root else Path(settings.data_root) / "backup"
    root.mkdir(parents=True, exist_ok=True)

    if _IS_POSTGRES:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        dst = root / f"db_{ts}.sql"
        _backup_postgres(dst)
        pattern = "db_*.sql"
    else:
        dst = root / f"db_{datetime.now().strftime('%Y%m%d')}.db"
        _backup_sqlite(dst)
        pattern = "db_*.db"

    backups = sorted(root.glob(pattern), key=lambda p: p.stat().st_mtime, reverse=True)
    for old in backups[keep:]:
        old.unlink(missing_ok=True)
    return str(dst)


def backup_database(backup_root: str = None) -> str:
    """备份数据库 + 图片到 <data_root>/backup/<timestamp>/，返回备份目录。

    - SQLite : 备份为 tongue_health.db
    - PostgreSQL : 备份为 tongue_health.sql
    """
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    if backup_root is None:
        backup_root = str(settings.data_root / "backup")
    backup_dir = os.path.join(backup_root, ts)
    os.makedirs(backup_dir, exist_ok=True)

    if _IS_POSTGRES:
        _backup_postgres(Path(backup_dir) / "tongue_health.sql")
    else:
        _backup_sqlite(Path(backup_dir) / "tongue_health.db")

    img_src = str(settings.image_dir)
    if os.path.isdir(img_src):
        shutil.copytree(img_src, os.path.join(backup_dir, "images"), dirs_exist_ok=True)
    return backup_dir


def cleanup_temp_images(ttl_seconds: int = None) -> dict:
    """清理超过 TTL 且未被任何历史/推理记录引用的临时图片。

    被 history.image_url 或 inference_records 图片路径引用的文件永不删除，
    避免清理任务破坏历史记录。同步移除清空后的日期目录。
    返回 {"deleted": n, "referenced": m}。
    """
    ttl = ttl_seconds if ttl_seconds is not None else settings.temp_image_ttl
    root = Path(settings.image_dir)
    if not root.is_dir():
        return {"deleted": 0, "referenced": 0}

    refs = set()
    try:
        with conn_ctx() as conn:
            for row in conn.execute(
                "SELECT image_url FROM history WHERE image_url IS NOT NULL"
            ):
                u = row["image_url"]
                if u:
                    refs.add(str(u).rsplit("/", 1)[-1])
            for row in conn.execute(
                "SELECT image_url, segmented_path, gradcam_path, detection_path FROM inference_records"
            ):
                original = row["image_url"]
                seg = row["segmented_path"]
                gc = row["gradcam_path"]
                det = row["detection_path"]
                if original:
                    refs.add(str(original).rsplit("/", 1)[-1])
                for p in (seg, gc, det):
                    if p:
                        refs.add(Path(p).name)
    except Exception as e:
        logger.warning(f"[清理] 读取引用清单失败，本次跳过清理: {e}")
        return {"deleted": 0, "referenced": 0}

    import time as _time
    now = _time.time()
    deleted = referenced = 0
    deleted_paths = []
    for f in root.rglob("*"):
        if not f.is_file():
            continue
        if f.name in refs:
            referenced += 1
            continue
        try:
            if now - f.stat().st_mtime > ttl:
                f.unlink()
                deleted += 1
                deleted_paths.append(str(f.resolve()))
        except OSError:
            pass
    # 移除清空后的日期子目录
    for d in sorted((p for p in root.rglob("*") if p.is_dir()), key=lambda p: -len(p.parts)):
        try:
            d.rmdir()  # 仅删空目录
        except OSError:
            pass
    if deleted:
        with conn_ctx() as conn:
            conn.executemany("DELETE FROM image_assets WHERE path=?", [(p,) for p in deleted_paths])
        logger.info(f"[清理] 已删除 {deleted} 张过期临时图片（{referenced} 张被记录引用，保留）")
    return {"deleted": deleted, "referenced": referenced}
