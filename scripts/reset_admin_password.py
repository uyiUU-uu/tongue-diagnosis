# -*- coding: utf-8 -*-
"""
管理员密码重置脚本（维护工具）

用途：
    当管理员密码遗失或未知时，通过直接访问数据库重置密码。
    该脚本不经过 HTTP 接口，不暴露公开的免认证恢复端点。

安全约束：
    - 仅修改指定账号的 password_hash 和 token_version
    - 保留账号 ID、username、role、nickname、consent_at 等所有其他字段
    - 保留 members / history / image_assets 等所有关联数据
    - 不写入源码、不输出到日志文件、不打印密码明文
    - 重置后 token_version + 1，使所有旧 token 立即失效

用法：
    python scripts/reset_admin_password.py --db local_data/tongue_health.db --username admin --password AdminReset2026!
    python scripts/reset_admin_password.py --db local_data/tongue_health.db --username admin   # 交互式输入密码

退出码：
    0  成功
    1  参数错误或账号不存在
    2  数据库错误
"""
import argparse
import getpass
import os
import sqlite3
import sys
from pathlib import Path

try:
    import bcrypt
except ImportError:
    print("错误：缺少 bcrypt 依赖，请执行 pip install bcrypt", file=sys.stderr)
    sys.exit(2)


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def hash_password(password: str) -> str:
    """与 api.services.auth.hash_password 完全一致的 bcrypt 哈希实现。

    独立实现而非导入，避免触发 FastAPI settings / database 初始化，
    保证脚本可在任意环境（含服务运行中）安全执行。
    """
    return bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")


def verify_password(password: str, password_hash: str) -> bool:
    """与 api.services.auth.verify_password 一致。"""
    try:
        return bcrypt.checkpw(password.encode("utf-8"), password_hash.encode("utf-8"))
    except ValueError:
        return False


def resolve_db_path(db_arg: str) -> Path:
    """解析数据库路径：绝对路径直接用，相对路径按项目根目录解析。"""
    p = Path(db_arg)
    if not p.is_absolute():
        p = (PROJECT_ROOT / p).resolve()
    return p


def ensure_accounts_columns(conn: sqlite3.Connection) -> None:
    """幂等补充 accounts 表的 role / token_version 列（兼容旧库）。

    与 api/services/db/connection.py 的迁移逻辑一致，但本脚本独立执行，
    不依赖项目模块，避免触发 settings 初始化。
    """
    cols = {row[1] for row in conn.execute("PRAGMA table_info(accounts)")}
    if "role" not in cols:
        conn.execute("ALTER TABLE accounts ADD COLUMN role TEXT NOT NULL DEFAULT 'user'")
    if "token_version" not in cols:
        conn.execute(
            "ALTER TABLE accounts ADD COLUMN token_version INTEGER NOT NULL DEFAULT 0"
        )
    if "nickname" not in cols:
        conn.execute("ALTER TABLE accounts ADD COLUMN nickname TEXT")
    if "consent_at" not in cols:
        conn.execute("ALTER TABLE accounts ADD COLUMN consent_at TEXT")
    if "consent_version" not in cols:
        conn.execute("ALTER TABLE accounts ADD COLUMN consent_version TEXT")
    conn.commit()


def reset_password(db_path: Path, username: str, password: str, create_if_missing: bool = True) -> dict:
    """重置或创建管理员账号。

    Returns:
        {"action": "reset"|"created", "account_id": int, "username": str,
         "role": str, "token_version": int}
    """
    if not db_path.exists():
        raise FileNotFoundError(f"数据库文件不存在: {db_path}")

    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        # 确保 accounts 表存在
        try:
            conn.execute("SELECT 1 FROM accounts LIMIT 1").fetchone()
        except sqlite3.OperationalError:
            raise RuntimeError("accounts 表不存在，请先启动一次服务以初始化数据库")

        ensure_accounts_columns(conn)

        row = conn.execute(
            "SELECT id, username, role, token_version FROM accounts WHERE username = ?",
            (username,),
        ).fetchone()

        new_hash = hash_password(password)

        if row is None:
            if not create_if_missing:
                raise RuntimeError(f"账号 '{username}' 不存在")
            # 创建管理员账号
            from datetime import datetime
            now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            cursor = conn.execute(
                "INSERT INTO accounts (username, password_hash, role, token_version, created_at) "
                "VALUES (?, ?, 'admin', 1, ?)",
                (username, new_hash, now),
            )
            account_id = cursor.lastrowid
            conn.commit()
            return {
                "action": "created",
                "account_id": account_id,
                "username": username,
                "role": "admin",
                "token_version": 1,
            }

        # 重置现有账号密码：仅改 password_hash 与 token_version，保留 id/role/其他字段
        cursor = conn.execute(
            "UPDATE accounts SET password_hash = ?, token_version = token_version + 1 "
            "WHERE username = ?",
            (new_hash, username),
        )
        conn.commit()
        new_row = conn.execute(
            "SELECT id, username, role, token_version FROM accounts WHERE username = ?",
            (username,),
        ).fetchone()
        return {
            "action": "reset",
            "account_id": new_row["id"],
            "username": new_row["username"],
            "role": new_row["role"],
            "token_version": new_row["token_version"],
        }
    finally:
        conn.close()


def main():
    parser = argparse.ArgumentParser(
        description="管理员密码重置工具（直接操作数据库，不经过 HTTP 接口）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="示例:\n  python scripts/reset_admin_password.py --db local_data/tongue_health.db --username admin --password AdminReset2026!",
    )
    parser.add_argument(
        "--db",
        default="local_data/tongue_health.db",
        help="数据库路径（默认: local_data/tongue_health.db，相对路径按项目根目录解析）",
    )
    parser.add_argument("--username", default="admin", help="要重置的管理员用户名（默认: admin）")
    parser.add_argument("--password", help="新密码；不传则交互式输入（隐藏输入）")
    parser.add_argument(
        "--no-create",
        action="store_true",
        help="账号不存在时不创建，仅重置已存在账号（默认账号不存在则创建 admin 角色）",
    )
    args = parser.parse_args()

    db_path = resolve_db_path(args.db)

    password = args.password
    if not password:
        try:
            password = getpass.getpass(f"请输入 {args.username} 的新密码（隐藏输入）: ")
        except (EOFError, KeyboardInterrupt):
            print("\n已取消", file=sys.stderr)
            sys.exit(1)
        if not password:
            print("错误：密码不能为空", file=sys.stderr)
            sys.exit(1)

    # 密码强度校验（与注册端一致：至少 8 字符，含字母和数字）
    if len(password) < 8:
        print("错误：密码至少 8 个字符", file=sys.stderr)
        sys.exit(1)
    import re
    if not re.search(r"[A-Za-z]", password) or not re.search(r"[0-9]", password):
        print("错误：密码需至少包含一个字母和一个数字", file=sys.stderr)
        sys.exit(1)

    try:
        result = reset_password(
            db_path, args.username, password, create_if_missing=not args.no_create
        )
    except FileNotFoundError as exc:
        print(f"错误：{exc}", file=sys.stderr)
        sys.exit(2)
    except RuntimeError as exc:
        print(f"错误：{exc}", file=sys.stderr)
        sys.exit(1)
    except sqlite3.Error as exc:
        print(f"数据库错误：{exc}", file=sys.stderr)
        sys.exit(2)

    action_text = "已重置密码" if result["action"] == "reset" else "已创建管理员账号"
    print(f"成功：{action_text}")
    print(f"  数据库: {db_path}")
    print(f"  账号ID: {result['account_id']}")
    print(f"  用户名: {result['username']}")
    print(f"  角色:   {result['role']}")
    print(f"  token_version: {result['token_version']}（旧 token 已全部失效）")
    # 不打印密码明文


if __name__ == "__main__":
    main()