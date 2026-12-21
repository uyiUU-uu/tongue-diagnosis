# -*- coding: utf-8 -*-
"""
旧知识库迁移脚本

从旧版 SQLite (D:\\本地数据库\\tongue_health.db) 读取 10 条知识文档，
与本机 SQLite 现有文档去重后，通过 API 迁移不重复的文档。

策略：
    - 只读检查旧版 SQLite 的 knowledge_docs 表
    - 与本机现有文档比较去重（按标题精确匹配 + 内容 SHA256）
    - 将不重复的文档通过 POST /api/v1/knowledge/docs 迁移
    - 不覆盖账号、家庭成员或健康记录
    - 保留旧数据库不变（只读）
    - 汇报迁移结果

用法：
    python scripts/migrate_legacy_knowledge.py --api-origin http://127.0.0.1:8000 --username admin --password AdminReset2026!
"""
import argparse
import hashlib
import json
import sqlite3
import sys
import time
from pathlib import Path

import httpx


PROJECT_ROOT = Path(__file__).resolve().parent.parent
LEGACY_DB = Path(r"D:\本地数据库\tongue_health.db")
LOCAL_DB = PROJECT_ROOT / "local_data" / "tongue_health.db"
OUTPUT_DIR = PROJECT_ROOT / "outputs"


def content_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def read_legacy_docs(db_path: Path) -> list[dict]:
    """只读读取旧数据库的知识文档"""
    if not db_path.exists():
        raise FileNotFoundError(f"旧数据库不存在: {db_path}")
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(
            "SELECT id, title, content, category, tags, source_type, source_url, citation "
            "FROM knowledge_docs ORDER BY id"
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def read_local_docs(db_path: Path) -> list[dict]:
    """读取本机数据库现有知识文档（用于去重）"""
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(
            "SELECT id, title, content, category, tags FROM knowledge_docs ORDER BY id"
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def login(client: httpx.Client, username: str, password: str) -> str:
    resp = client.post(
        "/api/v1/auth/login",
        json={"username": username, "password": password},
    )
    resp.raise_for_status()
    data = resp.json()
    if data.get("code") != 0:
        raise RuntimeError(f"登录失败: {data.get('message')}")
    return data["data"]["token"]


def create_doc(client: httpx.Client, title: str, content: str, category: str,
               tags: str, source_type: str = "", source_url: str = "",
               citation: str = "") -> dict:
    """通过 POST /api/v1/knowledge/docs 创建文档"""
    resp = client.post(
        "/api/v1/knowledge/docs",
        json={
            "title": title,
            "content": content,
            "category": category,
            "tags": tags,
            "source_type": source_type,
            "source_url": source_url,
            "citation": citation,
        },
    )
    if resp.status_code != 200:
        raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:500]}")
    payload = resp.json()
    if payload.get("code") != 0:
        raise RuntimeError(f"创建失败: {payload.get('message', payload)}")
    return payload["data"]


def migrate(api_origin: str, username: str, password: str) -> dict:
    """执行迁移"""
    report = {
        "api_origin": api_origin,
        "legacy_db": str(LEGACY_DB),
        "local_db": str(LOCAL_DB),
        "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "migrated": [],
        "skipped": [],
        "failed": [],
        "summary": {},
    }

    # 读取旧库文档
    legacy_docs = read_legacy_docs(LEGACY_DB)
    print(f"旧数据库读取: {len(legacy_docs)} 条文档")

    # 读取本机现有文档（用于去重）
    local_docs = read_local_docs(LOCAL_DB)
    local_titles = {d["title"] for d in local_docs}
    local_hashes = {content_sha256(d["content"] or "") for d in local_docs}
    print(f"本机现有文档: {len(local_docs)} 条")

    with httpx.Client(base_url=api_origin.rstrip("/"), timeout=120) as client:
        token = login(client, username, password)
        client.headers["Authorization"] = f"Bearer {token}"

        for doc in legacy_docs:
            title = doc["title"]
            content = doc["content"] or ""
            sha = content_sha256(content)

            # 去重：按标题精确匹配 或 内容哈希一致
            if title in local_titles:
                report["skipped"].append({
                    "legacy_id": doc["id"],
                    "title": title,
                    "reason": "title_already_exists",
                    "sha256": sha,
                })
                print(f"  跳过(标题重复): {title}")
                continue
            if sha in local_hashes:
                report["skipped"].append({
                    "legacy_id": doc["id"],
                    "title": title,
                    "reason": "content_hash_already_exists",
                    "sha256": sha,
                })
                print(f"  跳过(内容重复): {title}")
                continue

            # 迁移
            try:
                result = create_doc(
                    client,
                    title=title,
                    content=content,
                    category=doc.get("category") or "general",
                    tags=doc.get("tags") or "",
                    source_type=doc.get("source_type") or "legacy_migrated",
                    source_url=doc.get("source_url") or "",
                    citation=doc.get("citation") or "",
                )
                report["migrated"].append({
                    "legacy_id": doc["id"],
                    "new_id": result["id"],
                    "title": title,
                    "category": doc.get("category"),
                    "tags": doc.get("tags"),
                    "sha256": sha,
                    "content_len": len(content),
                })
                print(f"  迁移: {title} (新id={result['id']}, {len(content)}字节)")
            except Exception as exc:
                report["failed"].append({
                    "legacy_id": doc["id"],
                    "title": title,
                    "reason": str(exc),
                })
                print(f"  失败: {title} ({exc})")

    report["summary"] = {
        "migrated_count": len(report["migrated"]),
        "skipped_count": len(report["skipped"]),
        "failed_count": len(report["failed"]),
        "legacy_total": len(legacy_docs),
    }
    report["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    return report


def main():
    parser = argparse.ArgumentParser(description="旧知识库迁移到本机数据库")
    parser.add_argument("--api-origin", default="http://127.0.0.1:8000")
    parser.add_argument("--username", default="admin")
    parser.add_argument("--password", default="")
    parser.add_argument(
        "--output",
        type=Path,
        default=OUTPUT_DIR / f"legacy_migration_{time.strftime('%Y%m%d_%H%M%S')}.json",
    )
    args = parser.parse_args()

    if not args.password:
        print("错误：请通过 --password 提供管理员密码", file=sys.stderr)
        sys.exit(1)

    print(f"开始从旧数据库迁移知识文档")
    try:
        report = migrate(args.api_origin, args.username, args.password)
    except (httpx.HTTPError, RuntimeError, FileNotFoundError) as exc:
        print(f"迁移失败: {exc}", file=sys.stderr)
        sys.exit(1)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    s = report["summary"]
    print(f"\n迁移完成: 迁移 {s['migrated_count']}，跳过 {s['skipped_count']}，失败 {s['failed_count']}，旧库共 {s['legacy_total']}")
    print(f"报告: {args.output}")


if __name__ == "__main__":
    main()