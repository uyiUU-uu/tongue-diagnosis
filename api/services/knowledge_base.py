# -*- coding: utf-8 -*-
"""
知识库服务

管理中医知识文档的存储、检索和调用。
使用 SQLite 存储，支持全文搜索。
"""
import sqlite3
import json
import logging
from datetime import datetime
from pathlib import Path
from api.config import settings

logger = logging.getLogger(__name__)


class KnowledgeBase:
    """知识库管理"""

    def __init__(self):
        self.db_path = str(settings.db_path)

    def _get_conn(self):
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def init_table(self):
        """初始化知识库表"""
        conn = self._get_conn()
        conn.execute("""
            CREATE TABLE IF NOT EXISTS knowledge_docs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT NOT NULL,
                content TEXT NOT NULL,
                category TEXT DEFAULT 'general',
                tags TEXT DEFAULT '',
                source_type TEXT DEFAULT '',
                source_url TEXT DEFAULT '',
                citation TEXT DEFAULT '',
                created_at TEXT DEFAULT (datetime('now', 'localtime')),
                updated_at TEXT DEFAULT (datetime('now', 'localtime'))
            )
        """)
        # 给旧表补充引用溯源字段（幂等）
        for _col in ["source_type", "source_url", "citation"]:
            try:
                conn.execute(f"ALTER TABLE knowledge_docs ADD COLUMN {_col} TEXT DEFAULT ''")
            except sqlite3.OperationalError:
                logger.debug(f"[Schema] knowledge_docs.{_col} 已存在，跳过迁移")

        # 诊断规则 ↔ 文献引用关系表（让模型回答有理有据）
        conn.execute("""
            CREATE TABLE IF NOT EXISTS rule_refs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                rule_key TEXT NOT NULL,
                doc_id INTEGER,
                note TEXT DEFAULT '',
                created_at TEXT DEFAULT (datetime('now', 'localtime'))
            )
        """)
        conn.execute("CREATE INDEX IF NOT EXISTS idx_rule_refs_rule ON rule_refs(rule_key)")
        conn.commit()
        conn.close()

    def list_docs(self, category=None, limit=50):
        """列出文档"""
        conn = self._get_conn()
        if category:
            rows = conn.execute(
                "SELECT * FROM knowledge_docs WHERE category=? ORDER BY created_at DESC LIMIT ?",
                (category, limit)
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM knowledge_docs ORDER BY created_at DESC LIMIT ?", (limit,)
            ).fetchall()
        conn.close()
        return [dict(r) for r in rows]

    def add_doc(self, title, content, category="general", tags="",
                source_type="", source_url="", citation=""):
        """添加文档（含引用溯源）"""
        conn = self._get_conn()
        cursor = conn.execute(
            "INSERT INTO knowledge_docs (title, content, category, tags, source_type, source_url, citation) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (title, content, category, tags, source_type, source_url, citation)
        )
        conn.commit()
        doc_id = cursor.lastrowid
        conn.close()
        return doc_id

    def update_doc(self, doc_id, title=None, content=None, category=None, tags=None):
        """更新文档"""
        conn = self._get_conn()
        fields = []
        values = []
        for field, val in [("title", title), ("content", content), ("category", category), ("tags", tags)]:
            if val is not None:
                fields.append(f"{field}=?")
                values.append(val)
        if not fields:
            return False
        fields.append("updated_at=datetime('now', 'localtime')")
        values.append(doc_id)
        conn.execute(f"UPDATE knowledge_docs SET {', '.join(fields)} WHERE id=?", values)
        conn.commit()
        conn.close()
        return True

    def delete_doc(self, doc_id):
        """删除文档"""
        conn = self._get_conn()
        conn.execute("DELETE FROM knowledge_docs WHERE id=?", (doc_id,))
        conn.commit()
        conn.close()

    def search(self, query, limit=10):
        """全文搜索"""
        conn = self._get_conn()
        pattern = f"%{query}%"
        rows = conn.execute(
            "SELECT * FROM knowledge_docs WHERE title LIKE ? OR content LIKE ? OR tags LIKE ? ORDER BY created_at DESC LIMIT ?",
            (pattern, pattern, pattern, limit)
        ).fetchall()
        conn.close()
        return [dict(r) for r in rows]

    def get_doc(self, doc_id):
        """获取单个文档"""
        conn = self._get_conn()
        row = conn.execute("SELECT * FROM knowledge_docs WHERE id=?", (doc_id,)).fetchone()
        conn.close()
        return dict(row) if row else None

    def get_categories(self):
        """获取所有分类"""
        conn = self._get_conn()
        rows = conn.execute(
            "SELECT category, COUNT(*) as count FROM knowledge_docs GROUP BY category ORDER BY count DESC"
        ).fetchall()
        conn.close()
        return [dict(r) for r in rows]

    # === 诊断规则 ↔ 文献引用（P4：有理有据）===

    def add_rule_ref(self, rule_key, doc_id, note=""):
        """为某条诊断规则挂一条文献引用"""
        conn = self._get_conn()
        cursor = conn.execute(
            "INSERT INTO rule_refs (rule_key, doc_id, note) VALUES (?, ?, ?)",
            (rule_key, doc_id, note)
        )
        conn.commit()
        ref_id = cursor.lastrowid
        conn.close()
        return ref_id

    def add_rule_refs_batch(self, refs: list) -> int:
        """批量导入规则引用，refs: [{rule_key, doc_id, note}]"""
        conn = self._get_conn()
        count = 0
        for r in refs:
            if not r.get("rule_key") or not r.get("doc_id"):
                continue
            conn.execute(
                "INSERT INTO rule_refs (rule_key, doc_id, note) VALUES (?, ?, ?)",
                (r["rule_key"], r["doc_id"], r.get("note", ""))
            )
            count += 1
        conn.commit()
        conn.close()
        return count

    def get_refs_for_rule(self, rule_key):
        """查某条规则引用的文献（带文档标题 + citation）"""
        conn = self._get_conn()
        rows = conn.execute("""
            SELECT r.rule_key, r.note, d.title, d.citation, d.source_type, d.id as doc_id
            FROM rule_refs r
            LEFT JOIN knowledge_docs d ON r.doc_id = d.id
            WHERE r.rule_key = ?
        """, (rule_key,)).fetchall()
        conn.close()
        return [dict(r) for r in rows]

    def list_rule_refs(self, limit=200):
        """列出所有规则引用"""
        conn = self._get_conn()
        rows = conn.execute("""
            SELECT r.*, d.title, d.citation
            FROM rule_refs r
            LEFT JOIN knowledge_docs d ON r.doc_id = d.id
            ORDER BY r.rule_key LIMIT ?
        """, (limit,)).fetchall()
        conn.close()
        return [dict(r) for r in rows]


kb = KnowledgeBase()
kb.init_table()
