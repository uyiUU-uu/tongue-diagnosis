# -*- coding: utf-8 -*-
"""
知识库服务

管理中医知识文档的存储、检索和调用。
使用 SQLite 存储，支持全文搜索。
"""
import sqlite3
import json
import logging
import os
import re
import math
import unicodedata
from itertools import islice
from datetime import datetime
from pathlib import Path
from api.config import settings

logger = logging.getLogger(__name__)


# 舌象/体质特征 → 古籍检索词（rule_refs 自动关联 与 引用片段抽取共用，保持单一来源）
RULE_KEY_TERMS = {
    '深红舌': ['深红', '绛舌', '红绛', '红舌'],
    '淡白舌': ['淡白', '淡白舌'],
    '淡红舌': ['淡红', '正常舌'],
    '白苔': ['白苔', '薄白'],
    '黄苔': ['黄苔', '黄腻'],
    '无苔': ['无苔', '镜面', '少苔'],
    '裂纹舌': ['裂纹', '裂苔'],
    '齿痕舌': ['齿痕', '齿印'],
    '脾虚湿困': ['脾虚', '湿困', '湿'],
    '阴虚火旺': ['阴虚', '火旺', '虚火'],
    '湿热证': ['湿热'],
    '血虚证': ['血虚'],
    '气虚证': ['气虚'],
    '平和体质': ['平和', '正常'],
}

# Small lexical vocabulary, not a medical ontology or a source of diagnoses.
# English aliases let Chinese questions retrieve imported English abstracts.
RETRIEVAL_ALIASES = {
    '舌象': ('tongue image', 'tongue appearance'),
    '舌诊': ('tongue diagnosis', 'tongue diagnostic'),
    '舌色': ('tongue color', 'tongue colour', 'tongue body color'),
    '舌质': ('tongue body',),
    '舌苔': ('tongue coating',),
    '苔色': ('coating color', 'coating colour'),
    '齿痕': ('tooth mark', 'teeth mark'),
    '裂纹': ('fissured tongue', 'tongue fissure'),
    '糖尿病': ('diabetes', 'diabetic'),
    '胃炎': ('gastritis',),
    '准确率': ('accuracy',),
    '敏感度': ('sensitivity',),
    '特异度': ('specificity',),
    '一致性': ('agreement', 'reliability'),
    '客观化': ('objective', 'standardization'),
    '图像': ('image', 'imaging'),
    '颜色': ('color', 'colour'),
    '分割': ('segmentation',),
    '分类': ('classification',),
}
RETRIEVAL_TERMS = tuple(dict.fromkeys(
    list(RETRIEVAL_ALIASES) + [term for terms in RULE_KEY_TERMS.values() for term in terms]
    + ['舌色', '苔色', '红舌', '紫舌', '厚苔', '薄苔', '腻苔', '临床', '样本',
       '局限', '验证', '相关性', '体质', '脾胃', '饮食', '食疗', '调理', '睡眠',
       '熬夜', '咖啡', '艾灸', '八段锦', '太极']
))
_QUERY_FILLERS = re.compile(
    r'请问|请帮我|帮我|请|有哪些|有什么|是什么|为什么|怎么样|如何|怎么|什么|'
    r'是否|能否|可以|告诉我|介绍一下|介绍|相关|关于|研究文献|文献|论文|研究|'
    r'资料|摘要|证据|参考|说明|有无|以及|之间|对于|的|与|和|及|吗|呢|了'
)
RETRIEVAL_NOTE = '关键词相关性检索不等于医学证据；标题、标签和规则关联不能证明诊断或疗效。'


def query_terms(query):
    """Extract useful terms from natural questions without an external tokenizer."""
    text = unicodedata.normalize('NFKC', str(query or '')).lower()[:8000]
    terms = [term for term in RETRIEVAL_TERMS if term in text
             or any(alias in text for alias in RETRIEVAL_ALIASES.get(term, ()))]
    # Keep English phrases and DOI fragments; they are useful for bibliographic queries.
    terms.extend(re.findall(r'[a-z0-9][a-z0-9._/-]*(?: [a-z0-9][a-z0-9._/-]*){0,2}', text))
    remaining = text
    for term in sorted(terms, key=len, reverse=True):
        remaining = remaining.replace(term, ' ')
    remaining = _QUERY_FILLERS.sub(' ', remaining)
    for segment in re.findall(r'[\u3400-\u9fff]{2,}', remaining):
        if len(segment) <= 8:
            terms.append(segment)
        # A bounded fallback for unknown Chinese subjects; don't use single characters.
        terms.extend(segment[i:i + 2] for i in range(min(len(segment) - 1, 8)))
    return list(dict.fromkeys(term.strip() for term in terms if len(term.strip()) >= 2))[:24]


def is_knowledge_question(message):
    """Literature questions do not require or imply an individual tongue diagnosis."""
    message = str(message or '').lower()
    domain = any(term in message for term in ('舌', '苔色', '中医', 'tongue'))
    research_question = any(term in message for term in (
        '研究', '文献', '论文', '资料', '证据', '摘要', '综述', '准确率', '敏感度',
        '特异度', '一致性', '可靠性',
        'study', 'research', 'evidence', 'review', 'accuracy',
    ))
    if domain and research_question:
        return True
    personal = any(term in message for term in (
        '我的', '我这', '我是什么', '我是', '本人', '自己', '这张', '这次', '这个舌',
    ))
    definition = any(term in message for term in ('是什么', '什么意思', '区别', '定义', '含义'))
    acquisition = any(term in message for term in (
        '光照', '颜色校正', '白平衡', '拍照', '拍摄', '采集', '定量', '图像质量',
    ))
    return domain and (definition or acquisition) and not personal


def _aliases(terms):
    return {term: (term,) + RETRIEVAL_ALIASES.get(term, ()) for term in terms}


def relevant_excerpt(content, terms, max_chars=600):
    """Pick bounded windows around the strongest body matches, including late matches.

    No body match returns no excerpt: a tag hit must not turn unrelated body text
    into purported evidence. The returned text is always an extract, never generated.
    """
    content = str(content or '').replace('\r\n', '\n').replace('\r', '\n').strip()
    if not content or not terms:
        return ''
    lowered = content.lower()
    aliases = _aliases(terms)
    positions = []
    for words in aliases.values():
        for word in words:
            positions.extend(match.start() for match in islice(re.finditer(re.escape(word), lowered), 40))
    if not positions:
        return ''
    width = min(max_chars, 400)
    candidates = []
    for position in sorted(set(positions)):
        start = max(0, position - 90)
        end = min(len(content), start + width)
        window = lowered[start:end]
        matched = sum(any(word in window for word in words) for words in aliases.values())
        candidates.append((matched, start, end))
    candidates.sort(key=lambda item: (-item[0], item[1]))
    best = candidates[0]
    windows = [(best[1], best[2])]
    # Include a second distinct passage only when it adds an otherwise missing term.
    selected = lowered[best[1]:best[2]]
    remaining = max_chars - len(selected)
    if remaining >= 120:
        for _, start, end in candidates[1:]:
            if start < windows[0][1] and end > windows[0][0]:
                continue
            piece = lowered[start:min(end, start + remaining)]
            if any(any(word in piece for word in words) and not any(word in selected for word in words)
                   for words in aliases.values()):
                windows.append((start, min(end, start + remaining)))
                break
    return '\n[…]\n'.join(
        ('…' if start else '') + content[start:end].strip() + ('…' if end < len(content) else '')
        for start, end in sorted(windows)
    )


def document_evidence(doc):
    """Read explicitly labelled scope/limitations, without inferring research quality."""
    content = doc.get('content') or ''
    def labelled(label):
        pattern = rf'(?:^|\n)\s*(?:#+\s*)?(?:{label})\s*[:：]\s*([^\n]+)'
        match = re.search(pattern, content, re.IGNORECASE)
        if match:
            return match.group(1).strip()[:800]
        # Also accept explicit Markdown sections from imported literature notes.
        pattern = rf'(?:^|\n)\s*#+\s*(?:{label})\s*\n([^#]+)'
        match = re.search(pattern, content, re.IGNORECASE)
        return match.group(1).strip()[:800] if match else ''
    scope = labelled('资料范围|文献范围|内容范围|evidence scope|source scope')
    limitations = labelled('研究限制|研究局限|局限性|limitations?')
    source_type = str(doc.get('source_type', '')).lower()
    research = source_type in {
        'research', 'paper', 'article', 'journal', 'pubmed', 'abstract', 'review', 'literature',
    } or source_type.startswith(('research_', 'paper_', 'literature_'))
    if not scope:
        scope = '未标注摘要/全文范围，请核对原始来源' if research else '知识条目，来源与适用范围需核对'
    if not limitations:
        limitations = '文档未明确提供研究限制，不能据此确认适用性或个体诊断。'
    return {'evidence_scope': scope, 'limitations': limitations, 'retrieval_note': RETRIEVAL_NOTE}


class KnowledgeBase:
    """知识库管理"""

    def __init__(self):
        self.db_path = str(settings.db_path)

    def _get_conn(self):
        """获取数据库连接，支持双引擎。

        - PostgreSQL: 使用 db/connection.py 的全局连接池
        - SQLite: 使用 self.db_path（保留测试隔离能力）
        两种模式都返回 DBConnection 包装，自动适配 SQL 方言（? → %s 等）。
        """
        from api.services.db.connection import (
            _get_conn as _db_get_conn,
            _IS_POSTGRES,
            DBConnection,
        )
        if _IS_POSTGRES:
            return _db_get_conn()
        # SQLite 模式：保留 self.db_path 以支持测试隔离
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return DBConnection(conn, False)

    def init_table(self):
        """初始化知识库表（跨引擎兼容）"""
        from api.services.db.connection import _adapt_ddl, _add_column_if_not_exists
        parent = os.path.dirname(self.db_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        conn = self._get_conn()
        conn.execute(_adapt_ddl("""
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
        """))
        # 给旧表补充引用溯源字段（幂等，跨引擎）
        for _col in ["source_type", "source_url", "citation"]:
            _add_column_if_not_exists(conn, "knowledge_docs", f"{_col} TEXT DEFAULT ''")

        # 诊断规则 ↔ 文献引用关系表（让模型回答有理有据）
        conn.execute(_adapt_ddl("""
            CREATE TABLE IF NOT EXISTS rule_refs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                rule_key TEXT NOT NULL,
                doc_id INTEGER,
                note TEXT DEFAULT '',
                created_at TEXT DEFAULT (datetime('now', 'localtime'))
            )
        """))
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
        """更新现有文档；空字段请求为存在性检查，不改变正文或时间戳。"""
        fields = []
        values = []
        for field, val in [("title", title), ("content", content), ("category", category), ("tags", tags)]:
            if val is not None:
                fields.append(f"{field}=?")
                values.append(val)
        conn = self._get_conn()
        try:
            if not fields:
                return conn.execute("SELECT 1 FROM knowledge_docs WHERE id=?", (doc_id,)).fetchone() is not None
            fields.append("updated_at=datetime('now', 'localtime')")
            values.append(doc_id)
            with conn:
                cursor = conn.execute(f"UPDATE knowledge_docs SET {', '.join(fields)} WHERE id=?", values)
            return cursor.rowcount > 0
        finally:
            conn.close()

    def delete_doc(self, doc_id):
        """在一个事务中删除文档和相关规则引用，返回文档是否存在。"""
        conn = self._get_conn()
        try:
            with conn:
                conn.execute("DELETE FROM rule_refs WHERE doc_id=?", (doc_id,))
                cursor = conn.execute("DELETE FROM knowledge_docs WHERE id=?", (doc_id,))
            return cursor.rowcount > 0
        finally:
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

    def retrieve(self, query, limit=5, *, extra_terms=None):
        """Rank natural-language queries and return relevant extracts plus provenance.

        The old substring ``search`` remains unchanged for CRUD clients. This
        lexical retrieval needs neither an embedding model nor another service.
        Context can improve ranking but cannot replace an explicit question hit.
        """
        primary = query_terms(query)
        context = query_terms(' '.join(str(term) for term in (extra_terms or [])))
        terms = list(dict.fromkeys(primary + context))[:32]
        if not terms:
            return []
        limit = max(1, min(int(limit), 10))
        aliases = _aliases(terms)
        words = list(dict.fromkeys(word for group in aliases.values() for word in group))
        clauses, params = [], []
        for word in words:
            # Escape LIKE metacharacters: a user's % or _ is not a wildcard query.
            pattern = '%' + word.replace('\\', '\\\\').replace('%', '\\%').replace('_', '\\_') + '%'
            clauses.append("(title LIKE ? ESCAPE '\\' OR content LIKE ? ESCAPE '\\' "
                           "OR tags LIKE ? ESCAPE '\\' OR citation LIKE ? ESCAPE '\\')")
            params.extend([pattern] * 4)
        conn = self._get_conn()
        try:
            rows = [dict(row) for row in conn.execute(
                'SELECT * FROM knowledge_docs WHERE ' + ' OR '.join(clauses), params
            ).fetchall()]
        finally:
            conn.close()
        if not rows:
            return []
        matches = []
        document_frequency = {term: 0 for term in terms}
        for row in rows:
            fields = {field: str(row.get(field) or '').lower()
                      for field in ('title', 'content', 'tags', 'citation')}
            hits = {term: [field for field, text in fields.items() if any(word in text for word in group)]
                    for term, group in aliases.items()}
            for term, fields_hit in hits.items():
                if fields_hit:
                    document_frequency[term] += 1
            matches.append((row, hits))
        ranked = []
        for row, hits in matches:
            matched = [term for term in terms if hits[term]]
            if primary and not any(term in matched for term in primary):
                continue
            score = 0.0
            for term in matched:
                specificity = math.log(1 + len(rows) / (1 + document_frequency[term]))
                weight = 1.0 if term in primary else 0.25
                score += weight * specificity * sum(
                    {'title': 6, 'content': 3, 'tags': 1, 'citation': 2}[field]
                    for field in hits[term]
                )
            body_terms = [term for term in matched if 'content' in hits[term]]
            source = {key: row.get(key, '') for key in
                      ('id', 'title', 'category', 'tags', 'source_type', 'source_url', 'citation')}
            source.update(doc_id=row['id'], keyword='、'.join(matched), matched_terms=matched,
                          excerpt=relevant_excerpt(row.get('content'), body_terms),
                          match_scope='body' if body_terms else 'metadata_only',
                          score=round(score, 4), source=f"《{row['title']}》")
            source.update(document_evidence(row))
            if not body_terms:
                source['retrieval_note'] += ' 本条仅标题/标签/书目匹配，正文暂无相关片段。'
            ranked.append(source)
        ranked.sort(key=lambda source: (-source['score'], source['id']))
        return ranked[:limit]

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


    def _excerpt_for_doc(self, doc_id, terms):
        """从古籍正文中抽取与特征词相关的片段，作为可内联的文献依据。

        优先匹配 terms 中任一关键词，取命中位置前后窗口；都未命中则取正文首句。
        保证【来源】引用的是真实古籍片段，而非空泛的“自动关联”备注。
        """
        doc = self.get_doc(doc_id)
        if not doc:
            return ''
        content = (doc.get('content') or '').replace('\r', '').replace('\n', ' ').strip()
        if not content:
            return ''
        for term in (terms or []):
            idx = content.find(term)
            if idx >= 0:
                start = max(0, idx - 18)
                end = min(len(content), idx + len(term) + 32)
                return content[start:end].strip()
        return content[:50].strip()

    def get_citations_for_diagnosis(self, diagnosis):
        """根据诊断结果（舌色/苔色/裂纹/齿痕 + 体质）返回可内联的文献依据列表。

        优先用 rule_refs 中建立好的 rule_key→doc 映射；
        若未建立（rule_refs 为空），回退到按特征名关键词检索古籍，保证回答仍有据。
        返回形如 ['《伤寒舌鉴》：……', '《辨舌指南》：……']。
        """
        if not diagnosis or not isinstance(diagnosis, dict):
            return []
        keys = []
        for feat in ['color', 'coated', 'crack', 'indent']:
            v = diagnosis.get(feat)
            name = v.get('name', '') if isinstance(v, dict) else ''
            if name:
                keys.append(name)
        hr = diagnosis.get('health_report') or {}
        c = hr.get('constitution') if isinstance(hr, dict) else None
        ct = c.get('type', '') if isinstance(c, dict) else ''
        if ct:
            keys.append(ct)

        seen = set()
        out = []
        for key in keys:
            refs = self.get_refs_for_rule(key)
            if refs:
                for r in refs:
                    title = r.get('title', '')
                    if not title or title in seen:
                        continue
                    seen.add(title)
                    cite = (r.get('citation') or self._excerpt_for_doc(r.get('doc_id'), RULE_KEY_TERMS.get(key, [key])) or '').strip()
                    out.append(f"《{title}》{('：' + cite) if cite else ''}")
                continue
            rows = self.search(key, 1)
            if rows:
                title = rows[0].get('title', '')
                if not title or title in seen:
                    continue
                seen.add(title)
                cite = (rows[0].get('citation') or self._excerpt_for_doc(rows[0].get('id'), [key]) or '').strip()
                out.append(f"《{title}》{('：' + cite) if cite else ''}")
        return out

    def seed_rule_refs_from_docs(self, max_per_key: int = 3):
        """自动把已知诊断特征名/体质映射到古籍文档，填充 rule_refs。

        说明：基于关键词在古籍内容/标题中的 LIKE 匹配，属数据驱动的建立方式，
        不等同于中医专家逐条审核；上线前应人工核对 rule_refs 表。
        幂等：已存在 (rule_key, doc_id) 的跳过。
        """
        key_terms = RULE_KEY_TERMS
        existing = {(r.get('rule_key'), r.get('doc_id'))
                    for r in self.list_rule_refs(limit=100000)}
        count = 0
        for rule_key, terms in key_terms.items():
            for term in terms:
                rows = self.search(term, max_per_key)
                for r in rows:
                    doc_id = r.get('id')
                    if not doc_id or (rule_key, doc_id) in existing:
                        continue
                    self.add_rule_ref(
                        rule_key, doc_id,
                        f"舌象/体质「{rule_key}」相关古籍文献（自动关联）")
                    existing.add((rule_key, doc_id))
                    count += 1
        return count


kb = KnowledgeBase()
try:
    kb.init_table()
except Exception as e:  # 建表失败不应拖垮整个 API 启动
    logger.error("[KnowledgeBase] 初始化失败（db_path=%s）: %s", kb.db_path, e)
