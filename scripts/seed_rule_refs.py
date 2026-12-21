# -*- coding: utf-8 -*-
"""填充 rule_refs：把已知诊断特征名/体质映射到古籍文档。

用法（在 Tongue_diagnosis 项目根目录下）:
    python scripts/seed_rule_refs.py

说明：
- 基于 knowledge_base.KnowledgeBase.seed_rule_refs_from_docs 的关键词关联，幂等。
- 自动关联不等同于中医专家逐条审核；生产前应由中医人力核对 rule_refs 表。
"""
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from api.services.knowledge_base import kb  # noqa: E402


def main():
    n = kb.seed_rule_refs_from_docs()
    print(f"[seed_rule_refs] 新增 rule_refs 记录: {n}")
    total = len(kb.list_rule_refs(limit=100000))
    print(f"[seed_rule_refs] rule_refs 当前总数: {total}")
    # 抽样展示
    for r in kb.list_rule_refs(limit=10):
        print(f"  - {r.get('rule_key')} -> 《{r.get('title')}》")


if __name__ == "__main__":
    main()
