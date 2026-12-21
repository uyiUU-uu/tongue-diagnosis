# -*- coding: utf-8 -*-
"""
知识库 RAG 检索与来源引用

由 llm_service.py 拆分而来（P3 结构治理），为 LLMService 的 mixin 模块。
"""
from api.services.knowledge_base import query_terms, relevant_excerpt


class KnowledgeMixin:
    """知识库检索（mixin）"""

    def _search_knowledge(self, message, context=None):
        """搜索知识库，返回匹配的文档段落和来源"""
        from api.services.knowledge_base import kb

        keywords = []
        if isinstance(context, dict) and isinstance(context.get("diagnosis"), dict):
            diag = context["diagnosis"]
            hr = diag.get("health_report") or {}
            constitution = hr.get("constitution", {}) if isinstance(hr, dict) else {}
            constitution = constitution.get('type', '') if isinstance(constitution, dict) else ''
            if constitution:
                keywords.append(constitution)
            for feat in ["color", "coated", "crack", "indent"]:
                feature = diag.get(feat) or {}
                name = feature.get("name", "") if isinstance(feature, dict) else ''
                if name:
                    keywords.append(name)

        try:
            return kb.retrieve(message, limit=5, extra_terms=keywords)
        except Exception:
            return []


    @staticmethod
    def _extract_excerpt(content, keyword):
        """Compatibility helper; match windows rather than truncating a long sentence."""
        return relevant_excerpt(content, query_terms(keyword), max_chars=300)


    def get_sources(self):
        """获取最近一次回答的来源引用"""
        return self._current_sources or []


    async def generate_source_summaries(self, user_question):
        """Provide labelled extractive summaries; retrieval is not proof of support."""
        if not self._current_sources:
            return

        self._rule_summaries(user_question)


    async def _llm_summaries(self, user_question):
        """Legacy entry point now shares the non-generative summarizer."""
        self._rule_summaries(user_question)


    def _rule_summaries(self, user_question):
        """规则回退：从原文中提取含关键词的句子作为摘要"""
        for s in self._current_sources:
            s["summary"] = self._rule_summary(s, user_question)


    @staticmethod
    def _rule_summary(source, user_question):
        """从原文中提取一句话作为摘要（回退方案）"""
        excerpt = source.get("excerpt", "")
        if not excerpt:
            return '仅元数据匹配，暂无相关原文片段。'
        terms = source.get('matched_terms') or query_terms(source.get('keyword') or user_question)
        import re
        sentences = [s.strip() for s in re.split(r'(?<=[。！？\n])', excerpt) if s.strip()]
        for sent in sentences:
            sent = sent.strip(".… ")
            if any(term.lower() in sent.lower() for term in terms):
                return '原文摘录：' + sent[:80]
        if sentences:
            return '原文摘录：' + sentences[0].strip(".… ")[:80]
        return '原文摘录：' + excerpt[:80]


    def _precise_rag_search(self, message: str, constitution: str) -> list:
        """互动型问题精准检索：命中具体物名 + 体质，并通过离线桥接表把
        现代物名（咖啡/熬夜/艾灸…）展开为中医属性检索词，提升古籍命中率。
        """
        from api.services.knowledge_base import kb

        # 命中的具体物名（可能多个）
        topics = [t for t in self.INTERACTIVE_TOPICS if t in message]
        keywords = []
        for t in topics:
            keywords.append(t)
            keywords.extend(self._SUBSTANCE_BRIDGE.get(t, []))
        if constitution:
            keywords.append(constitution)

        try:
            return kb.retrieve(message, limit=3, extra_terms=keywords)
        except Exception:
            return []

    async def _knowledge_fallback(self, message, context=None):
        """Offline literature answers quote retrieved text rather than invent a diagnosis."""
        sources = self._current_sources or []
        if not sources:
            yield '知识库中暂无与当前问题直接相关的文献，请补充主题或导入相关资料。'
            return
        yield '以下是知识库检索到的相关资料原文摘录，需结合原始文献核对：\n'
        for source in sources[:3]:
            yield f"\n《{source.get('title', '')}》【来源：《{source.get('title', '')}》】\n"
            yield f"资料范围：{source.get('evidence_scope', '范围未标注')}\n"
            yield (source.get('excerpt') or '仅元数据匹配，正文暂无相关片段。') + '\n'
            if source.get('citation'):
                yield f"书目引用：{source['citation']}\n"
            if source.get('source_url'):
                yield f"原始链接：{source['source_url']}\n"
            yield f"研究限制：{source.get('limitations', '限制未标注')}\n"
        yield '\n关键词或标签命中不代表医学证据；研究结果不能直接用于个人诊断或治疗。'
