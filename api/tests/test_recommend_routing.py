# -*- coding: utf-8 -*-
"""
任务 29 回归测试：修复"推荐/建议"等措辞导致问答路径改变的问题。

覆盖分组（共 24 条）：
  A. 用户最小句对（6 条）— 两个原始坏例产生相同意图
  B. 语气词/标点/词序变化保持一致（5 条）
  C. 否定表达（2 条）
  D. 对照测试（5 条）— 计划/报告/文献类问题仍走正确路径
  E. 调度层测试（2 条）— chat 路由验证
  F. 检索层测试（2 条）— 现代营养问题不合并无关体质古方
  G. 内容测试（2 条）— 回答不包含古方药物/剂量/体质模板
"""
import asyncio

import pytest

from api.services.agent_tools import (
    DISCLAIMER,
    INTENT_TYPES,
    _filter_relevant_sources,
    agent,
    parse_intent,
)
from api.routers import chat


# ============================================================
#  公共辅助
# ============================================================

def _diagnosis(history_id=42, rejected=False):
    """构造一份有效的舌诊报告上下文。"""
    return {
        'history_id': history_id,
        'color': {'name': '淡红舌'},
        'coated': {'name': '白苔'},
        'crack': {'name': '无裂纹'},
        'indent': {'name': '无齿痕'},
        'rejected': rejected,
        'suggestion': '正常舌象',
    }


def _ctx(diagnosis=None, member_id=1, allowed=None):
    """构造 agent.run 使用的 context。"""
    ctx = {
        'member_id': member_id,
        '_account_member_ids': allowed if allowed is not None else [member_id],
        'member': {'name': 'test', 'age': 30},
    }
    if diagnosis is not None:
        ctx['diagnosis'] = diagnosis
    return ctx


def _run(message, context, history=None):
    """同步包装 agent.run。"""
    return asyncio.run(agent.run(message, context=context, history=history or []))


# ============================================================
#  A. 用户最小句对（6 条）
# ============================================================

class TestMinimalPairs:
    """两个原始坏例应产生相同意图（specific_question），不再因"推荐"分叉。"""

    @pytest.mark.parametrize('question', [
        '蛋白粉要喝吗？推荐喝多少？',
        '蛋白粉要喝吗？喝多少？',
        '蛋白粉要喝吗？建议喝多少？',
        '请问蛋白粉要喝吗？喝多少？',
        '蛋白粉一天多少克？',
        '推荐喝多少蛋白粉？',
    ])
    def test_protein_questions_are_specific_question(self, question):
        """含/不含'推荐'的蛋白粉问题都应识别为 specific_question。"""
        result = parse_intent(question, {})
        assert result['intent'] == 'specific_question', (
            f"问题 {question!r} 应识别为 specific_question，实际为 {result['intent']}"
        )
        assert result['intent'] in INTENT_TYPES

    def test_recommend_and_non_recommend_share_intent(self):
        """'蛋白粉要喝吗？推荐喝多少？' 和 '蛋白粉要喝吗？喝多少？' 意图相同。"""
        r1 = parse_intent('蛋白粉要喝吗？推荐喝多少？', {})
        r2 = parse_intent('蛋白粉要喝吗？喝多少？', {})
        assert r1['intent'] == r2['intent'] == 'specific_question'

    def test_target_object_is_protein_powder(self):
        """捕获的具体对象应为'蛋白粉'。"""
        for q in ['蛋白粉要喝吗？推荐喝多少？', '推荐喝多少蛋白粉？', '蛋白粉一天多少克？']:
            result = parse_intent(q, {})
            assert result.get('target_object') == '蛋白粉', (
                f"问题 {q!r} 应捕获对象'蛋白粉'，实际为 {result.get('target_object')!r}"
            )


# ============================================================
#  B. 语气词/标点/词序变化保持一致（5 条）
# ============================================================

class TestPunctuationAndWordOrder:
    """语气词/标点/词序变化不应改变意图。"""

    @pytest.mark.parametrize('question', [
        '蛋白粉要喝吗',
        '蛋白粉要喝吗？',
        '蛋白粉，要喝吗？',
        '蛋白粉要喝吗呢',
        '蛋白粉要喝吗啊',
    ])
    def test_punctuation_variants_share_intent(self, question):
        """不同标点/语气词的变体应都识别为 specific_question。"""
        result = parse_intent(question, {})
        assert result['intent'] == 'specific_question'

    def test_word_order_variants_share_intent(self):
        """'推荐喝多少蛋白粉' 和 '蛋白粉推荐喝多少' 意图相同。"""
        r1 = parse_intent('推荐喝多少蛋白粉', {})
        r2 = parse_intent('蛋白粉推荐喝多少', {})
        assert r1['intent'] == r2['intent'] == 'specific_question'


# ============================================================
#  C. 否定表达（2 条）
# ============================================================

class TestNegationExpressions:
    """否定表达不应改变核心任务。"""

    def test_not_recommend_stays_clarification(self):
        """'不推荐' 短消息应澄清，不改变为其他意图。"""
        result = parse_intent('不推荐', {})
        assert result['intent'] == 'clarification'

    def test_not_drink_too_much_is_specific_question(self):
        """'蛋白粉不要喝太多' 仍是 specific_question。"""
        result = parse_intent('蛋白粉不要喝太多', {})
        assert result['intent'] == 'specific_question'
        assert result.get('target_object') == '蛋白粉'


# ============================================================
#  D. 对照测试（5 条）
# ============================================================

class TestContrastCases:
    """计划/报告/文献类问题仍走正确路径，不被 specific_question 误判。"""

    def test_three_meals_arrangement_is_meal_plan(self):
        """'给我明天三餐安排' → meal_plan。"""
        result = parse_intent('给我明天三餐安排', {})
        assert result['intent'] == 'meal_plan'

    def test_one_week_plan_is_multi_day_plan(self):
        """'推荐一周饮食计划' → multi_day_plan。"""
        result = parse_intent('推荐一周饮食计划', {})
        assert result['intent'] == 'multi_day_plan'

    def test_report_explanation_still_works(self):
        """'解读我的舌诊报告' → report_explanation。"""
        result = parse_intent('解读我的舌诊报告', {})
        assert result['intent'] == 'report_explanation'

    def test_literature_recommendation_is_knowledge(self):
        """'推荐关于舌诊的文献' → knowledge。"""
        result = parse_intent('推荐关于舌诊的文献', {})
        assert result['intent'] == 'knowledge'

    def test_shanghan_query_is_literature(self):
        """'查询伤寒论原文' → literature_question。"""
        result = parse_intent('查询伤寒论原文', {})
        assert result['intent'] == 'literature_question'


# ============================================================
#  E. 调度层测试（2 条）
# ============================================================

class TestChatRouting:
    """通过 chat 路由验证调度层行为。"""

    def test_protein_question_does_not_use_agent(self):
        """'蛋白粉要喝吗？推荐喝多少？' 不走 Agent 路径。"""
        assert not chat._should_use_agent('蛋白粉要喝吗？推荐喝多少？')

    def test_protein_question_is_interactive(self):
        """'蛋白粉要喝吗？推荐喝多少？' 被识别为互动型（specific_question）。"""
        assert chat._is_interactive('蛋白粉要喝吗？推荐喝多少？')

    def test_one_week_plan_still_uses_agent(self):
        """'推荐一周饮食计划' 仍走 Agent 路径。"""
        assert chat._should_use_agent('推荐一周饮食计划')

    def test_protein_question_does_not_call_generate_health_plan(self):
        """'蛋白粉要喝吗？推荐喝多少？' 通过 agent.run 不调用 generate_health_plan。"""
        ctx = _ctx(_diagnosis())
        result = _run('蛋白粉要喝吗？推荐喝多少？', ctx)
        assert result['intent'] == 'specific_question'
        tool_chain = result.get('tool_chain', [])
        assert 'generate_health_plan' not in tool_chain, (
            f"specific_question 不应调用 generate_health_plan，实际 tool_chain={tool_chain}"
        )


# ============================================================
#  F. 检索层测试（2 条）
# ============================================================

class TestRetrievalLayer:
    """现代营养问题的检索不合并无关体质古方。"""

    def test_modern_nutrition_filters_out_constitution_sources(self):
        """构造只有体质古方、没有蛋白补充资料的来源列表，过滤后应为空。"""
        # 模拟体质古方来源（与蛋白粉无关）
        sources = [
            {'title': '伤寒舌鉴', 'excerpt': '脾虚湿困，舌淡胖有齿痕', 'tags': '脾虚',
             'matched_terms': ['脾虚']},
            {'title': '辨舌指南', 'excerpt': '阴虚火旺，舌红少苔', 'tags': '阴虚',
             'matched_terms': ['阴虚']},
        ]
        filtered = _filter_relevant_sources(sources, '蛋白粉要喝吗？推荐喝多少？')
        assert filtered == [], (
            f"现代营养问题应过滤掉体质古方，实际 filtered={filtered}"
        )

    def test_modern_nutrition_keeps_modern_sources(self):
        """如果来源中确实有现代营养相关内容，应保留。"""
        sources = [
            {'title': '蛋白质补充与运动表现', 'excerpt': '乳清蛋白粉的适量摄入', 'tags': '蛋白粉',
             'matched_terms': ['蛋白粉']},
            {'title': '伤寒舌鉴', 'excerpt': '脾虚湿困', 'tags': '脾虚',
             'matched_terms': ['脾虚']},
        ]
        filtered = _filter_relevant_sources(sources, '蛋白粉要喝吗？')
        assert len(filtered) == 1
        assert '蛋白粉' in filtered[0]['title'] or '蛋白粉' in filtered[0]['excerpt']

    def test_generate_health_plan_no_constitution_query(self, monkeypatch):
        """generate_health_plan 的检索只用原问题，不合并体质查询。"""
        from api.services.agent_tools import tools, call_tool

        search_calls = []
        original_search = tools['search_knowledge']['func']

        async def tracking_search(query, top_k=5):
            search_calls.append(query)
            return await original_search(query, top_k)

        tools['search_knowledge']['func'] = tracking_search
        try:
            args = {
                'profile': {'diagnosis': _diagnosis(), 'constitution': '脾虚湿困'},
                'days': 1,
                'user_message': '蛋白粉要喝吗？推荐喝多少？',
            }
            asyncio.run(call_tool('generate_health_plan', args))
        finally:
            tools['search_knowledge']['func'] = original_search

        # 应该只用原问题查询，不查询体质
        assert len(search_calls) <= 1, f"应只用原问题查询，实际查询了 {search_calls}"
        if search_calls:
            assert '蛋白粉' in search_calls[0], (
                f"查询应包含原问题，实际查询={search_calls}"
            )
            # 不应查询体质
            for q in search_calls:
                assert '脾虚' not in q and '湿困' not in q, (
                    f"不应查询体质，实际查询={q}"
                )


# ============================================================
#  G. 内容测试（2 条）
# ============================================================

class TestContentQuality:
    """回答内容不包含古方药物/剂量/体质模板。"""

    def test_specific_question_answer_no_herbal_formulas(self):
        """specific_question 的回答不包含古方药物名称。"""
        ctx = _ctx(_diagnosis())
        result = _run('蛋白粉要喝吗？推荐喝多少？', ctx)
        summary = result['summary']
        # 不应包含古方名
        herbal_formulas = ['参苓白术散', '归脾丸', '补中益气丸', '六味地黄丸',
                           '知柏地黄丸', '龙胆泻肝丸', '二妙丸', '四物汤',
                           '乌鸡白凤丸', '四神汤']
        for formula in herbal_formulas:
            assert formula not in summary, (
                f"回答不应包含古方名 {formula}，实际回答:\n{summary}"
            )

    def test_specific_question_answer_no_template_sections(self):
        """specific_question 的回答不包含'饮食/作息/运动'三大块模板。"""
        ctx = _ctx(_diagnosis())
        result = _run('蛋白粉要喝吗？推荐喝多少？', ctx)
        summary = result['summary']
        template_markers = ['【饮食建议】', '【作息建议】', '【运动建议】', '【中医调理】']
        for marker in template_markers:
            assert marker not in summary, (
                f"回答不应包含模板块 {marker}，实际回答:\n{summary}"
            )

    def test_specific_question_answer_no_herb_dosage(self):
        """specific_question 的回答不包含中药材剂量（如'黄芪 15g'）。"""
        ctx = _ctx(_diagnosis())
        result = _run('蛋白粉要喝吗？推荐喝多少？', ctx)
        summary = result['summary']
        import re
        # 检查"药材+剂量"模式
        herbs = ['黄芪', '党参', '当归', '茯苓', '薏米', '陈皮', '枸杞']
        dosage_pattern = re.compile(r'(\d+(?:\.\d+)?)\s*(g|克|枚|分钟)')
        for herb in herbs:
            if herb in summary:
                # 检查药材附近是否有剂量
                for m in re.finditer(re.escape(herb), summary):
                    window = summary[m.start():m.start() + 30]
                    assert not dosage_pattern.search(window), (
                        f"回答不应包含中药材剂量，发现 {window}，实际回答:\n{summary}"
                    )


# ============================================================
#  H. 安全守护测试（2 条）
# ============================================================

class TestSafetyGuard:
    """安全守护检测古方污染并删改。"""

    def test_detect_herbal_pollution_in_answer(self):
        """检测回答正文中的古方药物和剂量。"""
        from api.services.llm.safety import detect_herbal_pollution
        polluted = '建议服用参苓白术散，黄芪 15g 代茶饮'
        result = detect_herbal_pollution(polluted)
        assert result['polluted'] is True
        assert '参苓白术散' in result['formulas']
        assert '黄芪' in result['herbs_with_dosage']

    def test_guard_specific_question_cleans_pollution(self):
        """guard_specific_question 删除污染内容并替换为安全提示。"""
        from api.services.llm.safety import guard_specific_question
        polluted = '建议服用参苓白术散，黄芪 15g 代茶饮\n【饮食建议】\n多吃山药'
        cleaned, was_cleaned = guard_specific_question(polluted)
        assert was_cleaned is True
        assert '参苓白术散' not in cleaned
        assert '黄芪' not in cleaned
        assert '安全提示' in cleaned

    def test_guard_specific_question_passes_clean_answer(self):
        """guard_specific_question 不修改干净回答。"""
        from api.services.llm.safety import guard_specific_question
        clean = '蛋白粉属于现代营养补充剂，建议咨询营养师确定用量。'
        cleaned, was_cleaned = guard_specific_question(clean)
        assert was_cleaned is False
        assert cleaned == clean