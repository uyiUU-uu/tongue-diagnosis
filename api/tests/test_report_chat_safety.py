"""A selected historical report must not become a current or accepted finding."""
import asyncio

import pytest

from api.services.llm.service import LLMService
from api.services.knowledge_base import kb


def old_report(*, rejected):
    return {
        "member_id": 1, "history_id": 11,
        "created_at": "2025-01-02 03:04:05", "rejected": rejected,
        **{task: {"name": "不可信旧特征"} for task in ("color", "coated", "crack", "indent")},
        "suggestion": "不可信旧建议",
        "health_report": {"constitution": {"type": "不可信旧体质"}},
    }


def test_prompt_names_the_selected_report_and_date(monkeypatch):
    monkeypatch.setattr(kb, "get_citations_for_diagnosis", lambda diagnosis: [])
    service = LLMService()
    service._current_sources = []
    prompt = service._build_system_prompt({"diagnosis": old_report(rejected=False)})
    assert "报告编号: 11" in prompt
    assert "分析时间: 2025-01-02 03:04:05" in prompt
    assert "不能据此声称了解用户当前的舌象" in prompt
    assert "不可信旧特征" in prompt  # Accepted reports still supply their observations.


def test_rejected_prompt_does_not_supply_legacy_findings_or_keyword_citations(monkeypatch):
    def forbidden(diagnosis):
        pytest.fail("Rejected features must not supply report-specific citations")
    monkeypatch.setattr(kb, "get_citations_for_diagnosis", forbidden)
    service = LLMService()
    service._current_sources = []
    prompt = service._build_system_prompt({"diagnosis": old_report(rejected=True)})
    assert "报告编号: 11" in prompt and "本次报告信息不足" in prompt
    for legacy in ("不可信旧特征", "不可信旧建议", "不可信旧体质"):
        assert legacy not in prompt


def test_saved_report_fallback_identifies_its_historical_date(monkeypatch):
    monkeypatch.setattr(kb, "get_citations_for_diagnosis", lambda diagnosis: [])
    service = LLMService()
    monkeypatch.setattr(service, "_is_interactive", lambda message: False)
    async def answer():
        return "".join([part async for part in service._fallback_stream(
            "我是什么体质", {"diagnosis": old_report(rejected=False)})])
    result = asyncio.run(answer())
    assert "本次使用报告 #11（分析时间：2025-01-02 03:04:05）" in result
    assert "该记录不代表当前舌象" in result


@pytest.mark.parametrize("question", ["怎么调理", "我是什么体质", "我能喝什么茶", "这份报告是什么意思"])
def test_rejected_fallback_does_not_produce_a_personal_plan(question, monkeypatch):
    service = LLMService()
    service._current_sources = [{"title": "旧特征关联资料"}]
    def forbidden(*args):
        pytest.fail("Rejected report must not enter personalized advice or retrieval")
    monkeypatch.setattr(service, "_precise_rag_search", forbidden)
    async def answer():
        result = "".join([part async for part in service._fallback_stream(
            question, {"diagnosis": old_report(rejected=True)})])
        return result, service.get_sources()
    result, sources = asyncio.run(answer())
    assert "本次选用的报告信息不足" in result and "重新拍摄" in result
    assert all(legacy not in result for legacy in ("不可信旧特征", "不可信旧建议", "不可信旧体质", "体质判定", "综合判定"))
    assert sources == []
