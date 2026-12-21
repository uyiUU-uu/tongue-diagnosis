"""Selected reports stay bound across chat and archived history remains read-only."""
import asyncio
import json
from datetime import datetime
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from api.config import settings
from api.routers import chat, profile
from api.services import auth, database as db
from api.services import agent_tools
from api.services.db import connection


@pytest.fixture
def family(tmp_path, monkeypatch):
    monkeypatch.setattr(connection, "DB_PATH", tmp_path / "consultation.db")
    monkeypatch.setattr(connection, "_schema_ready", False)
    monkeypatch.setattr(settings, "auth_enabled", False)
    db.init_db()
    member = db.add_member("当前成员", account_id=1)["id"]
    other = db.add_member("同账号另一成员", account_id=1)["id"]
    archived = db.add_member("已归档成员", account_id=1)["id"]
    foreign = db.add_member("其他账号成员", account_id=20)["id"]
    db.delete_member(archived)

    def report(mid, **updates):
        return db.save_history({
            "member_id": mid, "color_raw": "red", "coated_raw": "white",
            "crack_raw": "normal", "indent_raw": "normal", "suggestion": "合成观察",
            **updates,
        })

    old = report(member, color_raw="crimson")
    recent = report(member)
    rejected = report(member, rejected=True, suggestion="旧建议不应传播",
                      constitution="旧体质不应传播", health_report={
                          "constitution": {"type": "旧体质不应传播"},
                          "diet_advice": "旧食疗不应传播", "lifestyle_advice": "旧作息不应传播",
                      })
    archived_report = report(archived)
    other_report = report(other)
    foreign_report = report(foreign)
    with connection.conn_ctx() as conn:
        conn.execute("UPDATE history SET created_at=? WHERE id=?", ("2026-01-02 03:04:05", old))
    actor = {"id": 1, "username": "synthetic", "role": "user"}
    app = FastAPI()
    app.include_router(profile.router)
    app.include_router(chat.router)
    app.dependency_overrides[auth.get_current_user] = lambda: actor
    monkeypatch.setattr(chat, "_should_use_agent", lambda _: False)
    return SimpleNamespace(client=TestClient(app), actor=actor, member=member, other=other,
                           archived=archived, foreign=foreign, old=old, recent=recent,
                           rejected=rejected, archived_report=archived_report,
                           other_report=other_report, foreign_report=foreign_report)


def test_archived_member_list_is_explicit_and_account_scoped(family):
    ctx = family
    active = ctx.client.get("/api/v1/members").json()["data"]
    assert ctx.member in {m["id"] for m in active}
    assert ctx.archived not in {m["id"] for m in active}
    all_members = ctx.client.get("/api/v1/members?include_inactive=true").json()["data"]
    by_id = {m["id"]: m for m in all_members}
    assert by_id[ctx.archived]["is_active"] == 0
    assert ctx.foreign not in by_id
    assert ctx.client.get("/api/v1/members?include_inactive=invalid").status_code == 422
    ctx.actor["id"] = 99
    assert ctx.client.get("/api/v1/members?include_inactive=true").json()["data"] == []


def test_archived_history_can_be_read_without_reactivating_member(family):
    ctx = family
    response = ctx.client.get(f"/api/v1/history?member_id={ctx.archived}")
    assert response.status_code == 200
    assert [r["id"] for r in response.json()["data"]] == [ctx.archived_report]
    assert ctx.client.get(f"/api/v1/history/{ctx.archived_report}").status_code == 200
    assert ctx.client.get(f"/api/v1/history?member_id={ctx.foreign}").status_code == 404
    assert ctx.client.get(f"/api/v1/history/{ctx.foreign_report}").status_code == 404
    assert ctx.client.put(f"/api/v1/members/{ctx.archived}", json={"name": "不可修改"}).status_code == 404
    with pytest.raises(ValueError, match="成员不存在"):
        chat._prepare_context({"member_id": ctx.archived, "diagnosis": {"history_id": ctx.archived_report}}, ctx.actor)
    assert db.get_member(ctx.archived)["is_active"] == 0


def test_selected_older_report_uses_server_data_and_date(family):
    ctx = family
    diagnosis = chat._prepare_context({"member_id": ctx.member, "diagnosis": {
        "history_id": str(ctx.old), "created_at": "forged-date", "color": {"name_raw": "white"},
    }}, ctx.actor)["diagnosis"]
    assert diagnosis["history_id"] == ctx.old
    assert diagnosis["created_at"] == "2026-01-02 03:04:05"
    assert diagnosis["color"]["name_raw"] == "crimson"
    assert diagnosis["history_id"] != ctx.recent


@pytest.mark.parametrize("identity", [True, False, 0, -1, 1.0, 1.9, "", "1.0", "1e0", " 1 ", [], {}])
def test_invalid_report_identity_never_selects_latest(family, monkeypatch, identity):
    def unexpected_latest(_):
        pytest.fail("Invalid selected identities must not fall back to another report")
    monkeypatch.setattr(chat, "_load_latest_report", unexpected_latest)
    with pytest.raises(ValueError, match="诊断记录不存在"):
        chat._prepare_context({"member_id": family.member, "diagnosis": {"history_id": identity}}, family.actor)


def test_report_cannot_cross_member_or_account_scope(family):
    for hid in (family.other_report, family.foreign_report, 99999999):
        with pytest.raises(ValueError, match="诊断记录不存在"):
            chat._prepare_context({"member_id": family.member, "diagnosis": {"history_id": hid}}, family.actor)
    with pytest.raises(ValueError, match="成员不存在"):
        chat._prepare_context({"member_id": family.foreign, "diagnosis": {"history_id": family.foreign_report}}, family.actor)


def test_rejected_legacy_conclusions_are_not_passed_to_chat(family):
    diagnosis = chat._prepare_context({"member_id": family.member, "diagnosis": {
        "history_id": family.rejected,
    }}, family.actor)["diagnosis"]
    text = json.dumps(diagnosis, ensure_ascii=False)
    for sentinel in ("旧建议不应传播", "旧体质不应传播", "旧食疗不应传播", "旧作息不应传播"):
        assert sentinel not in text
    assert diagnosis["rejected"] is True
    assert diagnosis["health_report"]["constitution"]["type"] == "暂不能判断"
    assert diagnosis["health_report"]["diet_advice"] == ""
    assert all(diagnosis[t]["name"] == "未知" for t in ("color", "coated", "crack", "indent"))
    assert "信息不足" in diagnosis["suggestion"]


def test_automatic_recent_valid_report_still_works_when_not_selected(family):
    diagnosis = chat._prepare_context({"member_id": family.member}, family.actor)["diagnosis"]
    assert diagnosis["history_id"] == family.recent
    assert diagnosis["rejected"] is False


def test_same_member_switching_report_resets_conversation_and_ack_is_server_bound(family, monkeypatch):
    observations = []
    async def answer(ws, message, history, context):
        observations.append((context["diagnosis"]["history_id"], list(history)))
        history.append({"role": "assistant", "content": "合成回答"})
        await ws.send_json({"type": "done"})
    monkeypatch.setattr(chat, "_llm_chat_flow", answer)
    with family.client.websocket_connect("/api/v1/chat/ws") as ws:
        def bind(hid):
            ws.send_json({"type": "context", "data": {"member_id": family.member, "diagnosis": {"history_id": hid}}})
            return ws.receive_json()
        ack = bind(family.old)
        assert ack == {"type": "context_updated", "data": {
            "member_id": family.member, "member_name": "当前成员", "history_id": family.old,
            "created_at": "2026-01-02 03:04:05", "rejected": False,
        }}
        ws.send_json({"message": "问题一"})
        assert ws.receive_json()["type"] == "done"
        bind(family.old)
        ws.send_json({"message": "同报告追问"})
        assert ws.receive_json()["type"] == "done"
        bind(family.recent)
        ws.send_json({"message": "新报告问题"})
        assert ws.receive_json()["type"] == "done"
    assert [hid for hid, _ in observations] == [family.old, family.old, family.recent]
    assert [len(history) for _, history in observations] == [1, 3, 1]


def test_bad_context_cannot_silently_continue_previous_report(family, monkeypatch):
    calls = []
    async def answer(ws, message, history, context):
        calls.append(context["diagnosis"]["history_id"])
        await ws.send_json({"type": "done"})
    monkeypatch.setattr(chat, "_llm_chat_flow", answer)
    with family.client.websocket_connect("/api/v1/chat/ws") as ws:
        for hid in (family.old, family.foreign_report):
            ws.send_json({"type": "context", "data": {"member_id": family.member, "diagnosis": {"history_id": hid}}})
            event = ws.receive_json()
            if hid == family.old:
                assert event["type"] == "context_updated"
            else:
                assert event["type"] == "error" and event["context_invalid"] is True
                assert ws.receive_json()["type"] == "done"
        ws.send_json({"message": "不能沿用旧报告"})
        assert ws.receive_json()["context_invalid"] is True
        assert ws.receive_json()["type"] == "done"
        assert calls == []
        ws.send_json({"type": "context", "data": {"member_id": family.member, "diagnosis": {"history_id": family.recent}}})
        assert ws.receive_json()["type"] == "context_updated"
        ws.send_json({"message": "重新绑定后正常"})
        assert ws.receive_json()["type"] == "done"
    assert calls == [family.recent]


def test_unsaved_analyses_keep_followups_but_new_request_resets_history(family, monkeypatch):
    observations = []
    async def answer(ws, message, history, context):
        observations.append((context["diagnosis"]["request_id"], len(history)))
        history.append({"role": "assistant", "content": "合成回答"})
        await ws.send_json({"type": "done"})
    monkeypatch.setattr(chat, "_llm_chat_flow", answer)
    with family.client.websocket_connect("/api/v1/chat/ws") as ws:
        for request_id in ("first-unsaved-analysis", "first-unsaved-analysis", "second-unsaved-analysis"):
            ws.send_json({"type": "context", "data": {"member_id": family.member, "diagnosis": {
                "member_id": family.member, "history_id": None, "request_id": request_id,
                "rejected": False,
            }}})
            ack = ws.receive_json()
            assert ack["type"] == "context_updated"
            assert ack["data"]["member_id"] == family.member
            assert ack["data"]["history_id"] is None
            ws.send_json({"message": "合成问题"})
            assert ws.receive_json()["type"] == "done"
    assert [count for _, count in observations] == [1, 3, 1]


@pytest.mark.parametrize("invalidated_by", ["delete_report", "archive_member"])
def test_invalidated_selected_report_cannot_fall_back_during_question(family, monkeypatch, invalidated_by):
    calls = []
    async def answer(ws, message, history, context):
        calls.append(context["diagnosis"]["history_id"])
        await ws.send_json({"type": "done"})
    monkeypatch.setattr(chat, "_llm_chat_flow", answer)
    with family.client.websocket_connect("/api/v1/chat/ws") as ws:
        ws.send_json({"type": "context", "data": {"member_id": family.member, "diagnosis": {"history_id": family.old}}})
        assert ws.receive_json()["data"]["history_id"] == family.old
        if invalidated_by == "delete_report":
            with connection.conn_ctx() as conn:
                conn.execute("DELETE FROM history WHERE id=?", (family.old,))
            recovery_member, recovery_report = family.member, family.recent
        else:
            db.delete_member(family.member)
            recovery_member, recovery_report = family.other, family.other_report
        ws.send_json({"message": "此时记录已删除"})
        error = ws.receive_json()
        assert error["type"] == "error" and error["context_invalid"] is True
        assert ws.receive_json()["type"] == "done"
        assert calls == []
        ws.send_json({"type": "context", "data": {"member_id": recovery_member}})
        assert ws.receive_json()["data"]["history_id"] == recovery_report
        ws.send_json({"message": "重新选定后可以咨询"})
        assert ws.receive_json()["type"] == "done"
    assert calls == [recovery_report]


def test_context_resolution_storage_error_invalidates_binding_without_leaking_details(family, monkeypatch):
    with family.client.websocket_connect("/api/v1/chat/ws") as ws:
        ws.send_json({"type": "context", "data": {"member_id": family.member, "diagnosis": {"history_id": family.old}}})
        assert ws.receive_json()["data"]["history_id"] == family.old
        def unavailable(_):
            raise RuntimeError("synthetic_db_internal_details")
        monkeypatch.setattr(chat.database, "get_history_detail", unavailable)
        ws.send_json({"message": "此时数据库不可用"})
        error = ws.receive_json()
        assert error == {"type": "error", "content": "处理失败，请稍后重试", "context_invalid": True}
        assert ws.receive_json()["type"] == "done"
        ws.send_json({"message": "不应继续旧报告"})
        assert ws.receive_json()["context_invalid"] is True
        assert ws.receive_json()["type"] == "done"


def test_rejected_plan_tool_stops_before_templates_or_retrieval(monkeypatch):
    async def unexpected_search(*_):
        pytest.fail("Rejected reports must not generate targeted plans or sources")
    monkeypatch.setattr(agent_tools, "search_knowledge", unexpected_search)
    plan = asyncio.run(agent_tools.generate_health_plan({
        "diagnosis": {"rejected": True, "color": {"name_raw": "red"}},
        "constitution": "平和质",
    }, days=7, user_message="七天调理计划"))
    assert plan["rejected"] is True
    assert plan["daily_plan"] == plan["sources"] == []
    assert "信息不足" in plan["reason"]


@pytest.mark.parametrize("intent", ["meal_plan", "multi_day_plan", "general_advice", "report_explanation", "constitution_assessment"])
def test_rejected_selected_report_never_becomes_personal_plan(intent):
    context = {"diagnosis": {"history_id": 12, "rejected": True,
                             "health_report": {"constitution": {"type": "旧体质"}}},
               "_intent": {"intent": intent}}
    text = agent_tools.ToolCallingAgent._synthesize("合成问题", [], context)
    assert "本次选用" in text
    assert "旧体质" not in text and "您最近" not in text
    assert "重新" in text


def test_history_tool_and_agent_hide_rejected_legacy_findings(monkeypatch):
    record = {"id": 12, "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
              "rejected": True, "color_name": "拒诊旧特征", "constitution": "拒诊旧体质",
              "suggestion": "拒诊旧建议"}
    monkeypatch.setattr(db, "get_history_list", lambda **kwargs: [record])
    history = asyncio.run(agent_tools.query_history(member_id=101))
    assert history["total_count"] == history["rejected_count"] == 1
    assert history["usable_count"] == 0
    assert history["records"][0]["rejected"] is True
    context = {"member_id": 101, "_account_member_ids": [101],
               "diagnosis": {"member_id": 101, "history_id": 12, "rejected": True}}
    result = asyncio.run(agent_tools.agent.run("查历史", context=context))
    combined = json.dumps([history, result], ensure_ascii=False)
    assert "拒诊旧特征" not in combined and "拒诊旧体质" not in combined and "拒诊旧建议" not in combined
    assert "信息不足" in result["summary"] and record["created_at"] in result["summary"]
    trend = asyncio.run(agent_tools.agent.run("有没有变好", context=context))
    assert "数据不足" in trend["summary"] and "0 条可用记录" in trend["summary"]
    assert "改善" not in trend["summary"] and "稳定" not in trend["summary"]


def test_trend_tool_excludes_rejected_records_and_requires_two_usable_observations():
    accepted = {"date": "2026-01-01 12:00:00", "color": "淡红舌", "coated": "白苔",
                "crack": "无裂纹", "indent": "无齿痕", "rejected": False}
    rejected = {"date": "2026-01-02 12:00:00", "color": "拒诊旧特征", "rejected": True}
    second = {**accepted, "date": "2026-01-03 12:00:00"}
    insufficient = asyncio.run(agent_tools.generate_trend_analysis([accepted, rejected]))
    assert insufficient["trend_direction"] == "unknown" and insufficient["total_records"] == 1
    result = asyncio.run(agent_tools.generate_trend_analysis([accepted, rejected, second]))
    assert result["total_records"] == 2 and result["trend_direction"] == "stable"
    assert result["key_changes"] == []
    assert "拒诊旧特征" not in json.dumps(result, ensure_ascii=False)
