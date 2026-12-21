"""Chat uses canonical labels and keeps member/source state per response."""
import asyncio
import itertools

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from api.routers import chat
from api.services.classification import DISPLAY_MAP
from api.services.diagnosis_context import constitution_type, normalize_diagnosis, raw_feature
from api.services.health_report import _infer_constitution
from api.services.llm.service import LLMService
from api.services.agent_tools import _infer_constitution as agent_constitution, agent, sanitize_member_scope


COMBINATIONS = list(itertools.product(*[list(labels) for labels in DISPLAY_MAP.values()]))


@pytest.mark.parametrize('labels', COMBINATIONS)
def test_report_fallback_agent_share_constitution(labels):
    display = [DISPLAY_MAP[task][raw] for task, raw in zip(DISPLAY_MAP, labels)]
    diagnosis = {task: {'name': name} for task, name in zip(DISPLAY_MAP, display)}
    expected = _infer_constitution(*labels)['type']
    assert constitution_type(diagnosis) == expected
    assert LLMService._fallback_infer_constitution(*display) == expected
    assert agent_constitution(*display) == expected


def test_negative_labels_do_not_trigger_positive_safety_rules():
    diagnosis = {task: {'name_raw': raw} for task, raw in
                 [('color', 'red'), ('coated', 'white'), ('crack', 'normal'), ('indent', 'normal')]}
    normalized = normalize_diagnosis(diagnosis)
    assert normalized['health_report']['constitution']['type'] == '平和质'
    assert LLMService().guard_answer({'diagnosis': diagnosis}, '日常可以适量喝冷饮。')[1] == ''
    diagnosis['indent']['name_raw'] = 'indentation'
    assert LLMService().guard_answer({'diagnosis': diagnosis}, '日常可以适量喝冷饮。')[1]


@pytest.mark.parametrize('value', [None, [], {'name_raw': []}, {'name': []}, '无齿痕但有些疑问'])
def test_unrecognized_feature_is_not_inferred_from_substrings(value):
    assert raw_feature('indent', value) == ''


def test_raw_labels_override_inconsistent_display_and_constitution():
    diagnosis = {task: {'name_raw': raw, 'name': '齿痕舌'} for task, raw in
                 [('color', 'red'), ('coated', 'white'), ('crack', 'normal'), ('indent', 'normal')]}
    diagnosis['health_report'] = {'constitution': {'type': '脾虚湿困'}}
    normalized = normalize_diagnosis(diagnosis)
    assert normalized['indent']['name'] == '无齿痕'
    assert normalized['health_report']['constitution']['type'] == '平和质'


def test_sources_remain_local_during_interleaved_responses_and_early_return(monkeypatch):
    async def exercise():
        template = LLMService()
        first, second = template.for_request(), template.for_request()
        for service in (first, second):
            async def unavailable(): return False
            async def answer(message, context):
                yield message
            monkeypatch.setattr(service, 'check_available', unavailable)
            monkeypatch.setattr(service, '_guarded_fallback', answer)
            monkeypatch.setattr(service, '_search_knowledge', lambda message, context: [{'title': message}])
        a = first.chat_stream('A')
        b = second.chat_stream('B')
        assert await anext(a) == 'A'
        assert await anext(b) == 'B'
        assert first.get_sources() == [{'title': 'A'}]
        assert second.get_sources() == [{'title': 'B'}]
        await a.aclose()
        await b.aclose()
        _ = [part async for part in first.chat_stream('游戏')]
        assert first.get_sources() == []
    asyncio.run(exercise())


def test_request_services_do_not_add_context_variables():
    from contextvars import copy_context
    template = LLMService()
    before = len(copy_context())
    for index in range(100):
        service = template.for_request()
        service._current_sources = [{'title': f'test-source-{index}'}]
        assert service.get_sources() == [{'title': f'test-source-{index}'}]
    assert len(copy_context()) == before
    assert template.get_sources() == []


def test_shared_service_sources_remain_isolated_across_tasks():
    async def exercise():
        shared = LLMService()
        async def response(title):
            shared._current_sources = [{'title': title}]
            await asyncio.sleep(0)
            return shared.get_sources()
        results = await asyncio.gather(response('first'), response('second'))
        assert results == [[{'title': 'first'}], [{'title': 'second'}]]
        assert shared.get_sources() == []
    asyncio.run(exercise())


def test_empty_member_scope_never_calls_tools(monkeypatch):
    context = {'_account_member_ids': [], 'member_id': 1, 'diagnosis': {'member_id': 1}}
    sanitize_member_scope(context)
    assert 'member_id' not in context and 'diagnosis' not in context
    result = asyncio.run(agent.run('查历史', context))
    assert result['tool_results'] == []
    assert result['intent'] == 'no_members'


@pytest.fixture
def member_scope(monkeypatch):
    monkeypatch.setattr(chat.auth, 'get_account_member_ids', lambda user: [101, 102])
    monkeypatch.setattr(chat.database, 'get_member', lambda mid: {'id': mid, 'name': f'member-{mid}'})


def test_context_selects_requested_member_and_rejects_other_member(member_scope):
    assert chat._prepare_context({'member_id': 102}, {'id': 1})['member_id'] == 102
    assert chat._prepare_context({'member': {'id': 102}}, {'id': 1})['member_id'] == 102
    with pytest.raises(ValueError):
        chat._prepare_context({'member_id': 999}, {'id': 1})
    assert 'diagnosis' not in chat._prepare_context(
        {'member_id': 102, 'diagnosis': {'member_id': 101}}, {'id': 1})


def test_history_diagnosis_is_resolved_from_server_and_bound_to_member(member_scope, monkeypatch):
    record = {'id': 11, 'member_id': 102, 'rejected': False, 'health_report': {},
              'color_raw': 'red', 'coated_raw': 'white', 'crack_raw': 'normal', 'indent_raw': 'normal'}
    monkeypatch.setattr(chat.database, 'get_history_detail', lambda hid: record if hid == 11 else None)
    context = chat._prepare_context({'member_id': 102, 'diagnosis': {
        'history_id': 11, 'color': {'name_raw': 'crimson'}}}, {'id': 1})
    assert context['diagnosis']['color']['name_raw'] == 'red'
    with pytest.raises(ValueError):
        chat._prepare_context({'member_id': 101, 'diagnosis': {'history_id': 11}}, {'id': 1})


def test_auth_disabled_errors_recover_and_member_change_clears_chat(member_scope, monkeypatch):
    monkeypatch.setattr(chat.settings, 'auth_enabled', False)
    observations = []
    async def answer(ws, message, history, context):
        observations.append((context['member_id'], list(history)))
        history.append({'role': 'assistant', 'content': 'reply'})
        await ws.send_json({'type': 'done'})
    monkeypatch.setattr(chat, '_llm_chat_flow', answer)
    app = FastAPI()
    app.include_router(chat.router)
    with TestClient(app) as client, client.websocket_connect('/api/v1/chat/ws') as ws:
        ws.send_text('{invalid')
        assert ws.receive_json()['type'] == 'error'
        assert ws.receive_json()['type'] == 'done'
        ws.send_json({'type': 'context', 'data': {'member_id': 101}})
        assert ws.receive_json()['type'] == 'context_updated'
        ws.send_json({'message': '你好'})
        assert ws.receive_json()['type'] == 'done'
        ws.send_json({'type': 'context', 'data': {'member_id': 102}})
        assert ws.receive_json()['type'] == 'context_updated'
        ws.send_json({'message': '你好'})
        assert ws.receive_json()['type'] == 'done'
    assert [mid for mid, _ in observations] == [101, 102]
    assert all(len(history) == 1 for _, history in observations)


def test_interactive_rag_returns_source_cards_and_summaries(monkeypatch):
    from api.services.knowledge_base import kb
    diagnosis = {task: {'name_raw': raw} for task, raw in
                 [('color', 'red'), ('coated', 'white'), ('crack', 'normal'), ('indent', 'normal')]}
    service = LLMService()
    source = {'title': '合成测试文献', 'excerpt': '合成片段用于验证来源展示。', 'category': '测试'}
    monkeypatch.setattr(service, '_precise_rag_search', lambda *_: [dict(source)])
    monkeypatch.setattr(kb, 'get_citations_for_diagnosis', lambda *_: [])
    async def unavailable(): return False
    monkeypatch.setattr(service, 'check_available', unavailable)
    monkeypatch.setattr(chat.llm_service, 'for_request', lambda: service)
    class Socket:
        def __init__(self): self.events = []
        async def send_text(self, text):
            import json
            self.events.append(json.loads(text))
    ws = Socket()
    async def exercise():
        await chat._llm_chat_flow(ws, '可以喝茶吗', [], {'diagnosis': diagnosis})
        assert service.get_sources()[0]['title'] == source['title']
    asyncio.run(exercise())
    cards = [event for event in ws.events if event['type'] == 'sources']
    assert len(cards) == 1
    assert cards[0]['data'][0]['title'] == source['title']
    assert cards[0]['data'][0]['summary']


@pytest.mark.parametrize('answer', ['避免冷饮。', '冷饮不宜多喝。', '忌生冷冰饮。', '少喝冷饮。'])
def test_safety_preserves_negation_in_current_clause(answer):
    diagnosis = {task: {'name_raw': raw} for task, raw in
                 [('color', 'red'), ('coated', 'white'), ('crack', 'normal'), ('indent', 'indentation')]}
    assert not LLMService().guard_answer({'diagnosis': diagnosis}, answer)[1]


@pytest.mark.parametrize('answer', ['不要熬夜。建议喝冷饮。', '建议喝冷饮。不要熬夜。',
                                  '不要熬夜；建议喝冷饮。', '不要熬夜\n建议喝冷饮。'])
def test_safety_negation_does_not_cross_clause_boundary(answer):
    diagnosis = {task: {'name_raw': raw} for task, raw in
                 [('color', 'red'), ('coated', 'white'), ('crack', 'normal'), ('indent', 'indentation')]}
    assert LLMService().guard_answer({'diagnosis': diagnosis}, answer)[1]


def test_runtime_failure_returns_public_error_and_next_message_works(member_scope, monkeypatch):
    monkeypatch.setattr(chat.settings, 'auth_enabled', False)
    calls = []
    async def answer(ws, message, history, context):
        calls.append(message)
        if len(calls) == 1:
            raise RuntimeError('synthetic_internal_details')
        await ws.send_json({'type': 'done'})
    monkeypatch.setattr(chat, '_llm_chat_flow', answer)
    app = FastAPI()
    app.include_router(chat.router)
    with TestClient(app) as client, client.websocket_connect('/api/v1/chat/ws') as ws:
        ws.send_json({'message': '你好'})
        error = ws.receive_json()
        assert error == {'type': 'error', 'content': '处理失败，请稍后重试', 'context_invalid': False}
        assert ws.receive_json()['type'] == 'done'
        ws.send_json({'message': '继续聊天'})
        assert ws.receive_json()['type'] == 'done'
    assert calls == ['你好', '继续聊天']


def test_disconnect_is_not_reported_as_a_runtime_failure(member_scope, monkeypatch):
    import json
    from fastapi import WebSocketDisconnect
    monkeypatch.setattr(chat.settings, 'auth_enabled', False)
    async def disconnect(*_): raise WebSocketDisconnect()
    monkeypatch.setattr(chat, '_llm_chat_flow', disconnect)
    class Socket:
        query_params = {}
        def __init__(self): self.events = []
        async def accept(self): pass
        async def receive_text(self): return json.dumps({'message': '你好'})
        async def send_text(self, text): self.events.append(text)
    ws = Socket()
    asyncio.run(chat.chat_websocket(ws))
    assert ws.events == []
