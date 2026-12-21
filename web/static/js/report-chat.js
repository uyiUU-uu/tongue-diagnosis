/* A report must be acknowledged by the server before a question can be sent. */
(function () {
  'use strict';
  var state = { ready: false, waiting: false, blocked: false, selecting: false, mode: 'auto', report: null, binding: null, sequence: 0, expected: null, error: '' };
  var deepLinkRead = false;
  function positive(value) { return (typeof value === 'number' || typeof value === 'string' && /^[1-9]\d*$/.test(value)) && Number.isSafeInteger(Number(value)) && Number(value) > 0; }
  function render() {
    var text = document.getElementById('chatReportBindingText');
    if (!text) return;
    var meta = state.binding || state.report || {};
    var name = meta.member_name || '当前成员';
    var report = meta.history_id ? '报告时间：' + (meta.created_at || '核对中') : state.mode === 'current' ? '本次尚未保存的分析' : '最近可用报告（由服务器核对）';
    if (state.error) text.textContent = '未绑定报告：' + state.error + ' 请重新选择报告，或点击“使用最近可用报告”。';
    else if (state.selecting) text.textContent = '正在核对所选报告的成员归属，请稍候。';
    else if (state.ready) text.textContent = '当前咨询：' + name + ' · ' + (meta.history_id ? (state.mode === 'selected' ? '选定报告：' : state.mode === 'auto' ? '最近可用报告：' : '报告时间：') + meta.created_at : state.mode === 'current' ? '本次未保存的分析' : '暂无已保存报告') + (meta.rejected ? ' · 本次信息不足，仅可咨询拍照与结果限制。' : ' · 仅供辅助参考。');
    else text.textContent = (state.mode === 'selected' ? '已选择：' : state.mode === 'current' ? '当前分析：' : '使用最近可用报告：') + name + ' · ' + report + ' · 等待服务器确认后可发送。';
    var latest = document.getElementById('chatUseLatestReport');
    if (latest) latest.disabled = state.selecting;
  }
  function reset(mode, report) {
    state.sequence += 1; state.ready = false; state.waiting = false; state.blocked = false; state.selecting = false;
    state.mode = mode || 'auto'; state.report = report || null; state.binding = null; state.expected = null; state.error = ''; render();
  }
  function fail(message) { state.ready = false; state.waiting = false; state.selecting = false; state.blocked = true; state.binding = null; state.error = message || '报告确认失败'; render(); }
  function begin(context) { state.ready = false; state.waiting = true; state.binding = null; state.expected = context; state.error = ''; render(); }
  function accept(meta) {
    var expected = state.expected || {}, diagnosis = expected.diagnosis || {};
    if (!state.waiting || !meta || Number(meta.member_id) !== Number(expected.member_id) ||
        (diagnosis.history_id != null && Number(meta.history_id) !== Number(diagnosis.history_id)) ||
        (meta.history_id != null && !positive(meta.history_id))) {
      fail('服务器确认的报告与所选报告不一致'); return false;
    }
    state.ready = true; state.waiting = false; state.blocked = false; state.binding = meta; state.error = ''; render(); return true;
  }
  function json(url) {
    return fetch(url).then(function(response) { if (response.ok === false) throw new Error('request failed'); return response.json(); });
  }
  function select(historyId, memberId, bridge) {
    reset('selected');
    bridge.restart();
    var own = state.sequence, version = bridge.getVersion(), initialMember = bridge.getMemberId();
    state.selecting = true; render();
    bridge.closeDetail();
    bridge.showChat();
    if (!positive(historyId) || !positive(memberId)) { fail('报告链接无效'); return Promise.resolve(false); }
    return Promise.all([json('/api/v1/members'), json('/api/v1/history/' + Number(historyId))]).then(function(responses) {
      if (own !== state.sequence || version !== bridge.getVersion() || initialMember !== bridge.getMemberId()) return false;
      var members = responses[0], detail = responses[1];
      if (members.code !== 0 || !Array.isArray(members.data) || detail.code !== 0 || !detail.data) throw new Error('unavailable');
      var member = members.data.find(function(item) { return Number(item.id) === Number(memberId) && item.is_active !== 0 && item.is_active !== false; });
      var record = detail.data;
      if (!member || Number(record.member_id) !== Number(memberId) || Number(record.id) !== Number(historyId)) throw new Error('unavailable');
      bridge.changeMember(Number(memberId));
      reset('selected', { history_id: Number(historyId), member_id: Number(memberId), member_name: member.name, created_at: record.created_at, rejected: !!record.rejected });
      bridge.setDiagnosis({ history_id: Number(historyId), member_id: Number(memberId) });
      bridge.restart();
      bridge.closeDetail(); bridge.showChat(); return true;
    }).catch(function() {
      if (own !== state.sequence || version !== bridge.getVersion() || initialMember !== bridge.getMemberId()) return false;
      fail('所选报告不存在、已归档或无权访问'); bridge.notify('无法绑定所选报告，请重新选择', true); return false;
    });
  }
  function latest(bridge) { reset('auto'); bridge.setDiagnosis(null); bridge.restart(); bridge.showChat(); }
  function deepLink(bridge) {
    if (deepLinkRead) return;
    var query = new URLSearchParams(location.search || '');
    if (!query.has('chat_history_id') && !query.has('chat_member_id')) return;
    deepLinkRead = true;
    var historyId = query.get('chat_history_id'), memberId = query.get('chat_member_id');
    if (window.history && typeof window.history.replaceState === 'function') {
      query.delete('chat_history_id'); query.delete('chat_member_id');
      window.history.replaceState(null, '', location.pathname + (query.toString() ? '?' + query.toString() : '') + (location.hash || ''));
    }
    select(historyId, memberId, bridge);
  }
  window.tongueReportChat = { state: state, reset: reset, render: render, begin: begin, accept: accept, fail: fail, select: select, latest: latest, deepLink: deepLink,
    disconnected: function() { state.ready = false; state.waiting = false; render(); } };
})();
