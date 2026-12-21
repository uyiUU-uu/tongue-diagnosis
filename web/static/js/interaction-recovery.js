/* Loading failures and consent continuations are separate, observable states. */
(function () {
  'use strict';
  var histories = Object.create(null);
  function positiveId(value) {
    return (typeof value === 'number' || typeof value === 'string' && /^[1-9]\d*$/.test(value)) &&
      Number.isSafeInteger(Number(value)) && Number(value) > 0;
  }
  window.tongueLoadHistory = function (options) {
    var list = document.getElementById(options.listId || 'historyList');
    if (!list) return Promise.resolve(false);
    var key = options.listId || 'historyList';
    var state = histories[key] || (histories[key] = { sequence: 0, scope: '', hasResult: false });
    var own = ++state.sequence;
    var scope = String(options.memberId || 0) + ':' + String(options.scopeVersion || 0);
    var status = document.getElementById(key + 'Status');
    if (!status) {
      status = document.createElement('div'); status.id = key + 'Status';
      status.setAttribute('role', 'status'); status.setAttribute('aria-live', 'polite');
      status.style.cssText = 'font-size:13px;line-height:1.6;margin:8px 0;';
      list.parentNode.insertBefore(status, list);
    }
    if (state.scope !== scope) { state.scope = scope; state.hasResult = false; list.textContent = ''; }
    function current() { return own === state.sequence && (!options.isCurrent || options.isCurrent()); }
    function message(text, retry) {
      status.textContent = text;
      if (retry) {
        var button = document.createElement('button'); button.type = 'button'; button.className = 'btn-sm';
        button.textContent = '重试'; button.style.marginLeft = '8px';
        button.onclick = function () { if (current()) window.tongueLoadHistory(options); };
        status.appendChild(button);
      }
    }
    if (!positiveId(options.memberId)) {
      list.textContent = ''; message(options.noMemberMessage || '请先选择家庭成员');
      return Promise.resolve(false);
    }
    message(state.hasResult ? '正在刷新历史记录…' : '正在加载历史记录…');
    return fetch('/api/v1/history?limit=50&member_id=' + Number(options.memberId)).then(function (response) {
      if (response.ok === false) { var error = new Error('request failed'); error.status = response.status; throw error; }
      return response.json();
    }).then(function (payload) {
      if (!current()) return false;
      if (!payload || payload.code !== 0 || !Array.isArray(payload.data)) {
        var error = new Error('invalid history response'); error.status = payload && payload.code; throw error;
      }
      var records = payload.data;
      if (records.some(function (record) {
        return !record || !positiveId(record.id) || Number(record.member_id) !== Number(options.memberId);
      })) throw new Error('history scope mismatch');
      list.textContent = '';
      if (!records.length) list.textContent = '暂无舌诊记录';
      else options.render(records, list);
      state.hasResult = true;
      message(records.length ? '最近 ' + records.length + ' 条记录（最多显示50条）' : '历史加载完成，暂无记录。');
      return true;
    }).catch(function (error) {
      if (!current()) return false;
      if ([401, 403, 404].indexOf(Number(error && error.status)) !== -1) {
        list.textContent = ''; state.hasResult = false;
        message('记录暂不可访问，请核对账号或成员后重试。', true);
      } else {
        message('历史记录加载失败。' + (state.hasResult ? '保留上次已加载内容，请重试。' : '请重试。'), true);
      }
      return false;
    });
  };

  window.tongueCreateConsentRecovery = function (options) {
    var pending = null, generation = 0, busy = false, version = options.version || '1.0';
    function same(request) {
      var current = options.getCurrent();
      return request && request.file && current.file === request.file &&
        current.memberId === request.memberId && current.memberVersion === request.memberVersion &&
        current.analysisId === request.analysisId;
    }
    function controls() {
      var button = document.getElementById('consentAcceptButton');
      if (button) { button.disabled = busy; button.textContent = busy ? '正在记录同意…' : pending ? '同意并继续' : '同意'; }
    }
    function invalidate() { pending = null; generation += 1; controls(); }
    function show(selectedVersion) {
      // A delayed on-load status response must not overwrite the version of
      // the analysis request that is currently awaiting consent.
      if (!pending) version = selectedVersion || version;
      var label = document.getElementById('consentVersion'); if (label) label.textContent = version;
      var overlay = document.getElementById('consentOverlay'); if (overlay) overlay.style.display = 'flex';
      controls();
    }
    function hide() { var overlay = document.getElementById('consentOverlay'); if (overlay) overlay.style.display = 'none'; }
    function requireConsent(request, selectedVersion) {
      generation += 1;
      version = selectedVersion || version;
      // A server that still refuses a continued request must not trigger a retry loop.
      pending = same(request) && !request.afterConsent ? request : null;
      show();
    }
    function accept() {
      if (busy) return Promise.resolve(false);
      var candidate = pending, own = generation;
      busy = true; controls();
      return fetch('/api/v1/auth/consent', {
        method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ version: version })
      }).then(function (response) {
        if (response.ok === false) throw new Error('consent request failed');
        return response.json();
      }).then(function (payload) {
        if (!payload || payload.code !== 0) throw new Error('consent not recorded');
        var resume = own === generation && same(candidate);
        pending = null; generation += 1;
        if (options.onAccepted) options.onAccepted();
        hide();
        if (resume) {
          options.notify('已同意，继续本次分析');
          options.resume(candidate);
        } else options.notify(candidate ? '已同意；图片或成员已变化，请重新点击分析。' : '已同意数据处理条款');
        return true;
      }).catch(function () {
        options.notify('同意记录失败，请检查网络后重试。', true); return false;
      }).finally(function () { busy = false; controls(); });
    }
    return { show: show, hide: hide, require: requireConsent, accept: accept, invalidate: invalidate,
      decline: function () { invalidate(); hide(); options.notify('未同意条款，上传与诊断功能将不可用', true); } };
  };
})();
