/* Archived history is a separate read-only view. It never selects an active member. */
(function () {
  'use strict';
  function positiveId(value) {
    if (typeof value === 'boolean' || !/^\d+$/.test(String(value))) return 0;
    var id = Number(value);
    return Number.isSafeInteger(id) && id > 0 ? id : 0;
  }
  function element(tag, text, className) {
    var node = document.createElement(tag);
    if (text != null) node.textContent = String(text);
    if (className) node.className = className;
    return node;
  }
  function button(text, action) {
    var node = element('button', text, 'archive-history-button');
    node.type = 'button'; node.onclick = action;
    return node;
  }
  function request(url) {
    return fetch(url).then(function (response) {
      if (response.ok === false) throw new Error('archive request failed');
      return response.json();
    }).then(function (payload) {
      if (!payload || payload.code !== 0) throw new Error('archive response failed');
      return payload.data;
    });
  }

  window.tongueCreateArchiveHistory = function (host, options) {
    options = options || {};
    var opened = false, loaded = false, members = new Map(), memberId = 0;
    var membersSequence = 0, recordsSequence = 0, detailSequence = 0;
    var section = element('section', null, 'archive-history');
    section.setAttribute('aria-label', '归档成员历史记录');
    var toggle = button('查看归档成员记录', function () { setOpen(!opened); });
    toggle.id = 'archiveHistoryToggle'; toggle.setAttribute('aria-expanded', 'false');
    toggle.setAttribute('aria-controls', 'archiveHistoryPanel');
    var panel = element('div', null, 'archive-history-panel'); panel.id = 'archiveHistoryPanel'; panel.hidden = true;
    var notice = element('p', '这里仅查阅已归档成员的原有记录，不会切换当前分析成员。归档记录为只读，不提供分析、咨询或删除操作。', 'archive-history-notice');
    var controls = element('div', null, 'archive-history-controls');
    var label = element('label', '已归档成员：'); label.setAttribute('for', 'archiveHistorySelect');
    var select = element('select'); select.id = 'archiveHistorySelect'; select.disabled = true;
    select.onchange = function () { selectMember(select.value); };
    var refresh = button('刷新归档列表', function () { reloadMembers(); }); refresh.id = 'archiveHistoryRefresh';
    controls.appendChild(label); controls.appendChild(select); controls.appendChild(refresh);
    var status = element('div', null, 'archive-history-status'); status.id = 'archiveHistoryStatus';
    status.setAttribute('role', 'status'); status.setAttribute('aria-live', 'polite');
    var count = element('div', null, 'archive-history-count'); count.id = 'archiveHistoryCount';
    var list = element('div'); list.id = 'archiveHistoryList';
    var detail = element('div', null, 'archive-history-detail'); detail.id = 'archiveHistoryDetail'; detail.hidden = true;
    panel.appendChild(notice); panel.appendChild(controls); panel.appendChild(status);
    panel.appendChild(count); panel.appendChild(list); panel.appendChild(detail);
    section.appendChild(toggle); section.appendChild(panel);
    var header = null;
    Array.prototype.some.call(host.children || [], function (child) {
      var classes = ' ' + (child.className || '') + ' ';
      if (classes.indexOf(' app-header ') >= 0 || classes.indexOf(' page-member-bar ') >= 0) {
        header = child;
        if (classes.indexOf(' app-header ') >= 0) section.className += ' archive-history-mobile';
        return true;
      }
      return false;
    });
    host.insertBefore(section, header ? header.nextSibling : host.firstChild);

    function message(node, text, retry) {
      node.textContent = text;
      if (retry) node.appendChild(button('重试', retry));
    }
    function clearRecords() {
      recordsSequence += 1; detailSequence += 1;
      list.textContent = ''; count.textContent = '';
      detail.textContent = ''; detail.hidden = true;
    }
    function setOpen(value) {
      opened = !!value; panel.hidden = !opened;
      toggle.textContent = opened ? '收起归档成员记录' : '查看归档成员记录';
      toggle.setAttribute('aria-expanded', String(opened));
      if (!opened) {
        membersSequence += 1; clearRecords(); loaded = false;
        return Promise.resolve(false);
      }
      return loaded ? Promise.resolve(true) : reloadMembers();
    }
    function reloadMembers() {
      var own = ++membersSequence, previous = memberId;
      loaded = false; memberId = 0; members.clear(); clearRecords();
      select.textContent = ''; select.disabled = true;
      message(status, '正在加载归档成员…');
      return request('/api/v1/members?include_inactive=true').then(function (data) {
        if (!opened || own !== membersSequence) return false;
        if (!Array.isArray(data)) throw new Error('invalid member list');
        data.forEach(function (member) {
          var id = positiveId(member.id);
          if (id && (member.is_active === 0 || member.is_active === false || member.is_active === '0')) members.set(id, member);
        });
        loaded = true;
        if (!members.size) { message(status, '暂无已归档成员。'); return true; }
        members.forEach(function (member, id) {
          var option = element('option', (member.name || '未命名成员') + '（已归档）');
          option.value = String(id); select.appendChild(option);
        });
        select.disabled = false;
        var desired = options.memberId != null ? positiveId(options.memberId) : previous;
        // A URL hint is only a hint. Never query a member absent from the authorised list.
        if (options.memberId != null && !members.has(desired)) {
          select.value = ''; message(status, '该归档成员不存在或无权查看，请选择列表中的归档成员。');
          options.memberId = null;
          return false;
        }
        options.memberId = null;
        return selectMember(members.has(desired) ? desired : members.keys().next().value);
      }).catch(function () {
        if (!opened || own !== membersSequence) return false;
        members.clear(); memberId = 0; select.disabled = true;
        message(status, '归档成员加载失败。', reloadMembers);
        return false;
      });
    }
    function loadCount(id, own) {
      message(count, '正在核对记录总数…');
      return request('/api/v1/history/stats?member_id=' + id).then(function (data) {
        if (!opened || own !== recordsSequence || memberId !== id) return false;
        if (!data || data.scope !== 'member' || positiveId(data.member_id) !== id ||
            !Number.isSafeInteger(data.total_records) || data.total_records < 0) throw new Error('invalid count scope');
        message(count, '共 ' + data.total_records + ' 条已保存记录；下方最多显示最近 500 条。');
        return true;
      }).catch(function () {
        if (opened && own === recordsSequence && memberId === id) {
          message(count, '记录总数加载失败；列表仅显示最近 500 条以内的记录。', function () { loadCount(id, own); });
        }
        return false;
      });
    }
    function selectMember(value) {
      var id = positiveId(value);
      clearRecords(); memberId = 0;
      if (!opened || !members.has(id)) {
        message(status, '请从归档列表选择成员。'); return Promise.resolve(false);
      }
      memberId = id; select.value = String(id);
      var own = recordsSequence;
      var name = members.get(id).name || '未命名成员';
      message(status, '正在加载 ' + name + ' 的归档记录…');
      var total = loadCount(id, own);
      var records = request('/api/v1/history?limit=500&member_id=' + id).then(function (data) {
        if (!opened || own !== recordsSequence || memberId !== id) return false;
        if (!Array.isArray(data) || data.some(function (record) { return positiveId(record.member_id) !== id || !positiveId(record.id); })) {
          throw new Error('invalid history scope');
        }
        message(status, data.length ? name + '（已归档）· 只读记录' : name + '（已归档）暂无已保存记录。');
        data.forEach(function (record) {
          var title = (record.created_at || '时间未记录') + ' · ' + (record.rejected ? '信息不足' : record.constitution || '舌象分析记录');
          var item = button(title + ' · 查看详情', function () { showRecord(record.id); });
          item.className += ' archive-history-record'; item.setAttribute('data-history-id', record.id);
          list.appendChild(item);
        });
        return true;
      }).catch(function () {
        if (opened && own === recordsSequence && memberId === id) {
          message(status, '归档记录加载失败。', function () { selectMember(id); });
        }
        return false;
      });
      return Promise.all([total, records]).then(function (results) { return results[1]; });
    }
    function showRecord(value) {
      var id = positiveId(value), requestedMember = memberId, own = ++detailSequence;
      if (!opened || !id || !members.has(requestedMember)) return Promise.resolve(false);
      detail.hidden = false; message(detail, '正在加载记录详情…');
      return request('/api/v1/history/' + id).then(function (record) {
        if (!opened || own !== detailSequence || requestedMember !== memberId) return false;
        if (!record || positiveId(record.id) !== id || positiveId(record.member_id) !== requestedMember) throw new Error('invalid detail scope');
        detail.textContent = '';
        detail.appendChild(element('h3', (members.get(requestedMember).name || '未命名成员') + ' · 已归档 · 只读'));
        detail.appendChild(element('p', record.created_at || '时间未记录'));
        if (record.rejected) {
          detail.appendChild(element('p', '本次信息不足，未形成可参考的舌象结论，未纳入变化趋势。'));
        } else {
          ['color', 'coated', 'crack', 'indent'].forEach(function (task, index) {
            if (record[task + '_name']) detail.appendChild(element('p', ['舌色', '苔色', '裂纹', '齿痕'][index] + '：' + record[task + '_name']));
          });
          if (record.constitution) detail.appendChild(element('p', '体质倾向：' + record.constitution));
          if (record.suggestion) detail.appendChild(element('p', record.suggestion));
          var report = record.health_report || {};
          [['diet_advice', '饮食建议'], ['lifestyle_advice', '作息建议'], ['review_advice', '复查建议']].forEach(function (pair) {
            if (report[pair[0]]) detail.appendChild(element('p', pair[1] + '：' + report[pair[0]]));
          });
        }
        if (typeof record.image_url === 'string' && record.image_url.indexOf('/uploads/') === 0) {
          var image = element('img'); image.alt = '归档记录原始舌照';
          image.src = window.tongueImgUrl ? window.tongueImgUrl(record.image_url) : record.image_url;
          image.onerror = function () { image.hidden = true; };
          detail.appendChild(image);
        }
        detail.appendChild(button('收起详情', function () { detailSequence += 1; detail.hidden = true; detail.textContent = ''; }));
        return true;
      }).catch(function () {
        if (opened && own === detailSequence && requestedMember === memberId) {
          message(detail, '记录详情加载失败或已不可访问。', function () { showRecord(id); });
        }
        return false;
      });
    }
    if (options.open || options.memberId != null) setOpen(true);
    return { setOpen: setOpen, reloadMembers: reloadMembers, selectMember: selectMember, showRecord: showRecord };
  };

  function mount() {
    var host = document.getElementById('archiveHistoryHost') || document.getElementById('page-history');
    if (!host || document.getElementById('archiveHistoryToggle')) return;
    if (!document.getElementById('archiveHistoryStyle')) {
      var style = element('style'); style.id = 'archiveHistoryStyle';
      style.textContent = '.archive-history{margin:0 0 18px;padding:16px;background:var(--bg-card,var(--card,#fff));border:1px solid var(--border,#ddd);border-radius:12px;font-size:14px;line-height:1.7}.archive-history-mobile{margin-left:16px;margin-right:16px}.archive-history [hidden]{display:none!important}.archive-history-button{padding:8px 12px;margin:4px 6px 4px 0;border:1px solid var(--border,#ddd);border-radius:8px;background:var(--bg-input,#faf7f2);color:var(--text,#333);font:inherit;cursor:pointer;text-align:left}.archive-history-panel{margin-top:12px}.archive-history-notice,.archive-history-count{font-size:12px;color:var(--text-secondary,var(--text-light,#666));margin:8px 0}.archive-history-controls{display:flex;align-items:center;gap:8px;flex-wrap:wrap}.archive-history-controls select{max-width:100%;padding:8px;border:1px solid var(--border,#ddd);border-radius:8px;background:var(--bg-card,#fff);color:var(--text,#333);font:inherit}.archive-history-status{margin:10px 0}.archive-history-record{display:block;width:100%;overflow-wrap:anywhere}.archive-history-detail{margin-top:12px;padding:14px;border:1px solid var(--border,#ddd);border-radius:8px;overflow-wrap:anywhere}.archive-history-detail h3{font-size:16px}.archive-history-detail p{margin:6px 0;white-space:pre-wrap}.archive-history-detail img{display:block;width:100%;max-width:300px;height:auto;margin:12px 0;border-radius:8px}@media print{.archive-history{display:none!important}}';
      document.head.appendChild(style);
    }
    var params = new URLSearchParams(window.location.search || '');
    window.tongueArchiveHistory = window.tongueCreateArchiveHistory(host, {
      open: params.get('archives') === '1', memberId: params.has('archived_member_id') ? params.get('archived_member_id') : null
    });
  }
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', mount);
  else mount();
})();
