/* Statistics have their own loading/error state; a failed request is not zero. */
(function () {
  'use strict';
  var generations = Object.create(null);
  var scopes = Object.create(null);

  window.tongueLoadStatistics = function (options) {
    var key = options.countId;
    var ownGeneration = (generations[key] || 0) + 1;
    generations[key] = ownGeneration;
    var count = document.getElementById(key);
    var last = document.getElementById(options.lastId);
    var constitution = document.getElementById(options.constitutionId);
    if (!count) return Promise.resolve(false);
    var scope = options.memberId == null ? 'account' : 'member:' + options.memberId;
    function current() {
      return generations[key] === ownGeneration && (!options.isCurrent || options.isCurrent());
    }
    function status(message, canRetry) {
      var node = document.getElementById(key + 'Status');
      if (!node) {
        node = document.createElement('div');
        node.id = key + 'Status';
        node.setAttribute('role', 'status');
        node.setAttribute('aria-live', 'polite');
        node.style.cssText = 'font-size:12px;line-height:1.5;margin-top:6px;';
        count.parentNode.appendChild(node);
      }
      node.textContent = message;
      node.style.display = message ? 'block' : 'none';
      if (canRetry) {
        var retry = document.createElement('button');
        retry.type = 'button';
        retry.textContent = '重试';
        retry.style.cssText = 'margin-left:6px;cursor:pointer;';
        retry.onclick = function () { window.tongueLoadStatistics(options); };
        node.appendChild(retry);
      }
    }
    if (scopes[key] !== scope || !count.textContent) {
      count.textContent = '--';
      if (last) last.textContent = '-';
      if (constitution) constitution.textContent = '-';
    }
    scopes[key] = scope;
    if (options.memberId === 0) {
      status('请先选择成员', false);
      return Promise.resolve(false);
    }
    count.title = options.memberId == null ? '全家庭累计分析次数（含已归档成员）' : '当前成员累计分析次数';
    status('加载中…', false);
    var url = '/api/v1/history/stats' + (options.memberId == null ? '' : '?member_id=' + encodeURIComponent(options.memberId));
    return fetch(url).then(function (response) {
      if (response.ok === false) throw new Error('statistics request failed');
      return response.json();
    }).then(function (payload) {
      if (!current()) return false;
      var data = payload && payload.data;
      if (payload.code !== 0 || !data || !Number.isSafeInteger(data.total_records) || data.total_records < 0) {
        throw new Error('invalid statistics response');
      }
      if ((options.memberId == null && data.scope !== 'account') ||
          (options.memberId != null && (data.scope !== 'member' || Number(data.member_id) !== Number(options.memberId)))) {
        throw new Error('statistics scope mismatch');
      }
      count.textContent = String(data.total_records);
      var latest = data.latest_record;
      var memberPrefix = options.memberId == null && latest && latest.member_name ? latest.member_name + ' · ' : '';
      if (last) last.textContent = latest && latest.created_at ? memberPrefix + latest.created_at.substring(5, 10) : '-';
      if (constitution) constitution.textContent = latest ? memberPrefix + (latest.rejected ? '信息不足' : latest.constitution || '-') : '-';
      status('', false);
      return true;
    }).catch(function () {
      if (current()) status('统计加载失败，请重试。', true);
      return false;
    });
  };
})();
