// Exercise the actual read-only controller with controlled responses; no business data.
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const assert = require('node:assert/strict');
const source = fs.readFileSync(path.join(__dirname, '../web/static/js/archive-history.js'), 'utf8');
const tick = () => new Promise(resolve => setImmediate(resolve));
function setup(options = {}) {
  const ids = new Map(), requests = [];
  function node(tag = 'div') {
    let text = '';
    const n = { tagName: tag.toUpperCase(), children: [], attributes: {}, style: {}, hidden: false,
      appendChild(child) { this.children.push(child); if (child.id) ids.set(child.id, child); child.parentNode = this; return child; },
      insertBefore(child) { this.children.unshift(child); if (child.id) ids.set(child.id, child); child.parentNode = this; },
      setAttribute(key, value) { this.attributes[key] = String(value); },
    };
    Object.defineProperty(n, 'textContent', { get: () => text + n.children.map(c => c.textContent).join(''), set: value => { text = String(value ?? ''); n.children = []; } });
    Object.defineProperty(n, 'innerHTML', { set() { throw new Error('untrusted HTML should never be inserted'); } });
    Object.defineProperty(n, 'firstChild', { get: () => n.children[0] });
    return n;
  }
  const scope = { document: { readyState: 'loading', addEventListener() {}, createElement: node, getElementById: id => ids.get(id) },
    location: { search: '' }, sessionStorage: { setItem() { throw new Error('archive view must not select the analysis member'); } },
    currentMemberId: 44, URLSearchParams,
    tongueImgUrl: value => value + '?fixture=1',
    fetch(url) {
      let resolve, reject;
      const promise = new Promise((yes, no) => { resolve = yes; reject = no; });
      requests.push({ url, resolve: data => resolve({ ok: true, json: () => Promise.resolve({ code: 0, data }) }), reject });
      return promise;
    },
  };
  scope.window = scope;
  vm.createContext(scope); vm.runInContext(source, scope);
  const host = node();
  return { controller: scope.tongueCreateArchiveHistory(host, options), requests, get: id => ids.get(id), scope, host };
}
const members = [{ id: 1, name: 'active', is_active: 1 }, { id: 2, name: '<img onerror=bad()>', is_active: 0 }, { id: 3, name: 'archived three', is_active: false }];
const stats = (id, total) => ({ scope: 'member', member_id: id, total_records: total });
const record = (id, member, extra = {}) => ({ id, member_id: member, created_at: '2026-10-30 12:00:00', constitution: 'fixture report', ...extra });
function last(p, route) { return p.requests.filter(r => r.url.includes(route)).at(-1); }

(async () => {
  const p = setup();
  assert.equal(p.requests.length, 0, 'the collapsed view does not fetch anything');
  const opening = p.controller.setOpen(true);
  p.requests[0].resolve(members); await tick();
  assert.equal(p.get('archiveHistorySelect').children.length, 2, 'active members excluded');
  assert.match(p.get('archiveHistorySelect').children[0].textContent, /<img onerror=bad\(\)>/);
  last(p, '/history/stats').resolve(stats(2, 502));
  last(p, '/history?').resolve([record(21, 2)]); await opening;
  assert.match(p.get('archiveHistoryCount').textContent, /共 502 条.*最近 500 条/);
  assert.equal(p.get('archiveHistoryList').children.length, 1);
  assert.equal(p.scope.currentMemberId, 44);
  const before = p.requests.length;
  await p.controller.selectMember(1); await p.controller.selectMember(999);
  assert.equal(p.requests.length, before, 'only a member from the authorised archived list can be queried');

  // Late member responses must not overwrite a newer selected archive.
  const old = p.controller.selectMember(2);
  const oldStats = last(p, '/history/stats'), oldList = last(p, '/history?');
  const current = p.controller.selectMember(3);
  last(p, '/history/stats').resolve(stats(3, 0)); last(p, '/history?').resolve([]); await current;
  oldStats.resolve(stats(2, 900)); oldList.resolve([record(22, 2)]); await old;
  assert.match(p.get('archiveHistoryStatus').textContent, /archived three.*暂无已保存记录/);
  assert.match(p.get('archiveHistoryCount').textContent, /共 0 条/);
  assert.equal(p.get('archiveHistoryList').children.length, 0);

  // An unexpected member in a response is an error, never rendered as belonging to the selected member.
  const mismatched = p.controller.selectMember(3);
  last(p, '/history/stats').resolve(stats(2, 9)); last(p, '/history?').resolve([record(21, 2)]); await mismatched;
  assert.match(p.get('archiveHistoryStatus').textContent, /加载失败/);
  assert.match(p.get('archiveHistoryCount').textContent, /总数加载失败/);
  assert.equal(p.get('archiveHistoryList').children.length, 0);
  const retry = p.get('archiveHistoryStatus').children[0];
  retry.onclick(); last(p, '/history/stats').resolve(stats(3, 1)); last(p, '/history?').resolve([record(31, 3)]); await tick();
  assert.equal(p.get('archiveHistoryList').children.length, 1);

  const detail = p.controller.showRecord(31);
  last(p, '/history/31').resolve(record(31, 3, { rejected: true, constitution: 'OLD CLINICAL CLAIM', suggestion: 'OLD SUGGESTION', health_report: { diet_advice: 'OLD DIET' } })); await detail;
  assert.match(p.get('archiveHistoryDetail').textContent, /archived three.*只读.*信息不足/);
  assert.doesNotMatch(p.get('archiveHistoryDetail').textContent, /OLD|重新拍摄|咨询|删除/);
  assert.equal(p.get('archiveHistoryDetail').children.filter(n => n.tagName === 'BUTTON').length, 1, 'only close action in rejected archived detail');

  const pendingDetail = p.controller.showRecord(31), oldDetail = last(p, '/history/31');
  const switchBack = p.controller.selectMember(2);
  last(p, '/history/stats').resolve(stats(2, 0)); last(p, '/history?').resolve([]); await switchBack;
  oldDetail.resolve(record(31, 3)); await pendingDetail;
  assert.equal(p.get('archiveHistoryDetail').hidden, true);
  assert.equal(p.get('archiveHistoryDetail').textContent, '');
  const wrongDetail = p.controller.showRecord(88);
  last(p, '/history/88').resolve(record(88, 3, { suggestion: 'WRONG MEMBER SECRET' })); await wrongDetail;
  assert.match(p.get('archiveHistoryDetail').textContent, /详情加载失败/);
  assert.doesNotMatch(p.get('archiveHistoryDetail').textContent, /WRONG MEMBER SECRET/);

  // Closing invalidates in-flight members, stats, list and detail responses.
  const reload = p.controller.reloadMembers(), reloadRequest = last(p, '/members');
  await p.controller.setOpen(false); reloadRequest.resolve(members); await reload;
  assert.equal(p.get('archiveHistoryPanel').hidden, true);
  assert.equal(p.get('archiveHistoryList').textContent, '');

  const deniedHint = setup({ memberId: 999 });
  deniedHint.requests[0].resolve(members); await tick();
  assert.match(deniedHint.get('archiveHistoryStatus').textContent, /不存在或无权查看/);
  assert.equal(deniedHint.requests.length, 1, 'an untrusted URL hint must not trigger a history request');
  const empty = setup({ open: true }); empty.requests[0].resolve([members[0]]); await tick();
  assert.match(empty.get('archiveHistoryStatus').textContent, /暂无已归档成员/);
  assert.equal(empty.requests.length, 1);
  const failure = setup({ open: true }); failure.requests[0].reject(new Error('offline')); await tick();
  assert.match(failure.get('archiveHistoryStatus').textContent, /加载失败/);
  assert.equal(failure.get('archiveHistorySelect').disabled, true);
  failure.get('archiveHistoryStatus').children[0].onclick();
  failure.requests[1].resolve([]); await tick();
  assert.match(failure.get('archiveHistoryStatus').textContent, /暂无已归档成员/);
  console.log('Archived history: authorised selection, read-only rejection, totals, errors/retry and stale response isolation passed');
})().catch(error => { console.error(error); process.exitCode = 1; });
