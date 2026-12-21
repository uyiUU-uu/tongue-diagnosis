// Isolated real statistics helper: no service, account or business database.
const fs = require('node:fs');
const vm = require('node:vm');
const assert = require('node:assert/strict');
const path = require('node:path');
const root = path.resolve(__dirname, '..');
const source = fs.readFileSync(path.join(root, 'web/static/js/statistics.js'), 'utf8');
const tick = () => new Promise(resolve => setImmediate(resolve));

function page() {
  const elements = new Map(), requests = [];
  function node() {
    return { style: {}, textContent: '', children: [], setAttribute() {},
      appendChild(child) { this.children.push(child); if (child.id) elements.set(child.id, child); } };
  }
  function get(id) {
    if (!elements.has(id)) { const n = node(); n.parentNode = node(); elements.set(id, n); }
    return elements.get(id);
  }
  const scope = { document: { getElementById: get, createElement: node },
    fetch(url) {
      let resolve, reject;
      const promise = new Promise((yes, no) => { resolve = yes; reject = no; });
      requests.push({ url, resolve: data => resolve({ ok: true, json: () => Promise.resolve(data) }), reject });
      return promise;
    }, Promise, Number, encodeURIComponent };
  scope.window = scope;
  vm.createContext(scope); vm.runInContext(source, scope);
  return { load: scope.tongueLoadStatistics, requests, get };
}
const options = memberId => ({ memberId, countId: 'count', lastId: 'last', constitutionId: 'constitution' });
const reply = (memberId, count, latest = null) => ({ code: 0, data: {
  scope: memberId == null ? 'account' : 'member', member_id: memberId,
  total_records: count, latest_record: latest,
} });

(async () => {
  const p = page();
  const first = p.load(options(5));
  assert.equal(p.requests[0].url, '/api/v1/history/stats?member_id=5');
  p.requests[0].resolve(reply(5, 502, { created_at: '2026-03-01 12:00:00', rejected: true, constitution: 'must not show' }));
  await first;
  assert.equal(p.get('count').textContent, '502');
  assert.equal(p.get('last').textContent, '03-01');
  assert.equal(p.get('constitution').textContent, '信息不足');

  const refresh = p.load(options(5));
  p.requests[1].reject(new Error('offline'));
  await refresh;
  assert.equal(p.get('count').textContent, '502', 'failed refresh preserves real totals');
  const status = p.get('countStatus');
  assert.match(status.textContent, /加载失败/);
  const retry = status.children.at(-1);
  assert.equal(retry.textContent, '重试');
  retry.onclick();
  p.requests[2].resolve(reply(5, 0));
  await tick();
  assert.equal(p.get('count').textContent, '0', 'only a successful empty response means zero');
  const emptyRefresh = p.load(options(5)); p.requests[3].reject(new Error('offline'));
  await emptyRefresh;
  assert.equal(p.get('count').textContent, '0', 'a previously confirmed zero remains valid on refresh failure');

  const older = p.load(options(6));
  const newer = p.load(options(7));
  p.requests[5].resolve(reply(7, 3)); await newer;
  p.requests[4].resolve(reply(6, 900)); await older;
  assert.equal(p.get('count').textContent, '3', 'late member responses never overwrite the current member');
  const wrongScope = p.load(options(7));
  p.requests[6].resolve(reply(8, 999)); await wrongScope;
  assert.equal(p.get('count').textContent, '3');
  assert.match(p.get('countStatus').textContent, /加载失败/);

  const fresh = page();
  const failed = fresh.load(options(2)); fresh.requests[0].reject(new Error('offline')); await failed;
  assert.equal(fresh.get('count').textContent, '--', 'initial failure must not look like no records');
  await fresh.load(options(0)); assert.equal(fresh.requests.length, 1, 'unselected member does not query account totals');
  assert.match(fresh.get('countStatus').textContent, /请先选择成员/);
  const account = fresh.load(options(undefined));
  assert.equal(fresh.requests[1].url, '/api/v1/history/stats');
  fresh.requests[1].resolve(reply(undefined, 42, { member_name: 'archived member', created_at: '2026-06-01', rejected: false, constitution: 'reference' })); await account;
  assert.equal(fresh.get('count').textContent, '42');
  assert.equal(fresh.get('last').textContent, 'archived member · 06-01');
  assert.equal(fresh.get('constitution').textContent, 'archived member · reference');

  for (const file of ['web/desktop.html', 'web/app.html', 'web/profile.html']) {
    assert.match(fs.readFileSync(path.join(root, file), 'utf8'), /\/static\/js\/statistics\.js/);
  }
  for (const file of ['web/desktop.html', 'web/static/js/app.js', 'web/profile.html']) {
    assert.doesNotMatch(fs.readFileSync(path.join(root, file), 'utf8'), /history\?limit=999/);
  }
  console.log('Statistics UI: totals, retry, empty/error distinction and stale/scope guards passed');
})().catch(error => { console.error(error); process.exitCode = 1; });
