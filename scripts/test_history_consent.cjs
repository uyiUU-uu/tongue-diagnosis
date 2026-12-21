// Controlled failures and real page handlers; no accounts, photos or business server.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const path = require('node:path');
const read = file => fs.readFileSync(path.join(__dirname, '..', file), 'utf8');
const tick = () => new Promise(resolve => setImmediate(resolve));
function sourceFunction(source, name) {
  const start = source.indexOf('function ' + name + '(');
  assert.ok(start >= 0, name);
  const first = source.indexOf('{', start);
  let depth = 0, quote = '', comment = '';
  for (let i = first; i < source.length; i++) {
    const ch = source[i], next = source[i + 1];
    if (comment === '//') { if (ch === '\n') comment = ''; continue; }
    if (comment === '/*') { if (ch === '*' && next === '/') { comment = ''; i++; } continue; }
    if (quote) { if (ch === '\\') i++; else if (ch === quote) quote = ''; continue; }
    if (ch === '/' && (next === '/' || next === '*')) { comment = ch + next; i++; continue; }
    if (ch === '"' || ch === "'" || ch === '`') { quote = ch; continue; }
    if (ch === '{') depth++;
    if (ch === '}' && --depth === 0) return source.slice(start, i + 1);
  }
  throw new Error('Unclosed function ' + name);
}
function fixture() {
  const ids = new Map(), requests = [], notices = [], resumed = [];
  function node() {
    let value = '';
    const classes = new Set();
    const n = { children: [], style: {}, disabled: false, checked: false,
      setAttribute(key, val) { this[key] = val; }, removeAttribute(key) { delete this[key]; },
      appendChild(child) { this.children.push(child); if (child.id) ids.set(child.id, child); child.parentNode = this; },
      insertBefore(child) { this.appendChild(child); },
      classList: { add: x => classes.add(x), remove: x => classes.delete(x), contains: x => classes.has(x) },
    };
    Object.defineProperty(n, 'textContent', { get: () => value + n.children.map(x => x.textContent).join(''), set: text => { value = String(text); n.children = []; } });
    return n;
  }
  const get = id => { if (!ids.has(id)) { const n = node(); n.id = id; ids.set(id, n); } return ids.get(id); };
  const parent = node(); parent.appendChild(get('historyList'));
  const scope = { console, Number, document: { getElementById: get, createElement: node },
    fetch(url, init) {
      let resolve, reject;
      const promise = new Promise((yes, no) => { resolve = yes; reject = no; });
      requests.push({ url, init, reject, resolve(data, status = 200) { resolve({ ok: status < 400, status, json: () => Promise.resolve(data) }); } });
      return promise;
    },
  };
  scope.window = scope; vm.createContext(scope); vm.runInContext(read('web/static/js/interaction-recovery.js'), scope);
  return { scope, get, requests, notices, resumed };
}
async function historyChecks() {
  const t = fixture(), s = t.scope;
  let member = 1, version = 0;
  function load() {
    const selected = member, revision = version;
    return s.tongueLoadHistory({ memberId: selected, scopeVersion: revision,
      isCurrent: () => member === selected && version === revision,
      render(records, list) { list.textContent = records.map(r => r.created_at).join(','); } });
  }
  let loading = load();
  assert.match(t.get('historyListStatus').textContent, /正在加载/);
  t.requests.at(-1).resolve({ code: 0, data: [{ id: 11, member_id: 1, created_at: 'member-one' }] }); await loading;
  assert.equal(t.get('historyList').textContent, 'member-one');
  loading = load(); t.requests.at(-1).resolve({}, 503); await loading;
  assert.equal(t.get('historyList').textContent, 'member-one');
  assert.match(t.get('historyListStatus').textContent, /加载失败.*保留上次/);
  t.get('historyListStatus').children[0].onclick();
  t.requests.at(-1).resolve({ code: 0, data: [] }); await tick();
  assert.equal(t.get('historyList').textContent, '暂无舌诊记录');
  assert.match(t.get('historyListStatus').textContent, /加载完成/);

  const old = load(), oldRequest = t.requests.at(-1);
  member = 2; version += 1; const next = load();
  assert.equal(t.get('historyList').textContent, '', 'member switch clears the old list immediately');
  t.requests.at(-1).reject(new Error('offline')); await next;
  oldRequest.resolve({ code: 0, data: [{ id: 11, member_id: 1, created_at: 'late-private-record' }] }); await old;
  assert.equal(t.get('historyList').textContent, '');
  assert.match(t.get('historyListStatus').textContent, /加载失败/);
  loading = load(); t.requests.at(-1).resolve({ code: 0, data: [{ id: 11, member_id: 1 }] }); await loading;
  assert.equal(t.get('historyList').textContent, '', 'mismatched response cannot render');
  loading = load(); t.requests.at(-1).resolve({ code: 0, data: [{ id: 22, member_id: 2, created_at: 'member-two' }] }); await loading;
  loading = load(); t.requests.at(-1).resolve({ code: 403 }, 403); await loading;
  assert.equal(t.get('historyList').textContent, '', 'lost access removes cached records');
  assert.match(t.get('historyListStatus').textContent, /不可访问/);
  member = 0; version += 1; const count = t.requests.length; await load();
  assert.equal(t.requests.length, count); assert.match(t.get('historyListStatus').textContent, /选择家庭成员/);
  for (const file of ['web/desktop.html', 'web/static/js/app.js', 'web/history.html']) {
    const real = sourceFunction(read(file), 'loadHistory');
    assert.ok(real.includes('tongueLoadHistory'), file + ' uses the guarded controller');
    new vm.Script(real);
  }
  console.log('History recovery: success/empty/failure/retry, preserved refresh, permissions and stale member isolation passed');
}
function pageFixture(file) {
  const t = fixture(), s = t.scope, xhrs = [];
  Object.assign(s, { currentMemberId: 1, memberVersion: 0, analysisSequence: 0, activeAnalyzeXhr: null,
    selectedFile: { name: 'fixture.png', type: 'image/png', size: 12 }, analysisConsent: null, CONSENT_VERSION: '1.0', consentResolved: false,
    Date, resetLoadingSteps() {}, setLoadingStep() {}, activateStep() {}, finishLoadingSteps() {}, markStepDone() {},
    showError: message => t.notices.push([message]), showToast: (...args) => t.notices.push(args),
    showResults() {}, showAnalysisDuration() {}, releaseSelectedPreview() {}, tongueClearResultState() {},
    FormData: class { constructor() { this.values = {}; } append(key, value) { this.values[key] = value; } },
    XMLHttpRequest: class {
      constructor() { this.events = {}; this.upload = { addEventListener() {} }; xhrs.push(this); }
      addEventListener(name, callback) { this.events[name] = callback; } open() {} send(data) { this.data = data.values; } abort() { this.events.abort?.(); }
    },
  });
  for (const name of ['btnAnalyze','loadingBar','loadingText','errorBox','results','previewImg','uploadPlaceholder','uploadActions','btnReselect','cameraHint']) s[name] = t.get(name);
  const source = read(file);
  for (const name of ['getConsentRecovery','acceptConsent','handleConsentError','analyze','resetUpload','cancelAnalysis']) vm.runInContext(sourceFunction(source, name), s);
  function rejectAnalysis(version = '1.0') { const xhr = xhrs.at(-1); xhr.status = 403; xhr.responseText = JSON.stringify({ code: 403, data: { consent_required: true, version } }); xhr.events.load(); }
  return { ...t, xhrs, rejectAnalysis };
}
async function pageChecks(file) {
  const t = pageFixture(file), s = t.scope;
  t.get('generateGradcam').checked = true; const photo = s.selectedFile;
  s.analyze(); t.rejectAnalysis('2.0');
  s.getConsentRecovery().show('outdated-on-load-version');
  const first = s.acceptConsent(), second = s.acceptConsent();
  assert.equal(t.requests.length, 1);
  assert.equal(JSON.parse(t.requests[0].init.body).version, '2.0', 'late startup status cannot replace the pending request version');
  t.get('generateGradcam').checked = false;
  t.requests[0].resolve({ code: 0 }); await first; await second;
  assert.equal(t.xhrs.length, 2); assert.equal(t.xhrs[1].data.file, photo);
  assert.equal(t.xhrs[1].data.member_id, 1); assert.equal(t.xhrs[1].data.generate_gradcam, 'true');
  t.rejectAnalysis(); const noLoop = s.acceptConsent(); t.requests.at(-1).resolve({ code: 0 }); await noLoop;
  assert.equal(t.xhrs.length, 2, 'a refused continuation is not automatically continued again');
  s.analyze(); t.rejectAnalysis(); const stale = s.acceptConsent();
  s.currentMemberId = 2; s.memberVersion += 1; s.resetUpload();
  t.requests.at(-1).resolve({ code: 0 }); await stale;
  assert.equal(t.xhrs.length, 3, 'accepting consent after member/photo reset does not submit stale input');
  s.selectedFile = { name: 'retry.png' }; s.analyze(); t.rejectAnalysis();
  const failed = s.acceptConsent(); t.requests.at(-1).reject(new Error('offline')); await failed;
  assert.equal(t.xhrs.length, 4); assert.match(t.notices.at(-1)[0], /同意记录失败/);
  const retry = s.acceptConsent(); t.requests.at(-1).resolve({ code: 0 }); await retry;
  assert.equal(t.xhrs.length, 5, 'retrying consent resumes exactly once');
  s.analyze(); t.rejectAnalysis(); s.cancelAnalysis();
  const cancelled = s.acceptConsent(); t.requests.at(-1).resolve({ code: 0 }); await cancelled;
  assert.equal(t.xhrs.length, 6, 'cancelled analysis is not continued');
  console.log(file + ': consent once-only continuation, request binding, stale reset, cancel and retry passed');
}
(async () => { await historyChecks(); for (const file of ['web/desktop.html','web/static/js/app.js']) await pageChecks(file); })().catch(error => { console.error(error); process.exitCode = 1; });
