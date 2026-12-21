// Regression checks run the original page functions with an isolated DOM/network.
// No browser, server, credentials, or npm packages are needed: node scripts/test_frontend_state.cjs
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const root = path.resolve(__dirname, '..');
const read = file => fs.readFileSync(path.join(root, file), 'utf8');
const tick = () => new Promise(resolve => setImmediate(resolve));

function functionSource(source, name) {
  const start = source.indexOf('function ' + name + '(');
  assert.ok(start >= 0, `missing function ${name}`);
  const first = source.indexOf('{', start);
  let depth = 0, quote = '', comment = '';
  for (let i = first; i < source.length; i++) {
    const ch = source[i], next = source[i + 1];
    if (comment === '//') { if (ch === '\n') comment = ''; continue; }
    if (comment === '/*') { if (ch === '*' && next === '/') { comment = ''; i++; } continue; }
    if (quote) {
      if (ch === '\\') i++;
      else if (ch === quote) quote = '';
      continue;
    }
    if (ch === '/' && (next === '/' || next === '*')) { comment = ch + next; i++; continue; }
    if (ch === '"' || ch === "'" || ch === '`') { quote = ch; continue; }
    if (ch === '{') depth++;
    if (ch === '}' && --depth === 0) return source.slice(start, i + 1);
  }
  throw new Error('unclosed function ' + name);
}

function element() {
  const classes = new Set();
  return {
    value: '', disabled: false, textContent: '', innerHTML: '', src: '', style: {},
    options: [], children: [], html: [],
    classList: {
      add: value => classes.add(value), remove: value => classes.delete(value),
      contains: value => classes.has(value), toggle: (value, enabled) => enabled ? classes.add(value) : classes.delete(value),
    },
    appendChild(child) { this.children.push(child); this.options.push(child); },
    insertAdjacentHTML(_, html) { this.html.push(html); },
    removeAttribute(name) { delete this[name]; },
    setAttribute(name, value) { this[name] = value; },
    querySelector() { return null; }, querySelectorAll() { return []; },
    addEventListener() {}, getAttribute(name) { return this[name] || null; },
  };
}

function sandbox(source, functions) {
  const elements = new Map();
  const get = id => { if (!elements.has(id)) elements.set(id, element()); return elements.get(id); };
  const requests = [], messages = [];
  const scope = {
    currentMemberId: 1, memberVersion: 0, memberListVersion: 0, editRequestVersion: 0,
    loadedProfileMemberId: 1, profileLoading: false, profileSaving: false, profileLoadSequence: 0,
    analysisSequence: 0,
    selectedFile: {}, selectedGender: '男', activeAnalyzeXhr: null,
    avatarColors: ['#fff'], lastDiagnosis: { member: 'A' }, currentBotMsg: null,
    WebSocket: { OPEN: 1, CONNECTING: 0 }, chatWs: null, chatCtx: {},
    document: {
      getElementById: get, createElement: element,
      querySelector: () => ({ id: 'page-profile' }), querySelectorAll: () => [],
      addEventListener() {},
    },
    sessionStorage: { setItem() {}, getItem() { return ''; }, removeItem() {} },
    location: { search: '' }, URLSearchParams,
    setTimeout() {}, clearTimeout() {}, addEventListener() {}, console,
    showToast() {}, loadStats() {}, loadFingerprint() {}, loadMemberList() {},
    loadHomeRecent() {}, loadDashStats() {}, loadHealthGauge() {}, loadAlerts() {},
    loadAlertBadge() {}, loadTrend() {}, loadHistory() {}, loadAllMemberSelects() {},
    loadMemberQuick() {}, loadHomeSummary() {}, syncPageMemberSelect() {}, syncMemberSelects() {}, initChat() {},
    loadAccountInfo() {}, accountLoading: false, accountNicknameSaving: false, accountPwdSaving: false,
    tongueImgUrl: url => url.startsWith('/uploads/') ? url + (url.includes('?') ? '&' : '?') + 'token=test' : url,
    fetch: (url, options) => {
      requests.push({ url, options });
      return Promise.resolve({ json: () => Promise.resolve({ code: 0, data: [] }) });
    },
  };
  scope.window = scope;
  vm.createContext(scope);
  vm.runInContext(read('web/static/js/frontend.js'), scope);
  vm.runInContext(read('web/static/js/statistics.js'), scope);
  for (const name of functions) vm.runInContext(functionSource(source, name), scope);
  return { scope, get, requests, messages, run: code => vm.runInContext(code, scope) };
}

async function checkMainPage(file) {
  const source = read(file);
  const test = sandbox(source, [
    'escapeHtml', 'resetProfileForm', 'resetUpload', 'changeMember', 'refreshCurrentMemberPage',
    'onMemberChange', 'loadProfileInfo', 'saveProfile', 'sendChatContext',
  ]);
  const { scope, get, run, requests } = test;
  for (const id of ['btnAnalyze', 'loadingBar', 'previewImg', 'uploadPlaceholder', 'uploadActions', 'btnReselect', 'results', 'errorBox', 'cameraHint']) scope[id] = get(id);
  scope.releaseSelectedPreview = function () {};
  const pending = [];
  scope.fetch = (url, options) => {
    requests.push({ url, options });
    return new Promise(resolve => pending.push(data => resolve({ json: () => Promise.resolve(data) })));
  };
  get('nickname').value = '成员 A'; get('age').value = '60'; get('healthFocus').value = 'A 的关注';
  get('previewImg').src = 'blob:member-a-photo';
  // Start loading A, select B, then try to save before B has loaded.
  run('loadProfileInfo()');
  get('memberSelect').value = '2'; run('onMemberChange()');
  assert.equal(scope.currentMemberId, 2);
  assert.equal(scope.selectedFile, null, 'a member switch must discard the previous member photo');
  assert.equal(get('previewImg').src, '', 'the previous member preview must be cleared');
  assert.equal(get('btnAnalyze').disabled, true, 'new member needs a newly selected photo');
  assert.equal(scope.lastDiagnosis, null);
  assert.equal(get('nickname').value, '');
  assert.equal(get('btnSave').disabled, true);
  run('saveProfile()');
  assert.equal(requests.filter(r => r.options?.method === 'PUT').length, 0, 'loading form must not save');
  pending[1]({ code: 0, data: { id: 2, name: '成员 B', age: 30 } }); await tick();
  pending[0]({ code: 0, data: { id: 1, name: '过期的 A', age: 60 } }); await tick();
  assert.equal(get('nickname').value, '成员 B', 'stale A response must not overwrite B');
  assert.equal(scope.loadedProfileMemberId, 2);
  run('saveProfile()');
  const saved = requests.find(r => r.options?.method === 'PUT');
  assert.equal(saved.url, '/api/v1/profile?member_id=2');
  assert.equal(JSON.parse(saved.options.body).name, '成员 B');
  scope.chatWs = { readyState: 1, send: value => test.messages.push(JSON.parse(value)) };
  run('sendChatContext()');
  assert.equal(test.messages[0].data.member_id, 2);
  assert.equal(test.messages[0].data.diagnosis, undefined);

  const render = sandbox(source, ['escapeHtml', 'loadMemberList']);
  const injection = '<img src=x onerror="globalThis.__auditXss=1">';
  render.scope.fetch = () => Promise.resolve({ json: () => Promise.resolve({ code: 0, data: [{ id: 2, name: injection, health_focus: injection }] }) });
  render.run('loadMemberList()'); await tick();
  const html = render.get('memberList').html.join('');
  assert.ok(html.includes('&lt;img'));
  assert.ok(!html.includes(injection), 'user input must not become an active HTML element');

  const detail = sandbox(source, ['escapeHtml', 'showDetail']);
  detail.scope.fetch = () => Promise.resolve({ json: () => Promise.resolve({ code: 0, data: { member_id: 1, color_name: '正常', suggestion: injection, health_report: { diet_advice: injection } } }) });
  detail.run('showDetail(1)'); await tick();
  assert.ok(!detail.get('detailBody').innerHTML.includes(injection), 'history suggestion must be escaped');
  assert.ok(detail.get('detailBody').innerHTML.includes('&lt;img'), 'detail callback must actually render');
  assert.ok(detail.get('detailBody').innerHTML.includes('<span class="history-tag">'), 'safe generated tag markup must remain markup');
  assert.ok(source.includes("formData.append('generate_gradcam'"));
  assert.ok(!source.includes("formData.append('include_images', 'true')"));

  const analyze = sandbox(source, ['analyze', ...(source.includes('function showAnalysisDuration(') ? ['showAnalysisDuration'] : [])]);
  const sent = [], rendered = [];
  Object.assign(analyze.scope, {
    btnAnalyze: analyze.get('btnAnalyze'), loadingBar: analyze.get('loadingBar'),
    loadingText: analyze.get('loadingText'), errorBox: analyze.get('errorBox'), results: analyze.get('results'),
    resetLoadingSteps() {}, activateStep() {}, markStepDone() {}, finishLoadingSteps() {}, setLoadingStep() {},
    showResults: data => rendered.push(data), showError() {},
    FormData: class { constructor() { this.values = {}; } append(key, value) { this.values[key] = value; } },
    XMLHttpRequest: class {
      constructor() { this.listeners = {}; this.upload = { addEventListener() {} }; sent.push(this); }
      addEventListener(name, callback) { this.listeners[name] = callback; }
      open() {} send(form) { this.form = form.values; }
    },
  });
  analyze.get('generateGradcam').checked = false; analyze.run('analyze()');
  analyze.get('generateGradcam').checked = true; analyze.run('analyze()');
  assert.equal(sent[0].form.generate_gradcam, 'false');
  assert.equal(sent[1].form.generate_gradcam, 'true');
  assert.equal(sent[0].form.include_images, undefined);
  for (const [index, xhr] of sent.entries()) {
    xhr.status = 200; xhr.responseText = JSON.stringify({ code: 0, data: { request: index } }); xhr.listeners.load();
  }
  assert.equal(JSON.stringify(rendered), '[{"request":1}]', 'an older image result for the same member must be ignored');
  console.log(`${file}: member switch, stale response, bound save, chat context and HTML safety passed`);
}

async function main() {
  for (const file of ['desktop.html', 'app.html', 'family.html', 'profile.html', 'history.html', 'demo.html']) {
    const source = read('web/' + file);
    for (const script of source.matchAll(/<script(?:\s[^>]*)?>([\s\S]*?)<\/script>/g)) new vm.Script(script[1], { filename: file });
    assert.ok(source.includes('/static/js/frontend.js'));
  }
  for (const file of ['web/static/js/app.js', 'web/static/js/frontend.js', 'web/auth.js']) new vm.Script(read(file), { filename: file });
  // Execute complete startup scripts as well as isolated functions. This catches
  // missing element bindings that a syntax-only check cannot find.
  for (const file of ['desktop.html', 'family.html', 'profile.html', 'history.html', 'demo.html']) {
    const startup = sandbox('', []);
    startup.scope.document.querySelector = () => ({ id: 'page-home' });
    for (const script of read('web/' + file).matchAll(/<script(?:\s[^>]*)?>([\s\S]*?)<\/script>/g)) startup.run(script[1]);
    await tick();
  }
  const mobileStartup = sandbox('', []);
  mobileStartup.scope.document.querySelector = () => ({ id: 'page-home' });
  mobileStartup.run(read('web/static/js/app.js'));
  await tick();
  console.log('all complete page startup scripts executed successfully');
  await checkMainPage('web/desktop.html');
  await checkMainPage('web/static/js/app.js');
  for (const file of ['web/desktop.html', 'web/static/js/app.js']) {
    for (const [password, accepted] of [
      ['A1' + 'a'.repeat(70), true],
      ['A1' + 'a'.repeat(71), false],
      ['A12' + '中'.repeat(23), true],
      ['A1' + '中'.repeat(24), false],
      ['A123' + '😀'.repeat(17), true],
      ['A1' + '😀'.repeat(18), false],
    ]) {
      const boundary = sandbox(read(file), ['passwordUtf8Length', 'changeAccountPassword']);
      boundary.scope.showToast = message => boundary.messages.push(message);
      boundary.get('acctCurPwd').value = 'Previous123';
      boundary.get('acctNewPwd').value = password;
      boundary.get('acctConfirmPwd').value = password;
      boundary.run('changeAccountPassword()');
      assert.equal(boundary.requests.length, accepted ? 1 : 0, `${file}: password change UTF-8 boundary ${Buffer.byteLength(password)} bytes`);
      if (accepted) {
        const payload = JSON.parse(boundary.requests[0].options.body);
        assert.equal(payload.new_password, password, 'password change must not truncate the submitted password');
        assert.equal(payload.confirm_password, password);
      } else {
        assert.ok(boundary.messages[0].includes('72 字节'));
        assert.equal(boundary.get('acctNewPwd').value, password);
        assert.equal(boundary.get('acctConfirmPwd').value, password);
      }
      await tick();
    }
  }
  console.log('desktop and mobile password changes: ASCII, Chinese and emoji UTF-8 boundaries passed');
  const profile = sandbox(read('web/profile.html'), ['resetProfileForm', 'loadProfile', 'saveProfile', 'changeMember', 'onMemberChange']);
  const profilePending = [];
  profile.scope.fetch = (url, options) => {
    profile.requests.push({ url, options });
    return new Promise(resolve => profilePending.push(data => resolve({ json: () => Promise.resolve(data) })));
  };
  profile.run('loadProfile()');
  profile.get('memberSelect').value = '2'; profile.run('onMemberChange(); saveProfile()');
  assert.equal(profile.requests.filter(r => r.options?.method === 'PUT').length, 0);
  profilePending[1]({ code: 0, data: { id: 2, name: '独立页 B' } }); await tick();
  profilePending[0]({ code: 0, data: { id: 1, name: '独立页 A' } }); await tick();
  assert.equal(profile.get('nickname').value, '独立页 B');
  assert.equal(profile.scope.loadedProfileMemberId, 2);

  const injection = '<img src=x onerror="globalThis.__auditXss=1">';
  const family = sandbox(read('web/family.html'), ['escapeHtml', 'loadMembers']);
  family.scope.fetch = () => Promise.resolve({ json: () => Promise.resolve({ code: 0, data: [{ id: 2, name: injection, health_focus: injection }] }) });
  family.run('loadMembers()'); await tick();
  assert.ok(family.get('memberList').children[0].innerHTML.includes('&lt;img'));
  assert.ok(!family.get('memberList').children[0].innerHTML.includes(injection));
  const history = sandbox(read('web/history.html'), ['escapeHtml', 'showDetail']);
  history.scope.fetch = () => Promise.resolve({ json: () => Promise.resolve({ code: 0, data: { member_id: 1, suggestion: injection } }) });
  history.run('showDetail(1)'); await tick();
  assert.ok(history.get('modalBody').innerHTML.includes('&lt;img'));
  console.log('standalone profile stale response/save protection, family and history HTML safety passed');

  // Run the real auth wrapper and simulate src changes on an existing image.
  const auth = sandbox('', []);
  let observer;
  auth.scope.localStorage = { getItem: () => 'test.jwt', removeItem() {} };
  auth.scope.location = { pathname: '/', origin: 'http://localhost:8000', replace() {} };
  auth.scope.Headers = Headers;
  auth.scope.XMLHttpRequest = class { open() {} send() {} };
  auth.scope.WebSocket = class {};
  auth.scope.MutationObserver = class { constructor(callback) { observer = callback; } observe() {} };
  auth.scope.document.readyState = 'complete';
  auth.scope.document.documentElement = element();
  auth.run(read('web/auth.js'));
  const existingImage = element(); existingImage.src = '/uploads/segmented/new.png';
  observer([{ type: 'attributes', target: existingImage }]);
  assert.equal(existingImage.src, '/uploads/segmented/new.png?token=test.jwt');
  observer([{ type: 'attributes', target: existingImage }]);
  assert.equal(existingImage.src, '/uploads/segmented/new.png?token=test.jwt', 'image patching must be idempotent');
  await auth.scope.fetch('/api/v1/members');
  assert.equal(auth.requests[0].options.headers.get('Authorization'), 'Bearer test.jwt');
  console.log('real auth wrapper: dynamic image src credentials and API headers passed');
  const helper = sandbox('', []);
  helper.scope.tongueRenderImages({ image_url: '/uploads/original/server.jpg' }, 'blob:current-photo');
  assert.equal(helper.get('imgOriginal').src, 'blob:current-photo', 'current analysis must reuse its local photo preview');
  helper.scope.tongueRenderImages({ image_url: '/uploads/original/history.jpg' });
  assert.equal(helper.get('imgOriginal').src, '/uploads/original/history.jpg?token=test', 'history without a local preview must retain authenticated server images');
  assert.equal(helper.scope.tongueImageSource({ segmented_image_url: '/uploads/segmented/a.png', segmented_image: 'OLD' }, 'segmented'), '/uploads/segmented/a.png?token=test');
  helper.scope.tongueRenderImages({ gradcam_image: 'OLD', segmented_image: 'SEG' }, 'original');
  assert.equal(helper.get('imgGradcam').src, 'data:image/png;base64,OLD');
  helper.scope.tongueRenderImages({ segmented_image_url: '/uploads/segmented/new.png' }, 'original');
  assert.equal(helper.get('imgGradcam').src, undefined, 'missing heatmap must clear old image');
  assert.equal(helper.get('gradcamCard').style.display, 'none');
  assert.equal(helper.get('gradcamHint').style.display, 'block');
  console.log('protected image URLs, legacy fallback, absent heatmap and all page syntax passed');
  if (process.argv.includes('--streamlit')) {
    const { spawnSync } = require('node:child_process');
    const python = process.env.TONGUE_PYTHON || 'python';
    const result = spawnSync(python, ['-c', String.raw`
import ast
import logging
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from streamlit.testing.v1 import AppTest
logging.getLogger('streamlit.runtime.scriptrunner_utils.script_run_context').setLevel(logging.ERROR)

tree = ast.parse(Path('web/app_fusion.py').read_text(encoding='utf-8'))
functions = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in {'call_api', 'display_result_image', 'display_base64_image'}]
posts, gets, images = [], [], []
response = SimpleNamespace(raise_for_status=lambda: None, json=lambda: {'code': 0, 'data': {}}, content=b'image')
requests = SimpleNamespace(post=lambda url, **kw: (posts.append((url, kw)) or response), get=lambda url, **kw: (gets.append((url, kw)) or response))
scope = {'requests': requests, 'st': SimpleNamespace(image=lambda content, **kw: images.append(content)), 'API_URL': 'http://127.0.0.1:8000/api/v1/tongue/analyze', 'API_ORIGIN': 'http://127.0.0.1:8000'}
exec(compile(ast.Module(body=functions, type_ignores=[]), 'web/app_fusion.py', 'exec'), scope)
scope['call_api'](b'photo', 'image/jpeg', 2, 'test.jwt')
assert posts[0][1]['data'] == {'member_id': '2', 'generate_gradcam': 'false'}
assert posts[0][1]['headers']['Authorization'] == 'Bearer test.jwt'
assert scope['display_result_image']({'segmented_image_url': '/uploads/segmented/test.png'}, 'segmented', 'caption', 'test.jwt')
assert gets[0][1]['headers']['Authorization'] == 'Bearer test.jwt'
assert images == [b'image']
assert not scope['display_result_image']({}, 'gradcam', 'caption', 'test.jwt')
print('Streamlit helpers: member, optional heatmap and protected image URL passed')

login = SimpleNamespace(ok=True, status_code=200, json=lambda: {'code': 0, 'data': {'token': 'test.jwt'}}, raise_for_status=lambda: None)
members = SimpleNamespace(status_code=200, json=lambda: {'code': 0, 'data': [{'id': 2, 'name': 'A'}, {'id': 3, 'name': 'B'}]}, raise_for_status=lambda: None)
with patch('requests.post', return_value=login), patch('requests.get', return_value=members):
    app = AppTest.from_file('web/app_fusion.py').run()
    assert not app.exception
    app.sidebar.text_input[0].input('audit')
    app.sidebar.text_input[1].input('test-password')
    app.sidebar.button[0].click().run()
    assert not app.exception
    assert app.session_state['tongue_token'] == 'test.jwt'
    app.sidebar.selectbox[0].select(3).run()
    assert not app.exception
    assert app.session_state['member_id'] == 3
    app.sidebar.button[0].click().run()
    assert not app.exception
    assert len(app.sidebar.text_input) == 2
print('Streamlit AppTest: login, owned member selection and logout passed')
`], { cwd: root, encoding: 'utf8', timeout: 30000 });
    if (result.stdout) process.stdout.write(result.stdout);
    if (result.stderr) process.stderr.write(result.stderr);
    if (result.error) throw result.error;
    assert.equal(result.status, 0, 'optional Streamlit regression failed');
  }
}
main().catch(error => { console.error(error); process.exitCode = 1; });
