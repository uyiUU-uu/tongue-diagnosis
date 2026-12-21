// Executes the original desktop/mobile editor and shared controller in a mock DOM.
// No server, user database, browser or npm dependency: node scripts/test_knowledge_upload.cjs
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const root = path.resolve(__dirname, '..');
const read = file => fs.readFileSync(path.join(root, file), 'utf8');
const maxSize = 5 * 1024 * 1024;
let checks = 0;

function functionSource(source, name) {
  const start = source.indexOf('function ' + name + '(');
  assert.ok(start >= 0, `missing original function ${name}`);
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
  throw new Error('unclosed original function ' + name);
}

function element(id) {
  const classes = new Set();
  let value = '', className = '', html = '';
  const el = {
    disabled: false, textContent: '', style: {}, files: [], attributes: {}, children: [],
    classList: { add: name => classes.add(name), remove: name => classes.delete(name), contains: name => classes.has(name) },
    setAttribute(name, text) { this.attributes[name] = String(text); },
    appendChild(child) { this.children.push(child); },
  };
  Object.defineProperty(el, 'value', {
    get: () => value,
    set(text) { value = String(text == null ? '' : text); if (id === 'kbInputFile' && !value) el.files = []; },
  });
  Object.defineProperty(el, 'className', {
    get: () => className,
    set(text) { className = text; classes.clear(); text.split(/\s+/).forEach(name => classes.add(name)); },
  });
  Object.defineProperty(el, 'innerHTML', {
    get: () => html,
    set(text) { if (id !== 'kbList') throw new Error(`unsafe HTML render into ${id}`); html = text; },
  });
  el.insertAdjacentHTML = (_, text) => { html += text; };
  return el;
}

function harness(source, options = {}) {
  const elements = new Map(), requests = [], notifications = [], confirmations = [];
  const get = id => {
    if (!elements.has(id)) elements.set(id, element(id));
    return elements.get(id);
  };
  class MockFormData {
    constructor() { this.values = new Map(); }
    append(name, value) { this.values.set(name, value); }
    get(name) { return this.values.get(name); }
  }
  const scope = {
    document: { getElementById: get, createElement: () => element(), readyState: 'complete', querySelectorAll: () => [], documentElement: element('html') },
    AbortController, FormData: MockFormData, URL, Headers,
    showToast: message => notifications.push(message),
    confirmed: false, confirm(message) { confirmations.push(message); return scope.confirmed; },
    refreshes: 0, kbLoadDocs() { scope.refreshes++; },
    fetch(url, options) {
      const request = { url, options };
      requests.push(request);
      return new Promise((resolve, reject) => {
        request.respond = (payload = { code: 0, data: {} }, ok = true, status = ok ? 200 : 422) => resolve({ ok, status, json: () => Promise.resolve(payload) });
        request.badJson = (status = 200) => resolve({ ok: status === 200, status, json: () => Promise.reject(new SyntaxError('invalid JSON')) });
        request.reject = reject;
      });
    },
  };
  scope.window = scope;
  vm.createContext(scope);
  if (options.auth) {
    scope.location = { pathname: '/', origin: 'http://127.0.0.1:8000', replace() {} };
    scope.localStorage = { getItem: () => 'test-token', removeItem() {} };
    scope.XMLHttpRequest = class { open() {} send() {} };
    scope.WebSocket = class {};
    scope.MutationObserver = class { observe() {} };
    vm.runInContext(read('web/auth.js'), scope);
  }
  vm.runInContext(read('web/static/js/frontend.js'), scope);
  if (options.missingHelper) vm.runInContext('window.tongueCreateKnowledgeEditor = undefined;', scope);
  const start = source.indexOf('var kbEditorController =');
  const end = source.indexOf('function kbSetMode(', start);
  assert.ok(start >= 0 && end > start, 'use the real controller initializer');
  vm.runInContext(source.slice(start, end), scope);
  for (const name of ['kbSetMode', 'kbFileChanged', 'kbTitleChanged', 'kbShowEditor', 'kbEditDoc', 'kbCloseEditor', 'kbSaveDoc', 'kbDeleteDoc', 'addSourcesCard']) {
    vm.runInContext(functionSource(source, name), scope);
  }
  function choose(file) {
    get('kbInputFile').value = file ? 'C:\\fakepath\\' + file.name : '';
    get('kbInputFile').files = file ? [file] : [];
    scope.kbFileChanged();
  }
  return { scope, get, requests, notifications, confirmations, choose, active: () => get('kbEditorOverlay').classList.contains('active') };
}

function checkMarkup(file, scriptFile) {
  const html = read(file);
  assert.ok(html.indexOf('/auth.js') < html.indexOf('/static/js/frontend.js'), 'auth loads before shared controller');
  if (scriptFile) assert.ok(html.indexOf('/static/js/frontend.js') < html.indexOf('/static/js/app.js'), 'shared controller loads before mobile code');
  assert.match(html, /frontend\.js\?v=20261030-stages12/);
  if (scriptFile) assert.match(html, /app\.js\?v=20261030-stages12/);
  const ids = ['kbCreateModeRow', 'kbModeUpload', 'kbModeText', 'kbUploadGroup', 'kbInputFile', 'kbFileHint', 'kbTitleLabel', 'kbContentGroup', 'kbEditorError', 'kbSaveButton'];
  for (const id of ids) assert.equal((html.match(new RegExp('id="' + id + '"', 'g')) || []).length, 1, `unique required element ${id}`);
  assert.match(html, /id="kbInputFile"[^>]*accept="[^"]*\.txt/);
  for (const [id, limit] of [['kbInputTitle', 200], ['kbInputCategory', 100], ['kbInputTags', 500]]) {
    assert.match(html, new RegExp('id="' + id + '"[^>]*maxlength="' + limit + '"'));
  }
  for (const match of html.matchAll(/<script(?:\s[^>]*)?>([\s\S]*?)<\/script>/g)) new vm.Script(match[1], { filename: file });
  if (scriptFile) new vm.Script(read(scriptFile), { filename: scriptFile });
  checks++;
}

async function checkVariant(file) {
  const source = read(file);
  const fresh = () => { const t = harness(source); t.scope.kbShowEditor(); return t; };
  // Default upload, mandatory file and complete reset on every open.
  {
    const t = fresh();
    assert.ok(t.active());
    assert.equal(t.get('kbUploadGroup').style.display, 'block');
    assert.equal(t.get('kbContentGroup').style.display, 'none');
    assert.equal(t.get('kbSaveButton').textContent, '上传文档');
    await t.scope.kbSaveDoc();
    assert.equal(t.requests.length, 0);
    assert.match(t.get('kbEditorError').textContent, /请先选择/);
    t.choose({ name: '旧文档.TXT', size: 10 });
    t.get('kbInputContent').value = '旧内容';
    t.scope.kbCloseEditor();
    t.scope.kbShowEditor();
    for (const id of ['kbEditId', 'kbInputFile', 'kbInputTitle', 'kbInputContent', 'kbInputCategory', 'kbInputTags', 'kbEditorError']) {
      assert.equal(id === 'kbEditorError' ? t.get(id).textContent : t.get(id).value, '');
    }
    await t.scope.kbSaveDoc();
    assert.equal(t.requests.length, 0, 'reopening must not reuse the old file');
    checks++;
  }
  // Uppercase extension, changing automatic title and preserving a manual title.
  {
    const t = fresh();
    t.choose({ name: '饮食.TXT', size: 32 });
    assert.equal(t.get('kbInputTitle').value, '饮食');
    t.choose({ name: '第二份.TxT', size: 42 });
    assert.equal(t.get('kbInputTitle').value, '第二份');
    t.get('kbInputTitle').value = '我的标题'; t.scope.kbTitleChanged();
    t.choose({ name: '第三份.txt', size: 50 });
    assert.equal(t.get('kbInputTitle').value, '我的标题');
    t.get('kbInputTitle').value = ''; t.scope.kbTitleChanged();
    t.choose({ name: '第四份.txt', size: 50 });
    assert.equal(t.get('kbInputTitle').value, '第四份', 'a cleared title may use the filename again');
    t.get('kbInputTitle').value = '早于选文件的标题'; t.scope.kbTitleChanged();
    t.choose({ name: '<img src=x onerror=alert(1)>.TXT', size: 50 });
    assert.equal(t.get('kbInputTitle').value, '早于选文件的标题');
    assert.ok(t.get('kbFileHint').textContent.includes('<img')); // innerHTML setter would throw.
    checks++;
  }
  // Validation clears the previous file and its hint; the exact 5 MiB boundary is valid.
  {
    const t = fresh();
    for (const [file, error] of [
      [{ name: 'notes.pdf', size: 12 }, /\.TXT/],
      [{ name: 'notes.txt', size: maxSize + 1 }, /过大/],
      [{ name: 'notes.txt', size: 0 }, /为空/],
    ]) {
      t.choose({ name: '已选文档.txt', size: 5 });
      t.choose(file);
      assert.match(t.get('kbEditorError').textContent, error);
      assert.equal(t.get('kbInputFile').value, '');
      assert.ok(!t.get('kbFileHint').textContent.includes('已选文档'));
      await t.scope.kbSaveDoc();
      assert.equal(t.requests.length, 0, 'an invalid replacement must clear the previous accepted file');
    }
    t.choose({ name: 'limit.txt', size: maxSize });
    const done = t.scope.kbSaveDoc();
    assert.equal(t.requests.length, 1);
    t.requests[0].respond(); await done;
    checks++;
  }
  // Multipart contract, backend defaults, busy controls and single submission.
  {
    const t = fresh(), file = { name: '文件名.TXT', size: 30 };
    t.choose(file);
    t.get('kbInputTitle').value = '  '; t.scope.kbTitleChanged();
    const done = t.scope.kbSaveDoc();
    const req = t.requests[0];
    assert.equal(req.url, '/api/v1/knowledge/docs/upload');
    assert.equal(req.options.method, 'POST');
    assert.equal(req.options.headers, undefined, 'browser sets the multipart boundary');
    assert.equal(req.options.body.get('file'), file);
    assert.equal(req.options.body.get('title'), '');
    assert.equal(req.options.body.get('category'), 'general');
    assert.equal(req.options.body.get('tags'), '');
    for (const id of ['kbSaveButton', 'kbInputFile', 'kbInputTitle', 'kbInputCategory', 'kbInputTags', 'kbModeText']) assert.ok(t.get(id).disabled);
    assert.equal(t.get('kbSaveButton').textContent, '上传中...');
    t.scope.kbSetMode('text');
    assert.equal(t.get('kbUploadGroup').style.display, 'block', 'cannot change the pending submit mode');
    await t.scope.kbSaveDoc();
    assert.equal(t.requests.length, 1);
    req.respond({ code: 0, data: { id: 7, title: '文件名', filename: '文件名.TXT', encoding: 'utf-8', size: 30 } });
    await done;
    assert.ok(!t.active());
    assert.equal(t.scope.refreshes, 1);
    assert.equal(t.notifications[0], '已上传');
    assert.equal(t.get('kbInputFile').value, '');
    assert.equal(t.get('kbSaveButton').disabled, false);
    checks++;
  }
  // A custom title/category/tags are trimmed without losing the file.
  {
    const t = fresh(); t.choose({ name: 'source.txt', size: 12 });
    t.get('kbInputTitle').value = '  手动标题  ';
    t.get('kbInputCategory').value = '  舌诊  ';
    t.get('kbInputTags').value = '  饮食,调理  ';
    const done = t.scope.kbSaveDoc(), req = t.requests[0];
    assert.equal(req.options.body.get('title'), '手动标题');
    assert.equal(req.options.body.get('category'), '舌诊');
    assert.equal(req.options.body.get('tags'), '饮食,调理');
    req.respond(); await done;
    checks++;
  }
  // Detail strings, legacy messages, FastAPI validation arrays and malformed replies.
  {
    const t = fresh(); t.choose({ name: 'retry.txt', size: 12 });
    for (const [payload, ok, expected] of [
      [{ detail: '文件编码无法识别' }, false, '文件编码无法识别'],
      [{ code: 1, message: '<img src=x onerror=alert(1)>' }, true, '<img src=x onerror=alert(1)>'],
      [{ detail: [{ msg: 'Field required' }, { msg: '标题过长' }] }, false, 'Field required；标题过长'],
      [null, false, '操作失败，请重试'],
    ]) {
      const done = t.scope.kbSaveDoc(), req = t.requests.at(-1);
      req.respond(payload, ok); await done;
      assert.equal(t.get('kbEditorError').textContent, expected);
      assert.equal(t.get('kbEditorError').style.display, 'block');
      assert.equal(t.get('kbSaveButton').disabled, false);
      assert.ok(t.active());
      assert.equal(t.scope.refreshes, 0);
    }
    const badJson = t.scope.kbSaveDoc(); t.requests.at(-1).badJson(); await badJson;
    assert.equal(t.get('kbEditorError').textContent, '服务响应异常，请重试');
    const network = t.scope.kbSaveDoc(); t.requests.at(-1).reject(new Error('网络连接失败')); await network;
    assert.equal(t.get('kbEditorError').textContent, '网络连接失败');
    const retry = t.scope.kbSaveDoc(); t.requests.at(-1).respond(); await retry;
    assert.equal(t.scope.refreshes, 1, 'retained selected file can be retried after errors');
    checks++;
  }
  // Closing aborts an upload; even a server that ignores cancellation cannot affect a new modal.
  {
    const t = fresh(); t.choose({ name: 'old.txt', size: 10 });
    const old = t.scope.kbSaveDoc(), oldReq = t.requests[0];
    t.scope.kbCloseEditor();
    assert.equal(oldReq.options.signal.aborted, true);
    t.scope.kbShowEditor(); t.choose({ name: 'new.txt', size: 20 });
    const current = t.scope.kbSaveDoc(), currentReq = t.requests[1];
    oldReq.respond(); await old;
    assert.ok(t.active());
    assert.equal(t.get('kbInputTitle').value, 'new');
    assert.equal(t.get('kbSaveButton').disabled, true, 'old finally must not unlock the current upload');
    assert.equal(t.scope.refreshes, 0);
    assert.equal(currentReq.options.signal.aborted, false);
    currentReq.respond(); await current;
    assert.equal(t.scope.refreshes, 1);
    checks++;
  }
  // A late failure is also silent after closing, and reopening restores the default mode.
  {
    const t = fresh(); t.choose({ name: 'old.txt', size: 10 });
    const old = t.scope.kbSaveDoc(), req = t.requests[0];
    t.scope.kbCloseEditor(); t.scope.kbShowEditor(); t.scope.kbSetMode('text');
    t.get('kbInputTitle').value = '新的文字';
    req.respond({ detail: '旧上传错误' }, false); await old;
    assert.equal(t.get('kbEditorError').textContent, '');
    assert.equal(t.get('kbInputTitle').value, '新的文字');
    t.scope.kbCloseEditor(); t.scope.kbShowEditor();
    assert.equal(t.get('kbUploadGroup').style.display, 'block');
    checks++;
  }
  // The text entry mode uses the existing JSON POST and keeps drafts while switching modes.
  {
    const t = fresh(); t.scope.kbSetMode('text');
    assert.equal(t.get('kbContentGroup').style.display, 'block');
    await t.scope.kbSaveDoc(); assert.match(t.get('kbEditorError').textContent, /标题/);
    t.get('kbInputTitle').value = '  文字标题  ';
    await t.scope.kbSaveDoc(); assert.match(t.get('kbEditorError').textContent, /内容/);
    t.get('kbInputContent').value = '  原有文字内容  ';
    t.scope.kbSetMode('upload'); t.scope.kbSetMode('text');
    assert.equal(t.get('kbInputContent').value, '  原有文字内容  ');
    const done = t.scope.kbSaveDoc(), req = t.requests[0];
    assert.equal(req.url, '/api/v1/knowledge/docs');
    assert.equal(req.options.method, 'POST');
    assert.equal(req.options.headers['Content-Type'], 'application/json');
    assert.deepEqual(JSON.parse(req.options.body), { title: '文字标题', content: '原有文字内容', category: 'general', tags: '' });
    req.respond(); await done;
    assert.equal(t.notifications[0], '已添加');
    assert.equal(t.scope.refreshes, 1);
    checks++;
  }
  // Editing loads existing content and saves through PUT; upload state is fully cleared.
  {
    const t = fresh(); t.choose({ name: 'old-selection.txt', size: 10 });
    const loaded = t.scope.kbEditDoc(9), getReq = t.requests[0];
    assert.equal(getReq.url, '/api/v1/knowledge/docs/9');
    assert.equal(getReq.options.method, 'GET');
    assert.equal(t.get('kbEditorTitle').textContent, '编辑知识');
    assert.equal(t.get('kbCreateModeRow').style.display, 'none');
    assert.equal(t.get('kbUploadGroup').style.display, 'none');
    assert.equal(t.get('kbInputFile').value, '');
    assert.equal(t.get('kbSaveButton').disabled, true);
    await t.scope.kbSaveDoc(); assert.equal(t.requests.length, 1);
    getReq.respond({ code: 0, data: { title: '已有标题', content: '已有内容', category: '体质', tags: '食疗' } }); await loaded;
    assert.equal(t.get('kbInputTitle').value, '已有标题');
    assert.equal(t.get('kbInputContent').value, '已有内容');
    assert.equal(t.get('kbSaveButton').disabled, false);
    t.scope.kbSetMode('upload');
    assert.equal(t.get('kbUploadGroup').style.display, 'none', 'an existing document always edits text');
    t.get('kbInputContent').value = '修改后的内容';
    const done = t.scope.kbSaveDoc(), req = t.requests[1];
    assert.equal(req.url, '/api/v1/knowledge/docs/9');
    assert.equal(req.options.method, 'PUT');
    assert.deepEqual(JSON.parse(req.options.body), { title: '已有标题', content: '修改后的内容', category: '体质', tags: '食疗' });
    req.respond(); await done;
    assert.equal(t.notifications[0], '已更新');
    assert.equal(t.scope.refreshes, 1);
    checks++;
  }
  // Changing edit targets aborts and ignores the old load, preserving the new ID and content.
  {
    const t = fresh();
    const older = t.scope.kbEditDoc(1), oldReq = t.requests[0];
    const newer = t.scope.kbEditDoc(2), newReq = t.requests[1];
    assert.equal(oldReq.options.signal.aborted, true);
    newReq.respond({ code: 0, data: { title: '文档2', content: '第二份正文' } }); await newer;
    oldReq.respond({ code: 0, data: { title: '过期文档1', content: '错误正文' } }); await older;
    assert.equal(t.get('kbEditId').value, '2');
    assert.equal(t.get('kbInputTitle').value, '文档2');
    assert.equal(t.get('kbInputContent').value, '第二份正文');
    const done = t.scope.kbSaveDoc();
    assert.equal(t.requests[2].url, '/api/v1/knowledge/docs/2');
    t.requests[2].respond(); await done;
    checks++;
  }
  // Late edit loads after reopen cannot fill the new upload form; failed loads cannot save.
  {
    const t = fresh();
    const old = t.scope.kbEditDoc(1), req = t.requests[0];
    t.scope.kbCloseEditor(); t.scope.kbShowEditor(); t.choose({ name: 'new.txt', size: 15 });
    req.respond({ code: 0, data: { title: 'old', content: 'old' } }); await old;
    assert.equal(t.get('kbEditId').value, '');
    assert.equal(t.get('kbInputTitle').value, 'new');
    assert.equal(t.get('kbInputContent').value, '');
    const failed = t.scope.kbEditDoc(404);
    t.requests[1].respond({ detail: '文档不存在' }, false); await failed;
    assert.equal(t.get('kbEditorError').textContent, '文档不存在');
    assert.equal(t.get('kbSaveButton').disabled, true);
    t.get('kbInputTitle').value = '误提交'; t.get('kbInputContent').value = '误提交';
    await t.scope.kbSaveDoc();
    assert.equal(t.requests.length, 2, 'a failed load must not permit PUT with stale or empty data');
    checks++;
  }
  // A picker may populate FileList without change; submit still validates and uploads it.
  {
    const t = fresh(), selected = { name: 'native-picker.TXT', size: 25 };
    t.get('kbInputFile').files = [selected];
    const done = t.scope.kbSaveDoc(), req = t.requests[0];
    assert.equal(req.options.body.get('file'), selected);
    assert.equal(req.options.body.get('title'), 'native-picker');
    req.respond(); await done;
    t.scope.kbShowEditor();
    t.get('kbInputFile').files = [{ name: 'native-picker.pdf', size: 25 }];
    await t.scope.kbSaveDoc();
    assert.equal(t.requests.length, 1, 'submit revalidates an eventless invalid selection');
    checks++;
  }
  // Real auth wraps the original upload without breaking FormData or setting its boundary.
  {
    const t = harness(source, { auth: true }); t.scope.kbShowEditor(); t.choose({ name: 'auth.txt', size: 8 });
    const done = t.scope.kbSaveDoc(), req = t.requests[0];
    assert.equal(req.options.headers.get('Authorization'), 'Bearer test-token');
    assert.equal(req.options.headers.has('Content-Type'), false);
    assert.equal(req.options.body.get('file').name, 'auth.txt');
    req.respond(); await done;
    checks++;
  }
  // Explicit HTTP and network failures are actionable; old-service errors preserve text input.
  {
    const t = fresh(); t.choose({ name: 'error.txt', size: 12 });
    for (const [status, expected] of [[404, /尚未启用.*文字输入/], [405, /尚未启用/], [401, /登录已过期/], [413, /最大支持 5 MB/], [503, /服务暂时/]]) {
      const done = t.scope.kbSaveDoc(); t.requests.at(-1).respond({}, false, status); await done;
      assert.match(t.get('kbEditorError').textContent, expected);
      assert.equal(t.get('kbSaveButton').disabled, false);
    }
    const htmlFailure = t.scope.kbSaveDoc(); t.requests.at(-1).badJson(404); await htmlFailure;
    assert.match(t.get('kbEditorError').textContent, /尚未启用/);
    const network = t.scope.kbSaveDoc(); t.requests.at(-1).reject(new TypeError('Failed to fetch')); await network;
    assert.equal(t.get('kbEditorError').textContent, '连接服务失败，请检查网络后重试');
    t.scope.kbSetMode('text');
    assert.equal(t.get('kbContentGroup').style.display, 'block');
    checks++;
  }
  // An outdated shared script produces an explicit refresh notice instead of crashing startup.
  {
    const t = harness(source, { missingHelper: true });
    await t.scope.kbShowEditor();
    assert.match(t.notifications[0], /刷新页面/);
    assert.equal(t.requests.length, 0);
    checks++;
  }
  // Source metadata and URLs use DOM text, reject executable URLs and tolerate no excerpt.
  {
    const t = fresh(), injection = '<img src=x onerror=alert(1)>', longExcerpt = '摘要内容'.repeat(50);
    t.scope.addSourcesCard([
      { title: injection, summary: injection, citation: injection, source_type: 'literature_summary', source_url: 'javascript:alert(1)', evidence_scope: '仅摘要', limitations: ['小样本', '单中心'], retrieval_note: '没有找到直接证据' },
      { title: '原始研究', source_url: 'https://pubmed.ncbi.nlm.nih.gov/123/?x="test"', citation: 'Author et al. 2025', matched_terms: ['舌象', '舌苔'], excerpt: longExcerpt },
      { title: '没有摘录字段', source_url: 'data:text/html,<script>alert(1)</script>' },
    ]);
    const wrap = t.get('chatMessages').children[0], cards = wrap.children.slice(1);
    assert.equal(cards.length, 3);
    assert.equal(cards[0].children[0].textContent, injection);
    assert.ok(cards[0].children.some(row => row.textContent.includes('资料范围：仅摘要')));
    assert.ok(cards[0].children.some(row => row.textContent.includes('资料类型：文献摘要')));
    assert.ok(cards[0].children.some(row => row.textContent.includes('小样本、单中心')));
    assert.equal(cards[0].children.filter(row => row.attributes.href).length, 0);
    const link = cards[1].children.find(row => row.attributes.href);
    assert.ok(link.attributes.href.startsWith('https://pubmed.ncbi.nlm.nih.gov/123/'));
    assert.equal(link.attributes.target, '_blank');
    assert.equal(link.attributes.rel, 'noopener noreferrer');
    const excerptWrap = cards[1].children.at(-1), excerpt = excerptWrap.children[0], button = excerptWrap.children[1];
    assert.equal(button.textContent, '展开摘录');
    assert.equal(excerpt.classList.contains('collapsed'), true); button.onclick();
    assert.equal(excerpt.classList.contains('collapsed'), false); button.onclick();
    assert.equal(excerpt.classList.contains('collapsed'), true);
    assert.equal(cards[2].children.filter(row => row.attributes.href).length, 0);
    for (const url of ['javascript:alert(1)', 'data:text/plain,hello', '//evil.example', 'https://', 'ftp://example.org/file']) assert.equal(t.scope.tongueSafeSourceUrl(url), '');
    checks++;
  }
  // List refresh and search ignore older results and distinguish failed loads from empty docs.
  {
    const t = fresh();
    t.scope.kbListSequence = 0;
    for (const name of ['kbLoadDocs', 'kbSearch', 'escapeHtml']) vm.runInContext(functionSource(source, name), t.scope);
    const old = t.scope.kbLoadDocs();
    t.get('kbSearchInput').value = '舌苔';
    const current = t.scope.kbSearch();
    t.requests[1].respond({ code: 0, data: [{ id: 2, title: '新的搜索结果', content: '摘要' }] }); await current;
    t.requests[0].respond({ code: 0, data: [{ id: 1, title: '旧的全量结果', content: '过期' }] }); await old;
    assert.ok(t.get('kbList').innerHTML.includes('新的搜索结果'));
    assert.ok(!t.get('kbList').innerHTML.includes('旧的全量结果'));
    const failed = t.scope.kbLoadDocs(); t.requests[2].respond({ code: 1, message: '文档读取失败' }); await failed;
    assert.equal(t.get('kbList').textContent, '文档读取失败');
    const disconnected = t.scope.kbLoadDocs(); t.requests[3].reject(new Error('Failed to fetch')); await disconnected;
    assert.match(t.get('kbList').textContent, /连接失败.*刷新文档/);
    checks++;
  }
  // Both list and search expose real buttons whose events do not open the card.
  {
    const t = fresh();
    t.scope.kbListSequence = 0;
    for (const name of ['kbLoadDocs', 'kbSearch', 'escapeHtml']) vm.runInContext(functionSource(source, name), t.scope);
    for (const name of ['kbLoadDocs', 'kbSearch']) {
      t.get('kbSearchInput').value = name === 'kbSearch' ? '舌色' : '';
      const done = t.scope[name]();
      t.requests.at(-1).respond({ code: 0, data: [{ id: 7, title: '<img src=x onerror=alert(1)>', content: '摘要', category: '舌象研究文献' }] });
      await done;
      const html = t.get('kbList').innerHTML;
      assert.ok(html.includes('&lt;img src=x onerror=alert(1)&gt;'));
      assert.ok(!html.includes('<img src=x onerror=alert(1)>'));
      const buttons = [...html.matchAll(/<button\b([^>]+)>([^<]+)<\/button>/g)];
      const edit = buttons.find(match => match[2].trim() === '编辑');
      const remove = buttons.find(match => match[2].trim() === '删除');
      assert.ok(edit && remove, `${name} must expose edit and delete buttons`);
      let stopped = 0, edited = 0, deleted = 0;
      t.scope.event = { stopPropagation() { stopped++; } };
      t.scope.kbEditDoc = id => { edited = id; };
      t.scope.kbDeleteDoc = id => { deleted = id; };
      for (const button of [edit, remove]) {
        assert.match(button[1], /type="button"/);
        const handler = button[1].match(/onclick="([^"]+)"/)[1];
        vm.runInContext(handler, t.scope);
      }
      assert.equal(stopped, 2);
      assert.equal(edited, 7);
      assert.equal(deleted, 7);
    }
    checks++;
  }
  function deleteButton(title = '待删除文献') {
    const button = element();
    button.textContent = '删除';
    button.closest = selector => {
      assert.equal(selector, '.kb-item');
      return { querySelector(selector) { assert.equal(selector, '.kb-item-title'); return { textContent: title }; } };
    };
    return button;
  }
  // Cancellation leaves the document untouched; malformed IDs never send requests.
  {
    const t = fresh(), button = deleteButton('文献 A');
    assert.equal(await t.scope.kbDeleteDoc(7, button), false);
    assert.equal(t.requests.length, 0);
    assert.match(t.confirmations[0], /《文献 A》/);
    assert.match(t.confirmations[0], /无法恢复/);
    assert.equal(button.disabled, false);
    assert.equal(button.textContent, '删除');
    for (const id of ['1;DROP TABLE knowledge_docs', 0, -1, 1.5]) assert.equal(await t.scope.kbDeleteDoc(id, button), false);
    assert.equal(t.confirmations.length, 1);
    assert.equal(t.requests.length, 0);
    checks++;
  }
  // Confirmed deletion uses the real auth wrapper, deduplicates, preserves current
  // search and prevents an older list response from restoring the removed card.
  {
    const t = harness(source, { auth: true }), button = deleteButton('<script>alert(1)</script>');
    t.scope.confirmed = true;
    t.scope.kbListSequence = 0;
    for (const name of ['kbLoadDocs', 'kbSearch', 'escapeHtml']) vm.runInContext(functionSource(source, name), t.scope);
    const oldList = t.scope.kbLoadDocs();
    const done = t.scope.kbDeleteDoc(7, button), req = t.requests[1];
    assert.equal(req.url, '/api/v1/knowledge/docs/7');
    assert.equal(req.options.method, 'DELETE');
    assert.equal(req.options.headers.get('Authorization'), 'Bearer test-token');
    assert.ok(t.confirmations[0].includes('<script>alert(1)</script>'), 'confirmation uses plain title text');
    assert.equal(button.disabled, true);
    assert.match(button.textContent, /删除中/);
    assert.equal(await t.scope.kbDeleteDoc(7, deleteButton()), false);
    assert.equal(t.requests.length, 2, 'duplicate button events must not send a second delete');
    t.get('kbSearchInput').value = '舌色';
    req.respond({ code: 0, data: { id: 7 } });
    assert.equal(await done, true);
    assert.equal(t.requests[2].url, '/api/v1/knowledge/search?q=' + encodeURIComponent('舌色'));
    t.requests[2].respond({ code: 0, data: [{ id: 8, title: '保留文献', content: '摘要' }] });
    await new Promise(setImmediate);
    t.requests[0].respond({ code: 0, data: [{ id: 7, title: '已删除的旧结果', content: '过期' }] });
    await oldList;
    assert.ok(t.get('kbList').innerHTML.includes('保留文献'));
    assert.ok(!t.get('kbList').innerHTML.includes('已删除的旧结果'));
    assert.equal(t.get('kbSearchInput').value, '舌色');
    assert.equal(button.disabled, false);
    assert.equal(button.textContent, '删除');
    assert.equal(t.notifications.at(-1), '文献已删除');
    checks++;
  }
  // Failed deletion keeps the list and restores its control so a retry is possible.
  {
    const t = fresh(), button = deleteButton();
    t.scope.confirmed = true;
    t.get('kbList').innerHTML = '原有文献';
    let refreshes = 0;
    t.scope.kbSearch = () => { refreshes++; };
    for (const [payload, status, expected] of [
      [{}, 401, /登录已过期/], [{}, 403, /没有删除/], [{ detail: '数据库忙，请稍后重试' }, 500, /数据库忙/],
      [{}, 503, /服务暂时不可用/], [{ code: 1, message: '删除被拒绝' }, 200, /删除被拒绝/],
    ]) {
      const done = t.scope.kbDeleteDoc(7, button);
      t.requests.at(-1).respond(payload, status === 200, status);
      assert.equal(await done, false);
      assert.match(t.notifications.at(-1), expected);
      assert.equal(button.disabled, false);
      assert.equal(button.textContent, '删除');
      assert.equal(t.get('kbList').innerHTML, '原有文献');
    }
    const network = t.scope.kbDeleteDoc(7, button);
    t.requests.at(-1).reject(new TypeError('Failed to fetch'));
    assert.equal(await network, false);
    assert.match(t.notifications.at(-1), /连接服务失败/);
    const malformed = t.scope.kbDeleteDoc(7, button);
    t.requests.at(-1).badJson(200);
    assert.equal(await malformed, false);
    assert.match(t.notifications.at(-1), /响应异常.*核对文献/);
    assert.equal(refreshes, 0);
    assert.equal(button.disabled, false);
    checks++;
  }
  // Another tab may already have removed this document: reconcile the list once.
  {
    const t = fresh();
    t.scope.confirmed = true;
    let refreshes = 0;
    t.scope.kbSearch = () => { refreshes++; };
    const done = t.scope.kbDeleteDoc(7, deleteButton());
    t.requests[0].respond({ detail: '文档不存在' }, false, 404);
    assert.equal(await done, true);
    assert.equal(refreshes, 1);
    assert.match(t.notifications.at(-1), /文献已不存在/);
    checks++;
  }
  // Cached pages with a missing shared helper give a refresh instruction.
  {
    const t = fresh();
    t.scope.tongueDeleteKnowledgeDoc = undefined;
    await t.scope.kbDeleteDoc(7, deleteButton());
    assert.match(t.notifications.at(-1), /刷新页面/);
    assert.equal(t.requests.length, 0);
    checks++;
  }
  console.log(`PASS ${file}: TXT upload, edit/delete actions, cancellation and safe errors`);
}

async function main() {
  new vm.Script(read('web/static/js/frontend.js'), { filename: 'web/static/js/frontend.js' });
  checkMarkup('web/desktop.html');
  checkMarkup('web/app.html', 'web/static/js/app.js');
  await checkVariant('web/desktop.html');
  await checkVariant('web/static/js/app.js');
  console.log(`Knowledge upload regression checks passed (${checks} scenarios).`);
}
main().catch(error => { console.error(error); process.exitCode = 1; });
