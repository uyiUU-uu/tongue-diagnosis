// Real mobile handlers with isolated transport and local file previews.
// node scripts/test_mobile_analysis.cjs (no credentials, API, or dependencies)
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const source = fs.readFileSync(path.join(__dirname, '../web/static/js/app.js'), 'utf8');

function functionSource(name) {
  const start = source.indexOf('function ' + name + '(');
  assert.ok(start >= 0, 'missing real handler ' + name);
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
  throw new Error('unclosed handler ' + name);
}

function page() {
  const elements = new Map(), requests = [], errors = [], rendered = [], steps = [], timers = [];
  const created = [], revoked = [], readers = [];
  let completed = 0;
  function get(id) {
    if (!elements.has(id)) {
      const classes = new Set();
      elements.set(id, {
        value: '', src: '', style: {}, disabled: false, checked: false,
        classList: {
          add: (...names) => names.forEach(name => classes.add(name)),
          remove: (...names) => names.forEach(name => classes.delete(name)),
          contains: name => classes.has(name),
        },
        removeAttribute(name) { delete this[name]; },
      });
    }
    return elements.get(id);
  }
  const scope = {
    selectedFile: new Blob(['photo'], { type: 'image/jpeg' }), currentMemberId: 1,
    tongueClearResultState() {},
    memberVersion: 0, analysisSequence: 0, activeAnalyzeXhr: null, selectedPreviewUrl: '',
    document: { getElementById: get },
    resetLoadingSteps() { steps.push(['reset']); }, activateStep: n => steps.push(['active', n]),
    markStepDone: n => steps.push(['done', n]), finishLoadingSteps() { completed++; },
    showResults: data => rendered.push(data), showError: message => errors.push(message),
    showToast: message => errors.push(message), handleConsentError: data => !!data?.data?.consent_required,
    setTimeout: (...args) => timers.push(args),
    URL: {
      createObjectURL(blob) { const url = 'blob:selected-' + created.length; created.push({ blob, url }); return url; },
      revokeObjectURL: url => revoked.push(url),
    },
    FileReader: class { constructor() { readers.push(this); } readAsDataURL(file) { this.file = file; } },
    FormData: class { constructor() { this.values = {}; } append(key, value) { this.values[key] = value; } },
    XMLHttpRequest: class {
      constructor() {
        this.events = {}; this.uploadEvents = {};
        this.upload = { addEventListener: (name, callback) => { this.uploadEvents[name] = callback; } };
        requests.push(this);
      }
      addEventListener(name, callback) { this.events[name] = callback; }
      open(method, url) { this.method = method; this.url = url; }
      send(body) { this.body = body.values; }
      abort() { this.events.abort?.(); }
    },
  };
  for (const name of ['btnAnalyze', 'loadingBar', 'loadingText', 'errorBox', 'results', 'previewImg',
    'uploadPlaceholder', 'uploadActions', 'btnReselect', 'cameraHint']) scope[name] = get(name);
  scope.window = scope;
  vm.createContext(scope);
  for (const name of ['analyze', 'showAnalysisDuration', 'releaseSelectedPreview', 'handleFile', 'resetUpload']) {
    vm.runInContext(functionSource(name), scope);
  }
  return { scope, get, requests, errors, rendered, steps, timers, created, revoked, readers, completed: () => completed };
}

function respond(xhr, status, payload) {
  xhr.status = status;
  xhr.responseText = typeof payload === 'string' ? payload : JSON.stringify(payload);
  xhr.events.load();
}

{
  const p = page();
  p.scope.analyze();
  const xhr = p.requests[0];
  assert.equal(xhr.method, 'POST');
  assert.equal(xhr.url, '/api/v1/tongue/analyze');
  assert.equal(xhr.timeout, 120000);
  assert.equal(xhr.body.generate_gradcam, 'false');
  assert.equal(xhr.body.include_images, undefined);
  assert.equal(p.timers.length, 0, 'do not invent segmentation/report stages with timers');
  xhr.uploadEvents.progress({ lengthComputable: true, loaded: 2, total: 4 });
  assert.equal(p.get('loadingText').textContent, '正在上传图片 50%');
  assert.deepEqual(p.steps, [['reset'], ['active', 1]], 'upload progress cannot report inference completion');
  xhr.uploadEvents.load();
  assert.equal(p.get('loadingText').textContent, '图片已发送，等待服务器分析结果...');
  assert.deepEqual(p.steps.slice(-2), [['done', 1], ['active', 2]]);
  assert.equal(p.completed(), 0);
  respond(xhr, 200, { code: 0, data: { request_id: 'current' } });
  assert.equal(p.completed(), 1);
  assert.equal(p.rendered[0].request_id, 'current');
  assert.equal(p.get('btnAnalyze').disabled, false);
  assert.equal(p.get('loadingBar').classList.contains('active'), false);
}
for (const [status, payload] of [[500, { code: 500, message: '推理失败' }],
  [200, { code: 1, message: '分析失败' }], [502, '<html>Unavailable</html>'],
  [403, { code: 403, message: '需要同意', data: { consent_required: true } }]]) {
  const p = page();
  p.scope.analyze();
  respond(p.requests[0], status, payload);
  assert.equal(p.completed(), 0, 'an unsuccessful response must not mark analysis completed');
  assert.equal(p.rendered.length, 0);
  assert.equal(p.errors.length, 1);
  assert.equal(p.get('btnAnalyze').disabled, false);
  assert.equal(p.get('loadingText').textContent, '分析未完成');
}
for (const event of ['timeout', 'error', 'abort']) {
  const p = page();
  p.scope.analyze();
  p.requests[0].events[event]();
  assert.equal(p.requests.length, 1, 'transport failures must not automatically repeat a POST');
  assert.equal(p.completed(), 0);
  assert.equal(p.get('btnAnalyze').disabled, false);
  assert.equal(p.get('loadingBar').classList.contains('active'), false);
  assert.equal(p.scope.activeAnalyzeXhr, null);
  assert.ok(p.errors[0]);
}
{
  const p = page();
  p.scope.analyze();
  const stale = p.requests[0];
  p.scope.memberVersion++;
  p.scope.currentMemberId = 2;
  p.scope.analyze();
  const before = p.get('loadingText').textContent;
  stale.uploadEvents.progress({ lengthComputable: true, loaded: 1, total: 1 });
  stale.uploadEvents.load();
  stale.events.timeout();
  respond(stale, 200, { code: 0, data: { member_id: 1 } });
  assert.equal(p.get('loadingText').textContent, before);
  assert.equal(p.errors.length, 0);
  assert.equal(p.rendered.length, 0);
  assert.equal(p.scope.activeAnalyzeXhr, p.requests[1]);
  respond(p.requests[1], 200, { code: 0, data: { member_id: 2 } });
  assert.equal(p.rendered[0].member_id, 2);
}
{
  const p = page();
  p.scope.handleFile(new Blob(['first'], { type: 'image/jpeg' }));
  const first = p.created[0].url;
  assert.equal(p.get('previewImg').src, first);
  assert.equal(p.readers.length, 0, 'local previews should not duplicate the file as base64');
  assert.equal(p.get('btnAnalyze').disabled, false);
  p.scope.handleFile(new Blob(['second'], { type: 'image/png' }));
  assert.deepEqual(p.revoked, [first]);
  assert.equal(p.get('previewImg').src, p.created[1].url);
  p.scope.resetUpload();
  assert.deepEqual(p.revoked, [first, p.created[1].url]);
  assert.equal(p.scope.selectedFile, null);
}
{
  const p = page();
  p.scope.URL.createObjectURL = undefined;
  p.scope.handleFile(new Blob(['first'], { type: 'image/jpeg' }));
  assert.equal(p.get('btnAnalyze').disabled, true);
  p.scope.handleFile(new Blob(['second'], { type: 'image/png' }));
  p.readers[0].onload({ target: { result: 'data:image/jpeg;base64,old' } });
  assert.equal(p.get('previewImg').src, undefined, 'an old FileReader must not show an obsolete photo');
  p.readers[1].onload({ target: { result: 'data:image/png;base64,new' } });
  assert.equal(p.get('previewImg').src, 'data:image/png;base64,new');
  assert.equal(p.get('btnAnalyze').disabled, false);
}
{
  const p = page();
  p.scope.showAnalysisDuration({ getResponseHeader: () => 'app;dur=600.00, pipeline;dur=428.53, inference;dur=144.00' }, 12500);
  assert.equal(p.get('analysisDuration').textContent, '本次用时 12.5 秒 · 电脑处理 0.4 秒');
  for (const header of ['', 'pipeline;dur=NaN', 'pipeline;dur=-1', 'pipeline;dur=1.2.3', 'pipeline;dur=999999']) {
    p.scope.showAnalysisDuration({ getResponseHeader: () => header }, 12500);
    assert.equal(p.get('analysisDuration').textContent, '本次用时 12.5 秒');
  }
  p.scope.resetUpload();
  assert.equal(p.get('analysisDuration').style.display, 'none');
  p.scope.showAnalysisDuration({}, 3000);
  p.scope.handleFile(new Blob(['new'], { type: 'image/jpeg' }));
  assert.equal(p.get('analysisDuration').style.display, 'none');
}
console.log('mobile analysis: real upload events, successful completion only, timeout recovery, stale member guards, local previews and URL release passed');
