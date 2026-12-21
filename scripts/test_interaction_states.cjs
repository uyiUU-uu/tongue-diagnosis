// Real presentation/transport functions, synthetic DOM and responses only.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const path = require('node:path');
const root = path.resolve(__dirname, '..');
const read = file => fs.readFileSync(path.join(root, file), 'utf8');
function sourceFunction(source, name) {
  const start = source.indexOf('function ' + name + '(');
  assert.ok(start >= 0, name);
  const end = source.indexOf('\nfunction ', start + 10);
  return source.slice(start, end < 0 ? undefined : end);
}
function setup(file, names = []) {
  const nodes = new Map(), downloads = [], urls = [], timers = [], toasts = [], rendered = [], requests = [];
  function node() {
    const classes = new Set();
    return { style: {}, textContent: '', innerHTML: '', value: '', checked: false, children: [],
      options: [], selectedIndex: -1, disabled: false,
      classList: { add: (...xs) => xs.forEach(x => classes.add(x)), remove: (...xs) => xs.forEach(x => classes.delete(x)), contains: x => classes.has(x) },
      appendChild(x) { this.children.push(x); }, insertAdjacentHTML(_, value) { this.innerHTML += value; },
      setAttribute(k, v) { this[k] = v; }, removeAttribute(k) { delete this[k]; },
      click() { downloads.push(this); }, remove() {}, scrollIntoView() {},
    };
  }
  const get = id => { if (!nodes.has(id)) nodes.set(id, node()); return nodes.get(id); };
  const scope = { console, Blob, URL: { createObjectURL(blob) { urls.push(blob); return 'blob:fixture'; }, revokeObjectURL() {} },
    document: { getElementById: get, createElement: node, body: node(), querySelectorAll: () => [], querySelector: () => ({ id: 'page-home' }) },
    location: {}, matchMedia: () => ({ matches: false }),
    setTimeout: (f, ms) => { timers.push({ f, ms }); },
    currentMemberId: 1, memberVersion: 1, analysisSequence: 0, selectedFile: {}, activeAnalyzeXhr: null,
    resetLoadingSteps() {}, setLoadingStep() {}, activateStep() {}, finishLoadingSteps() {}, markStepDone() {},
    loadAlerts() {}, loadAllMemberSelects() {}, loadHealthGauge() {}, updateChatContext() {},
    renderAnalysisCards(hr) { get('analysisGrid').textContent = hr.constitution.type; },
    showToast: value => toasts.push(value),
    showError: value => { get('errorBox').textContent = value; }, handleConsentError: () => false,
    switchTab: value => rendered.push(['tab', value]), showDetail: id => rendered.push(['detail', id]),
    showResults: data => rendered.push(data), showAnalysisDuration() {},
    FormData: class { constructor() { this.values = {}; } append(k,v) { this.values[k] = v; } },
    XMLHttpRequest: class {
      constructor() { this.events = {}; this.up = {}; this.upload = { addEventListener: (n,f) => this.up[n] = f }; requests.push(this); }
      addEventListener(n,f) { this.events[n] = f; } open() {} send(data) { this.data = data.values; }
      abort() { this.events.abort?.(); }
    },
  };
  scope.window = scope;
  for (const id of ['btnAnalyze','loadingBar','loadingText','errorBox','results','previewImg','uploadPlaceholder','uploadActions','btnReselect','cameraHint']) scope[id] = get(id);
  get('memberSelect').options = [{ textContent: '合成成员 A' }]; get('memberSelect').selectedIndex = 0;
  vm.createContext(scope); vm.runInContext(read('web/static/js/frontend.js'), scope);
  if (file) for (const name of names) vm.runInContext(sourceFunction(read(file), name), scope);
  return { scope, get, downloads, urls, timers, toasts, rendered, requests };
}
function report(overrides = {}) {
  const result = { member_id: 1, request_id: 'synthetic-request', history_id: 42, persistence_status: 'saved', rejected: false,
    suggestion: '普通参考内容', health_report: { constitution: { type: '仅作展示的合成体质', description: '合成描述' }, diet_advice: '合成饮食', lifestyle_advice: '合成作息', review_advice: '合成复查' } };
  for (const task of ['color','coated','crack','indent']) result[task] = { name: '合成特征', confidence: .8 };
  return { ...result, ...overrides };
}
async function main() {
  for (const file of ['web/desktop.html', 'web/static/js/app.js']) {
    const p = setup(file, ['setFeature','showResults']);
    p.scope.showResults(report({ rejected: true, history_id: null, persistence_status: 'failed' }));
    for (const id of ['resultFeatures','suggestionBox','constitutionBanner','analysisCard','adviceCard']) assert.equal(p.get(id).style.display, 'none', file + ':' + id);
    assert.equal(p.get('rCrack').textContent, '暂不能判断');
    assert.equal(p.get('cbType').textContent, '');
    assert.equal(p.get('rejectedActions').style.display, 'flex');
    assert.match(p.get('persistenceMessage').textContent, /保存失败/);
    assert.equal(p.get('savedHistoryButton').style.display, 'none');
    assert.equal(p.scope.tongueDownloadCurrentReport(), true);
    const text = await p.urls[0].text();
    assert.match(text, /合成成员 A/); assert.match(text, /synthetic-request/); assert.match(text, /信息不足/);
    assert.ok(!text.includes('合成饮食') && !text.includes('合成体质') && !text.includes('合成特征'), 'legacy rejected inference must not be exported');
    p.scope.showResults(report());
    for (const id of ['resultFeatures','suggestionBox','constitutionBanner','analysisCard','adviceCard']) assert.notEqual(p.get(id).style.display, 'none', 'normal result must restore ' + id);
    assert.equal(p.get('cbType').textContent, '仅作展示的合成体质');
    assert.equal(p.get('rejectedActions').style.display, 'none');
    assert.match(p.get('persistenceMessage').textContent, /已保存到/);
    p.get('savedHistoryButton').onclick();
    assert.equal(JSON.stringify(p.rendered.slice(-2)), '[ ["tab","history"], ["detail",42] ]'.replaceAll(' ',''));
    p.scope.currentMemberId = 2; const n = p.rendered.length; p.get('savedHistoryButton').onclick();
    assert.equal(p.rendered.length, n, 'a stale saved action must not open for another member');
    p.scope.showResults(report({ history_id: null, persistence_status: 'disabled' }));
    assert.match(p.get('persistenceMessage').textContent, /未开启历史保存/);
    assert.equal(p.get('savedHistoryButton').style.display, 'none');
    p.scope.tongueClearResultState(); assert.equal(p.scope.tongueDownloadCurrentReport(), false);
    console.log(file + ': rejected legacy report suppression, normal recovery, storage states, download and record binding passed');
  }
  const helper = setup();
  for (const rejected of [true, 1]) {
    const html = helper.scope.tongueHistoryDetailHtml({ rejected, constitution:'旧肯定结论', suggestion:'旧判断', health_report:{ diet_advice:'旧饮食' } });
    assert.match(html,/信息不足/); assert.match(html,/重新拍摄/);
    assert.ok(!html.includes('旧肯定结论') && !html.includes('旧饮食') && !html.includes('旧判断'));
  }
  helper.scope.tongueRenderPersistence(report({ history_id: null, persistence_status: undefined }), { memberId: 1 });
  assert.match(helper.get('persistenceMessage').textContent,/暂不能确认/);
  for (const file of ['web/desktop.html','web/static/js/app.js']) {
    const p=setup(file,['analyze','cancelAnalysis']); p.scope.analyze();
    const xhr=p.requests[0]; assert.equal(xhr.timeout,120000); assert.equal(p.timers.length,0,'do not invent processing stages');
    xhr.up.load(); assert.match(p.get('loadingText').textContent,/等待服务器/);
    xhr.events.timeout(); assert.equal(p.get('btnAnalyze').disabled,false); assert.match(p.get('errorBox').textContent,/历史记录/);
    assert.equal(p.scope.selectedFile != null,true,'timeout must retain the photo');
    p.scope.analyze(); p.scope.cancelAnalysis(); assert.match(p.get('errorBox').textContent,/服务器可能仍在处理/);
    assert.equal(p.get('btnCancelAnalysis').style.display,'none');
    console.log(file+': event-driven progress, timeout and stop-waiting recovery passed');
  }
  for (const file of ['web/app.html','web/desktop.html']) {
    const s=read(file);
    for (const id of ['resultMember','resultState','resultFeatures','analysisCard','adviceCard','rejectedActions','persistenceBox','persistenceMessage','savedHistoryButton','btnCancelAnalysis']) assert.equal((s.match(new RegExp('id="'+id+'"','g'))||[]).length,1,file+':'+id);
    assert.ok(s.includes('20261030-stages12'));
  }
  console.log('history rejection compatibility and unique result state regions passed');
}
main().catch(error=>{console.error(error);process.exitCode=1;});
