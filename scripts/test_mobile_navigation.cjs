// Exercise the actual mobile navigator/tab handler without accounts or cameras.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const read = file => fs.readFileSync(path.join(__dirname, '..', file), 'utf8');
const app = read('web/static/js/app.js').replace(/\r/g, '');
const switchSource = app.slice(app.indexOf('function switchTab('), app.indexOf('\n// ============================================================', app.indexOf('function switchTab(')));
function setup(search = '', hash = '') {
  const docEvents = new Map(), winEvents = new Map(), nodes = new Map(), timers = new Map();
  let now = 1000, timer = 0, cameraStops = 0, active = 'home';
  const tabs = ['chat', 'home', 'diagnose', 'history', 'knowledge', 'profile'];
  function node(id = '') {
    const classes = new Set();
    return { id, nodeType: 1, style: {}, attributes: {}, hidden: false, children: [], textContent: '',
      closest: () => null, scrollWidth: 0, clientWidth: 0,
      classList: { add(value) { classes.add(value); if (id.startsWith('page-') && value === 'active') active = id.slice(5); }, remove(value) { classes.delete(value); }, contains: value => classes.has(value) },
      setAttribute(key, value) { this.attributes[key] = value; },
      insertBefore(child) { this.children.unshift(child); child.parentNode = this; if (child.id) nodes.set(child.id, child); },
    };
  }
  for (const name of tabs) nodes.set('page-' + name, node('page-' + name));
  nodes.get('page-home').classList.add('active');
  for (const id of ['cameraOverlay', 'detailModal', 'modalOverlay', 'kbEditorOverlay', 'consentOverlay']) nodes.set(id, node(id));
  nodes.get('consentOverlay').style.display = 'none';
  const uploadParent = node('uploadParent');
  const upload = node('uploadZone'); upload.parentNode = uploadParent; nodes.set('uploadZone', upload);
  const tabNodes = tabs.map(() => node());
  const scope = {
    console, URLSearchParams, Number, Object, Date: { now: () => now }, innerWidth: 390,
    visualViewport: { scale: 1 }, scrollY: 0,
    currentMemberId: 2, lastDiagnosis: { history_id: 99, member_id: 2 }, selectedFile: { fixture: true },
    cameraOpening: false, cameraStream: null,
    document: { readyState: 'loading', body: node('body'), getElementById: id => nodes.get(id) || null,
      createElement: () => node(),
      querySelector(selector) {
        if (selector === '.page.active') return nodes.get('page-' + active);
        return ['cameraOverlay', 'detailModal', 'modalOverlay', 'kbEditorOverlay'].some(id => nodes.get(id).classList.contains('active')) ? nodes.get('cameraOverlay') : null;
      },
      querySelectorAll: selector => selector === '.page' ? tabs.map(name => nodes.get('page-' + name)) : tabNodes,
      addEventListener(name, callback) { docEvents.set(name, callback); },
    },
    addEventListener(name, callback) { winEvents.set(name, callback); },
    getComputedStyle: n => ({ overflowX: n.overflowX || 'visible' }),
    setTimeout(callback, delay) { timers.set(++timer, { callback, delay }); return timer; }, clearTimeout(id) { timers.delete(id); },
    scrollTo(x, y) { scope.scrollY = y; },
    closeCameraOverlay() { cameraStops++; scope.cameraStream = null; scope.cameraOpening = false; nodes.get('cameraOverlay').classList.remove('active'); },
  };
  for (const name of ['loadHomeRecent', 'loadMemberQuick', 'loadHomeSummary', 'loadTrend', 'loadHistory', 'kbLoadDocs', 'loadProfileInfo', 'loadStats', 'loadFingerprint', 'loadMemberList', 'loadAccountInfo', 'initChat']) scope[name] = () => {};
  scope.window = scope;
  function setUrl(value) {
    const url = new URL(value, 'http://fixture.test');
    scope.location = { href: url.href, pathname: url.pathname, search: url.search, hash: url.hash };
  }
  setUrl('/mobile' + search + hash);
  const entries = [{ url: scope.location.href, state: null }]; let index = 0, pushes = 0;
  scope.history = { state: null, scrollRestoration: 'auto',
    replaceState(value, unused, url) { setUrl(url); this.state = value; entries[index] = { state: value, url: scope.location.href }; },
    pushState(value, unused, url) { pushes++; setUrl(url); this.state = value; entries.splice(index + 1); entries.push({ state: value, url: scope.location.href }); index++; },
    go(offset) { index += offset; const entry = entries[index]; setUrl(entry.url); this.state = entry.state; winEvents.get('popstate')({ state: entry.state }); },
  };
  vm.createContext(scope); vm.runInContext(read('web/static/js/mobile-navigation.js'), scope); vm.runInContext(switchSource, scope);
  const controller = scope.tongueInstallMobileNavigation({ showTab: scope.switchTab, getTab: () => active, releaseCamera: scope.closeCameraOverlay });
  docEvents.get('DOMContentLoaded')();
  function gesture(target = node(), options = {}) {
    const start = { identifier: 1, clientX: options.x ?? 260, clientY: 220 };
    docEvents.get('touchstart')({ target, touches: options.pinch ? [start, { ...start, identifier: 2 }] : [start] });
    if (options.movePinch) docEvents.get('touchmove')({ touches: [start, { ...start, identifier: 2 }] });
    if (options.cancel) docEvents.get('touchcancel')({});
    now += 100;
    docEvents.get('touchend')({ target, touches: [], changedTouches: [{ ...start, clientX: options.endX ?? 100 }] });
  }
  return { scope, controller, nodes, docEvents, winEvents, node, gesture, active: () => active, pushes: () => pushes,
    cameraStops: () => cameraStops, flushScroll() { for (const [id, item] of [...timers]) if (item.delay === 100) { timers.delete(id); item.callback(); } } };
}

// Back/forward retains member/report/file identity, restores scroll and releases a camera stream.
const p = setup();
assert.equal(p.active(), 'home'); assert.equal(p.pushes(), 0);
const member = p.scope.currentMemberId, diagnosis = p.scope.lastDiagnosis, file = p.scope.selectedFile;
p.scope.scrollY = 430; p.scope.switchTab('history'); assert.equal(p.pushes(), 1);
p.scope.scrollY = 270; p.winEvents.get('scroll')(); p.flushScroll();
p.scope.cameraStream = {}; p.nodes.get('cameraOverlay').classList.add('active');
p.scope.history.go(-1); assert.equal(p.active(), 'home'); assert.equal(p.scope.scrollY, 430); assert.equal(p.cameraStops(), 1);
p.scope.history.go(1); assert.equal(p.active(), 'history'); assert.equal(p.scope.scrollY, 270); assert.equal(p.pushes(), 1);
assert.equal(p.scope.currentMemberId, member); assert.equal(p.scope.lastDiagnosis, diagnosis); assert.equal(p.scope.selectedFile, file);
p.scope.cameraOpening = true; p.scope.switchTab('diagnose'); assert.equal(p.cameraStops(), 2);
const pushes = p.pushes(); assert.equal(p.scope.switchTab('invalid'), false); assert.equal(p.pushes(), pushes);
p.winEvents.get('pagehide')(); assert.equal(p.cameraStops(), 3);

// Blank single-finger swipes navigate; controls, images, scroll strips, zoom and native edge gestures do not.
const g = setup();
g.gesture(); assert.equal(g.active(), 'diagnose');
for (const selector of ['input', 'textarea', 'select', 'button', 'a', 'label', '[contenteditable]', 'img', 'video', 'canvas', '.upload-zone', '.source-card', '.member-quick']) {
  const target = g.node(); target.closest = selectors => selectors.split(',').includes(selector) ? target : null;
  g.gesture(target); assert.equal(g.active(), 'diagnose', selector);
}
const scroller = g.node(); scroller.scrollWidth = 700; scroller.clientWidth = 300; scroller.overflowX = 'auto';
g.gesture(scroller); assert.equal(g.active(), 'diagnose');
for (const options of [{ pinch: true }, { movePinch: true }, { cancel: true }, { x: 10 }, { x: 385 }]) { g.gesture(undefined, options); assert.equal(g.active(), 'diagnose'); }
g.scope.visualViewport.scale = 2; g.gesture(); assert.equal(g.active(), 'diagnose'); g.scope.visualViewport.scale = 1;
g.nodes.get('cameraOverlay').classList.add('active'); g.gesture(); assert.equal(g.active(), 'diagnose'); g.nodes.get('cameraOverlay').classList.remove('active');
g.nodes.get('consentOverlay').style.display = 'flex'; g.gesture(); assert.equal(g.active(), 'diagnose');

// Initial page hints and report links coexist without creating an automatic report context.
const guide = setup('?capture_hint=album', '#tab=diagnose');
assert.equal(guide.active(), 'diagnose'); assert.match(guide.nodes.get('captureGuideHint').textContent, /相册选择/);
assert.equal(guide.scope.location.search, '');
assert.equal(setup('?tab=profile').active(), 'profile');
assert.equal(setup('', '#tab=unknown').active(), 'home');
const report = setup('?chat_member_id=2&chat_history_id=99', '#tab=diagnose');
assert.equal(report.active(), 'home'); assert.match(report.scope.location.search, /chat_history_id=99/);
assert.equal(report.scope.lastDiagnosis.history_id, 99);

const html = read('web/app.html');
assert.ok(!/maximum-scale|user-scalable=no/.test(html));
assert.ok(html.indexOf('mobile-navigation.js') < html.indexOf('/static/js/app.js'));
const guideHtml = read('web/capture-guide.html');
const script = guideHtml.match(/<script>\s*([\s\S]*?)<\/script>/)[1];
const link = { window: { location: {} } }; vm.createContext(link); vm.runInContext(script, link);
for (const [name, destination] of Object.entries({ onBack: '/mobile#tab=home', onSkip: '/mobile#tab=diagnose', onCapture: '/mobile?capture_hint=camera#tab=diagnose', onAlbum: '/mobile?capture_hint=album#tab=diagnose' })) {
  link[name](); assert.equal(link.window.location.href, destination);
}
console.log('Mobile navigation: safe swipes/zoom, tab back/forward, scroll restoration, camera cleanup, unchanged member/report ownership and guide handoff passed');
