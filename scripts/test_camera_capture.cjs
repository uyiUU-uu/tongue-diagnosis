// Run the real mobile camera handlers with isolated DOM/media streams.
// No browser, credentials, real camera, or dependencies are needed.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const root = path.resolve(__dirname, '..');
const source = fs.readFileSync(path.join(root, 'web/static/js/app.js'), 'utf8');
const html = fs.readFileSync(path.join(root, 'web/app.html'), 'utf8');
const start = source.indexOf('var uploadZone =');
const end = source.indexOf('// 从相册选择图片', start);
assert.ok(start >= 0 && end > start, 'the real camera block must be found');
const tick = () => new Promise(resolve => setImmediate(resolve));
async function settle() { await tick(); await tick(); }

function fakeStream(facing) {
  const track = {
    kind: 'video', stopped: false, stopCalls: 0, readyState: 'live',
    getSettings: () => ({ facingMode: facing, width: 1280, height: 720 }),
    stop() { this.stopped = true; this.stopCalls++; this.readyState = 'ended'; },
  };
  return { track, getTracks: () => [track], getVideoTracks: () => [track] };
}

function page() {
  const elements = new Map(), requests = [], messages = [], drawings = [], timers = new Map();
  const objectUrls = [], revokedUrls = [], encodings = [], dataEncodings = [], selectedFiles = [];
  let timerId = 0;
  function element() {
    const classes = new Set(), attrs = new Map(), listeners = new Map();
    return {
      value: '', textContent: '', innerHTML: '', style: {}, disabled: false,
      files: [], srcObject: null, videoWidth: 1280, videoHeight: 720,
      clickCalls: 0, click() { this.clickCalls++; },
      play: () => Promise.resolve(), pause() {}, focus() {},
      classList: {
        add: name => classes.add(name), remove: name => classes.delete(name),
        contains: name => classes.has(name),
        toggle: (name, value) => value ? classes.add(name) : classes.delete(name),
      },
      setAttribute(name, value) { attrs.set(name, String(value)); },
      getAttribute(name) { return attrs.get(name) || null; },
      removeAttribute(name) { attrs.delete(name); },
      addEventListener(name, callback) { listeners.set(name, callback); },
      removeEventListener(name) { listeners.delete(name); },
      querySelector: () => null, querySelectorAll: () => [],
      getBoundingClientRect: () => ({ left: 0, top: 0, width: 360, height: 640 }),
      getContext: () => ({
        save() { drawings.push(['save']); }, restore() { drawings.push(['restore']); },
        scale(...values) { drawings.push(['scale', ...values]); },
        translate(...values) { drawings.push(['translate', ...values]); },
        drawImage(...values) { drawings.push(['drawImage', ...values]); },
      }),
      toDataURL(type, quality) { dataEncodings.push({ type, quality }); return 'data:' + type + ';base64,dGVzdA=='; },
      toBlob(callback, type, quality) {
        encodings.push({ type, quality, width: this.width, height: this.height });
        callback(new Blob(['test'], { type }));
      },
    };
  }
  const get = id => {
    if (!elements.has(id)) elements.set(id, element());
    return elements.get(id);
  };
  const scope = {
    document: {
      hidden: false, getElementById: get,
      querySelector: selector => selector === '.guide-shape' ? get('guideShape') : null,
      querySelectorAll: () => [], addEventListener() {}, removeEventListener() {},
      documentElement: { style: {} }, body: { style: {} },
    },
    navigator: { mediaDevices: {
      getUserMedia(constraints) {
        let resolve, reject;
        const promise = new Promise((yes, no) => { resolve = yes; reject = no; });
        requests.push({ constraints, resolve, reject });
        return promise;
      },
    } },
    location: { protocol: 'https:', hostname: 'camera-test.invalid' },
    Blob, Uint8Array, atob,
    URL: {
      createObjectURL(blob) { const url = 'blob:camera-' + objectUrls.length; objectUrls.push({ url, blob }); return url; },
      revokeObjectURL: url => revokedUrls.push(url),
    },
    File: globalThis.File || require('node:buffer').File,
    setTimeout(callback, delay) { const id = ++timerId; timers.set(id, { callback, delay }); return id; },
    clearTimeout: id => timers.delete(id),
    requestAnimationFrame: callback => scope.setTimeout(callback, 16),
    addEventListener() {}, removeEventListener() {},
    showToast: (...args) => messages.push(args), handleFile: file => selectedFiles.push(file),
    console: { warn() {}, log() {}, error() {} },
    innerWidth: 360, innerHeight: 640,
  };
  scope.window = scope;
  vm.createContext(scope);
  vm.runInContext(source.slice(start, end), scope, { filename: 'mobile-camera.js' });
  return { scope, get, requests, messages, drawings, timers, objectUrls, revokedUrls, encodings, dataEncodings, selectedFiles };
}

function facing(request) {
  const value = request.constraints.video.facingMode;
  return typeof value === 'string' ? value : value.exact || value.ideal;
}

async function opened(facingMode = 'user') {
  const p = page();
  p.scope.openCamera();
  assert.equal(p.requests.length, 1);
  assert.equal(p.requests[0].constraints.audio, false, 'tongue capture must not request the microphone');
  assert.equal(p.get('cameraSwitch').disabled, true, 'switching is disabled while permission or stream acquisition is pending');
  assert.equal(p.get('cameraShutter').disabled, true);
  const stream = fakeStream(facingMode);
  p.requests[0].resolve(stream);
  await settle();
  assert.equal(p.get('cameraVideo').srcObject, stream);
  assert.equal(p.get('cameraOverlay').classList.contains('active'), true);
  assert.equal(p.get('cameraSwitch').disabled, false);
  assert.equal(p.get('cameraShutter').disabled, false);
  return { ...p, stream };
}

async function main() {
  const cameraInput = html.match(/<input\b[^>]*\bid="cameraInput"[^>]*>/);
  assert.ok(cameraInput && /\bcapture="user"/.test(cameraInput[0]), 'system camera fallback should request the front camera');
  {
    const p = await opened();
    assert.equal(facing(p.requests[0]), 'user', 'selfie capture starts with the front camera');
    assert.equal(p.scope.cameraFacing, 'user');
    assert.equal(p.get('cameraSwitchLabel').textContent, '切换后置');
    assert.equal(p.get('cameraSwitch').getAttribute('aria-label'), '切换后置摄像头');
    assert.equal(p.get('cameraFacingStatus').textContent, '前置摄像头');
    assert.equal(p.get('cameraVideo').style.transform, 'scaleX(-1)');
    p.scope.capturePhoto();
    assert.ok(p.drawings.some(call => call[0] === 'scale' && call[1] === -1));
    p.scope.closeCameraOverlay();
    assert.equal(p.stream.track.stopped, true);
    assert.equal(p.get('cameraVideo').srcObject, null);
    assert.equal(p.get('cameraOverlay').classList.contains('active'), false);
  }
  {
    const p = await opened();
    p.scope.switchCameraFacing();
    assert.equal(p.stream.track.stopped, true, 'release front camera before acquiring the rear camera');
    assert.equal(facing(p.requests[1]), 'environment');
    const rear = fakeStream('environment');
    p.requests[1].resolve(rear);
    await settle();
    assert.equal(p.scope.cameraFacing, 'environment');
    assert.equal(p.get('cameraSwitchLabel').textContent, '切换前置');
    assert.equal(p.get('cameraFacingStatus').textContent, '后置摄像头');
    assert.equal(p.get('cameraVideo').srcObject, rear);
    assert.equal(p.get('cameraVideo').style.transform, 'none');
    p.drawings.length = 0;
    p.scope.capturePhoto();
    assert.equal(p.drawings.some(call => call[0] === 'scale' && call[1] === -1), false, 'rear pictures must not be mirrored');
    p.scope.retakePhoto();
    p.scope.switchCameraFacing();
    assert.equal(facing(p.requests[2]), 'user');
    const front = fakeStream('user');
    p.requests[2].resolve(front);
    await settle();
    assert.equal(p.scope.cameraFacing, 'user');
    assert.equal(rear.track.stopped, true);
    assert.equal(p.get('cameraVideo').srcObject, front);
    assert.equal(p.get('cameraVideo').style.transform, 'scaleX(-1)');
  }
  {
    const p = page();
    p.scope.openCamera();
    p.scope.closeCameraOverlay();
    const stale = fakeStream('user');
    p.requests[0].resolve(stale);
    await settle();
    assert.equal(stale.track.stopped, true, 'late permission/stream results must be released after closing');
    assert.equal(p.get('cameraVideo').srcObject, null);
    assert.equal(p.get('cameraOverlay').classList.contains('active'), false);
  }
  {
    const p = page();
    p.scope.openCamera();
    p.scope.closeCameraOverlay();
    p.scope.openCamera();
    const fresh = fakeStream('user'), stale = fakeStream('user');
    p.requests[1].resolve(fresh);
    await settle();
    p.requests[0].resolve(stale);
    await settle();
    assert.equal(stale.track.stopped, true, 'an older request must not replace a reopened camera');
    assert.equal(fresh.track.stopped, false);
    assert.equal(p.get('cameraVideo').srcObject, fresh);
  }
  {
    const p = await opened();
    p.scope.switchCameraFacing();
    p.scope.switchCameraFacing();
    assert.equal(p.requests.length, 2, 'repeated taps must not race multiple camera requests');
    const rear = fakeStream('environment');
    p.requests[1].resolve(rear);
    await settle();
    assert.equal(p.get('cameraVideo').srcObject, rear);
    p.scope.closeCameraOverlay();
    assert.equal(rear.track.stopped, true);
  }
  {
    const p = await opened();
    p.scope.switchCameraFacing();
    p.requests[1].reject(Object.assign(new Error('No rear camera'), { name: 'NotFoundError' }));
    await settle();
    assert.equal(p.requests.length, 3, 'unavailable rear camera should restore the previous front camera');
    assert.equal(facing(p.requests[2]), 'user');
    const restored = fakeStream('user');
    p.requests[2].resolve(restored);
    await settle();
    assert.equal(p.scope.cameraFacing, 'user');
    assert.equal(p.get('cameraVideo').srcObject, restored);
    assert.ok(p.messages.some(args => /切换|恢复|后置/.test(args[0])), 'failed switching must explain the result');
    assert.equal(p.get('cameraInput').clickCalls, 0, 'switch failure must not unexpectedly open the system camera');
  }
  {
    const p = await opened('environment');
    assert.equal(p.get('cameraVideo').style.transform, 'none', 'honour actual track facing when the preferred camera is unavailable');
    assert.equal(p.get('cameraFacingStatus').textContent, '后置摄像头');
    assert.ok(p.messages.some(args => /后置/.test(args[0])), 'the actual fallback direction must be explained');
    p.scope.closeCameraOverlay();
    p.scope.openCamera();
    assert.equal(facing(p.requests[1]), 'user', 'a new selfie session starts with front preference again');
  }
  {
    const p = page();
    p.scope.openCamera();
    p.scope.closeCameraOverlay();
    p.requests[0].reject(Object.assign(new Error('Permission denied'), { name: 'NotAllowedError' }));
    await settle();
    assert.equal(p.get('cameraInput').clickCalls, 0, 'a cancelled request must not open a system camera on later failure');
    assert.equal(p.get('cameraOverlay').classList.contains('active'), false);
  }
  {
    const p = await opened();
    p.scope.switchCameraFacing();
    p.scope.closeCameraOverlay();
    p.requests[1].reject(Object.assign(new Error('No rear camera'), { name: 'NotFoundError' }));
    await settle();
    assert.equal(p.requests.length, 2, 'closing during a failed switch cancels automatic stream restoration');
    assert.equal(p.get('cameraInput').clickCalls, 0);
    assert.equal(p.get('cameraOverlay').classList.contains('active'), false);
  }
  {
    const p = await opened();
    p.scope.switchCameraFacing();
    p.requests[1].reject(Object.assign(new Error('No rear camera'), { name: 'NotFoundError' }));
    await settle();
    p.requests[2].reject(Object.assign(new Error('Front unavailable'), { name: 'NotReadableError' }));
    await settle();
    assert.equal(p.scope.cameraOpening, false);
    assert.equal(p.get('cameraOverlay').classList.contains('active'), false, 'restore failure must not trap the user in a black preview');
    assert.equal(p.get('cameraInput').clickCalls, 1);
    assert.equal(p.get('cameraInput').getAttribute('capture'), 'user');
    assert.equal(p.get('cameraHint').style.display, 'block');
    assert.ok(p.get('cameraHint').innerHTML.includes('打开系统相机'));
  }
  {
    const p = await opened();
    p.scope.capturePhoto();
    assert.equal(p.encodings.length, 1, 'normal capture encodes once');
    assert.deepEqual(p.encodings[0], { type: 'image/jpeg', quality: 0.95, width: 1280, height: 720 });
    assert.equal(p.dataEncodings.length, 0, 'normal capture must not synchronously produce another base64 image');
    assert.equal(p.scope.capturedBlob.type, 'image/jpeg');
    assert.equal(p.get('cameraPreviewImg').src, p.objectUrls[0].url);
    p.scope.usePhoto();
    assert.equal(p.selectedFiles[0].name, 'camera_capture.jpg');
    assert.equal(p.selectedFiles[0].type, 'image/jpeg');
    assert.deepEqual(p.revokedUrls, [p.objectUrls[0].url], 'closing after selection releases the camera preview URL');
  }
  {
    const p = await opened();
    p.get('captureCanvas').toBlob = callback => callback(new Blob(['png'], { type: 'image/png' }));
    p.scope.capturePhoto();
    p.scope.usePhoto();
    assert.equal(p.selectedFiles[0].name, 'camera_capture.png', 'a browser PNG fallback must keep its actual format');
    assert.equal(p.selectedFiles[0].type, 'image/png');
  }
  {
    const p = await opened();
    let finish;
    p.get('captureCanvas').toBlob = callback => { finish = callback; };
    p.scope.capturePhoto();
    assert.equal(p.scope.cameraCapturePending, true);
    assert.equal(p.get('cameraShutter').disabled, true);
    assert.equal(p.get('cameraPreviewImg').style.display, 'none', 'show a preview only after JPEG encoding completes');
    p.scope.closeCameraOverlay();
    finish(new Blob(['stale'], { type: 'image/jpeg' }));
    assert.equal(p.scope.capturedBlob, null);
    assert.equal(p.scope.cameraCapturePending, false);
    assert.equal(p.objectUrls.length, 0, 'late JPEG callbacks after close must not allocate a preview or restore a photo');
  }
  {
    const p = await opened();
    const callbacks = [];
    p.get('captureCanvas').toBlob = callback => callbacks.push(callback);
    p.scope.capturePhoto();
    p.scope.retakePhoto();
    p.scope.capturePhoto();
    const fresh = new Blob(['fresh'], { type: 'image/jpeg' });
    callbacks[1](fresh);
    callbacks[0](new Blob(['stale'], { type: 'image/jpeg' }));
    assert.equal(p.scope.capturedBlob, fresh, 'a previous encoding must not replace a newer retake');
    assert.equal(p.objectUrls.length, 1);
    p.scope.retakePhoto();
    assert.deepEqual(p.revokedUrls, [p.objectUrls[0].url]);
  }
  {
    const p = await opened();
    p.get('captureCanvas').toBlob = callback => callback(null);
    p.scope.capturePhoto();
    assert.deepEqual(p.dataEncodings, [{ type: 'image/jpeg', quality: 0.95 }]);
    assert.equal(p.scope.capturedBlob.type, 'image/jpeg');
    p.scope.usePhoto();
    assert.equal(p.selectedFiles[0].name, 'camera_capture.jpg');
  }
  {
    const p = page();
    p.scope.location.protocol = 'http:';
    p.scope.openCamera();
    assert.equal(p.requests.length, 0, 'insecure non-local pages should use system capture rather than getUserMedia');
    assert.equal(p.get('cameraInput').clickCalls, 1);
    assert.equal(p.get('cameraInput').getAttribute('capture'), 'user');
  }
  console.log('mobile camera: front/rear controls, mirroring, streams, one JPEG encoding, MIME, local preview release, stale capture callbacks and fallback passed');
}

main().catch(error => { console.error(error); process.exitCode = 1; });
