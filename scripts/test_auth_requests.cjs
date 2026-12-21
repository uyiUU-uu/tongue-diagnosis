// Run the real login page against mocked edge/API responses. No real accounts are created.
const assert = require('node:assert/strict');
const { context, loginScript, tick } = require('./test_login_redirects.cjs');
const VERIFY = '访问验证已失效或连接异常，请重新打开页面后再试';

function response(path, status = 200, body = { code: 0, data: {} }, extra = {}) {
  return {
    ok: status >= 200 && status < 300, status, redirected: false,
    url: 'https://tongue.example.com' + path,
    headers: new Headers({ 'content-type': 'application/json; charset=utf-8' }),
    text: async () => typeof body === 'string' ? body : JSON.stringify(body),
    ...extra,
  };
}

function page(mode = 'register', handler = path => response(path), policyOptions = {}) {
  const test = context({ pathname: '/login', search: '?next=%2Fmobile%3Fmember_id%3D2', hash: '#form' });
  const calls = [], policyCalls = [], timers = new Map();
  let timerId = 0;
  test.scope.setTimeout = (callback, delay) => {
    const id = ++timerId;
    if (delay === 20000) timers.set(id, callback); else callback();
    return id;
  };
  test.scope.clearTimeout = id => timers.delete(id);
  test.scope.fetch = (path, options) => {
    if (path === '/api/v1/auth/registration-policy') {
      policyCalls.push({ path, options });
      return policyOptions.handler ? policyOptions.handler(path, options) : response(path, 200, { code: 0, data: { invite_required: !!policyOptions.inviteRequired } });
    }
    calls.push({ path, options }); return handler(path, options);
  };
  test.run(loginScript);
  const ready = mode === 'register' ? test.getElementById('switchLink').listeners.click() : null;
  for (const [id, value] of Object.entries({ u: 'friend_1', p: ' PassWord123 ', ru: ' friend_1 ', rp: ' PassWord123 ', rp2: ' PassWord123 ' })) {
    test.getElementById(id).value = value;
  }
  return Object.assign(test, {
    calls, policyCalls, timers, ready,
    submit: async () => {
      if (ready) await ready;
      return test.getElementById(mode === 'register' ? 'registerForm' : 'loginForm').listeners.submit({ preventDefault() {} });
    },
    expire() {
      assert.equal(timers.size, 1, 'a single timeout must cover the complete request');
      [...timers.values()][0]();
    },
  });
}

function restored(test) {
  assert.equal(test.getElementById('btn').disabled, false);
  assert.equal(test.getElementById('rbtn').disabled, false);
  assert.equal(test.getElementById('rbtn').textContent, '注 册');
  assert.equal(test.timers.size, 0, 'finished requests must release the deadline timer');
}

async function main() {
  for (const makeResponse of [
    path => response(path, 200, '<!doctype html><title>Access login</title>', { headers: new Headers({ 'content-type': 'text/html' }) }),
    path => response(path, 200, '{broken JSON'),
    path => response(path, 200, '{}', { redirected: true, url: 'https://team.cloudflareaccess.com/cdn-cgi/access/login' }),
    path => response(path, 200, '{}', { url: 'https://team.cloudflareaccess.com/cdn-cgi/access/login' }),
    path => response(path, 200, '{}', { url: 'https://tongue.example.com/cdn-cgi/access/login' }),
  ]) {
    const test = page('register', makeResponse);
    await test.submit();
    assert.equal(test.getElementById('err').textContent, VERIFY);
    assert.equal(test.getElementById('reverifyBtn').style.display, 'block');
    assert.equal(test.calls.length, 1, 'verification failures must never retry POST automatically');
    test.getElementById('reverifyBtn').listeners.click();
    assert.deepEqual(test.reloads, ['/login?next=%2Fmobile%3Fmember_id%3D2#form']);
    restored(test);
  }

  // Safari's low-level SyntaxError must be replaced by an actionable message.
  const syntax = page('register');
  syntax.scope.JSON = { stringify: JSON.stringify, parse() { throw new SyntaxError('The string did not match the expected pattern'); } };
  await syntax.submit();
  assert.equal(syntax.getElementById('err').textContent, VERIFY);
  restored(syntax);

  for (const [mode, status, body, expected] of [
    ['login', 401, { detail: '用户名或密码错误' }, '用户名或密码错误'],
    ['register', 409, { detail: '用户名已被占用' }, '用户名已被占用'],
    ['register', 429, { code: 429, message: '请求过于频繁，请稍后再试' }, '请求过于频繁'],
    ['register', 422, { detail: [{ loc: ['body', 'username'], type: 'missing', msg: 'Field required' }, { loc: ['body', 'password'], type: 'string_too_short', msg: 'String should have at least 8 characters' }] }, '用户名：请填写此项'],
    ['register', 422, { detail: '密码需至少包含一个字母和一个数字' }, '密码需至少'],
  ]) {
    const test = page(mode, path => response(path, status, body));
    await test.submit();
    assert.ok(test.getElementById('err').textContent.includes(expected));
    assert.ok(!test.getElementById('err').textContent.includes('[object Object]'));
    assert.equal(test.getElementById('reverifyBtn').style.display, 'none');
    restored(test);
  }

  const offline = page('register', async () => { throw new TypeError('The string did not match the expected pattern'); });
  await offline.submit();
  assert.equal(offline.getElementById('err').textContent, '网络连接异常，请检查网络后重试。');
  assert.equal(offline.getElementById('reverifyBtn').style.display, 'none');
  restored(offline);

  for (const abortSupported of [true, false]) {
    for (const slowBody of [false, true]) {
      const timed = page('register', path => slowBody
        ? response(path, 200, null, { text: () => new Promise(() => {}) })
        : new Promise(() => {}));
      if (!abortSupported) timed.scope.AbortController = undefined;
      const pending = timed.submit();
      await tick();
      timed.expire();
      await pending;
      assert.ok(timed.getElementById('err').textContent.includes('结果可能已成功，请先尝试登录'));
      assert.equal(timed.calls.length, 1);
      assert.equal(timed.calls[0].options.signal?.aborted, abortSupported ? true : undefined);
      assert.equal(timed.getElementById('reverifyBtn').style.display, 'none');
      restored(timed);
    }
  }

  const loginTimeout = page('login', () => new Promise(() => {}));
  const waitingLogin = loginTimeout.submit();
  loginTimeout.expire();
  await waitingLogin;
  assert.ok(loginTimeout.getElementById('err').textContent.includes('登录等待超时'));
  restored(loginTimeout);

  let finish;
  const duplicate = page('register', path => new Promise(resolve => { finish = () => resolve(response(path)); }));
  const first = duplicate.submit();
  await duplicate.submit();
  duplicate.getElementById('switchLink').listeners.click();
  assert.equal(duplicate.calls.length, 1);
  assert.equal(duplicate.getElementById('registerForm').style.display, 'block', 'mode must not change mid-request');
  finish();
  await first;
  assert.equal(duplicate.getElementById('loginForm').style.display, 'block');
  assert.equal(duplicate.getElementById('registerForm').style.display, 'none');
  assert.equal(duplicate.getElementById('u').value, 'friend_1');
  assert.equal(duplicate.getElementById('ok').textContent, '注册成功，请登录');
  assert.deepEqual(duplicate.redirects, []);
  const options = duplicate.calls[0].options;
  assert.equal(options.credentials, 'same-origin');
  assert.equal(options.method, 'POST');
  assert.equal(JSON.parse(options.body).password, ' PassWord123 ', 'password whitespace must remain unchanged');
  assert.equal(JSON.parse(options.body).confirm_password, ' PassWord123 ');
  restored(duplicate);

  const invalid = page('register');
  invalid.getElementById('ru').value = '中文昵称';
  await invalid.submit();
  assert.equal(invalid.calls.length, 0, 'existing username validation must remain in place');

  for (const [password, accepted] of [
    ['A1' + 'a'.repeat(70), true],
    ['A1' + 'a'.repeat(71), false],
    ['A12' + '中'.repeat(23), true],
    ['A1' + '中'.repeat(24), false],
    ['A123' + '😀'.repeat(17), true],
    ['A1' + '😀'.repeat(18), false],
  ]) {
    const boundary = page('register');
    boundary.getElementById('rp').value = password;
    boundary.getElementById('rp2').value = password;
    await boundary.submit();
    assert.equal(boundary.calls.length, accepted ? 1 : 0, `registration UTF-8 boundary: ${Buffer.byteLength(password)} bytes`);
    if (accepted) {
      assert.equal(JSON.parse(boundary.calls[0].options.body).password, password, 'valid passwords must be sent without truncation');
      assert.equal(JSON.parse(boundary.calls[0].options.body).confirm_password, password);
    } else {
      assert.ok(boundary.getElementById('err').textContent.includes('72 字节'));
      assert.equal(boundary.getElementById('rp').value, password, 'oversized input must remain intact so the user can edit it');
      assert.equal(boundary.getElementById('rp2').value, password);
    }
    restored(boundary);
  }

  const invited = page('register', path => response(path), { inviteRequired: true });
  await invited.ready;
  assert.equal(invited.getElementById('inviteField').style.display, 'block');
  assert.equal(invited.getElementById('ri').required, true);
  assert.equal(invited.policyCalls[0].options.method, 'GET');
  assert.equal(invited.policyCalls[0].options.body, undefined);
  await invited.submit();
  assert.equal(invited.calls.length, 0, 'an empty required invitation must not be submitted');
  assert.ok(invited.getElementById('err').textContent.includes('请填写邀请码'));
  invited.getElementById('ri').value = '  invited-secret-code  ';
  await invited.submit();
  assert.equal(JSON.parse(invited.calls[0].options.body).invite_code, 'invited-secret-code');
  assert.equal(invited.getElementById('ok').textContent, '注册成功，请登录');
  assert.equal(invited.getElementById('ri').value, '', 'successful registration must clear the invite input');
  assert.equal(invited.getElementById('rp').value, '');
  restored(invited);

  let acceptsInvitation = false;
  const wrongInvite = page('register', path => acceptsInvitation
    ? response(path)
    : response(path, 403, { detail: '邀请码无效，请向邀请人获取正确的邀请码' }), { inviteRequired: true });
  await wrongInvite.ready;
  wrongInvite.getElementById('ri').value = 'wrong-code';
  await wrongInvite.submit();
  assert.ok(wrongInvite.getElementById('err').textContent.includes('邀请码无效'));
  assert.ok(!wrongInvite.getElementById('err').textContent.includes('密码错误'));
  assert.equal(wrongInvite.getElementById('registerForm').style.display, 'block');
  restored(wrongInvite);
  acceptsInvitation = true;
  wrongInvite.getElementById('ri').value = 'correct-code';
  await wrongInvite.submit();
  assert.equal(wrongInvite.calls.length, 2, 'the user can retry a corrected invitation explicitly');
  assert.equal(wrongInvite.getElementById('ok').textContent, '注册成功，请登录');

  const openRegistration = page('register');
  await openRegistration.ready;
  assert.equal(openRegistration.getElementById('inviteField').style.display, 'none');
  assert.equal(openRegistration.getElementById('ri').required, false);
  openRegistration.getElementById('ri').value = 'must-not-send';
  await openRegistration.submit();
  assert.equal('invite_code' in JSON.parse(openRegistration.calls[0].options.body), false);
  const ordinaryLogin = page('login', path => response(path, 200, { code: 0, data: { token: 'login.token', username: 'friend_1' } }), { inviteRequired: true });
  ordinaryLogin.getElementById('ri').value = 'must-not-send';
  await ordinaryLogin.submit();
  assert.equal(ordinaryLogin.policyCalls.length, 0, 'existing account login does not require registration policy');
  assert.equal('invite_code' in JSON.parse(ordinaryLogin.calls[0].options.body), false);

  let policyAvailable = false;
  const failedPolicy = page('register', path => response(path), { handler: async path => {
    if (!policyAvailable) throw new TypeError('offline');
    return response(path, 200, { code: 0, data: { invite_required: true } });
  } });
  await failedPolicy.ready;
  await failedPolicy.submit();
  assert.equal(failedPolicy.calls.length, 0, 'failed policy loading must not assume open registration');
  restored(failedPolicy);
  policyAvailable = true;
  await failedPolicy.submit();
  assert.equal(failedPolicy.getElementById('inviteField').style.display, 'block');
  assert.equal(failedPolicy.calls.length, 0);
  assert.ok(failedPolicy.getElementById('err').textContent.includes('请填写邀请码'));
  failedPolicy.getElementById('ri').value = 'retry-code';
  await failedPolicy.submit();
  assert.equal(failedPolicy.getElementById('ok').textContent, '注册成功，请登录');

  for (const policyResponse of [
    path => response(path, 200, { code: 0, data: {} }),
    path => response(path, 200, '<html>not policy</html>', { headers: new Headers({ 'content-type': 'text/html' }) }),
  ]) {
    const unconfirmed = page('register', path => response(path), { handler: policyResponse });
    await unconfirmed.submit();
    assert.equal(unconfirmed.calls.length, 0, 'unconfirmed policy must block registration');
    assert.notEqual(unconfirmed.getElementById('err').textContent, '');
    restored(unconfirmed);
  }

  let finishPolicy;
  const slowPolicy = page('register', path => response(path), { handler: path => new Promise(resolve => {
    finishPolicy = () => resolve(response(path, 200, { code: 0, data: { invite_required: true } }));
  }) });
  slowPolicy.getElementById('switchLink').listeners.click();
  assert.equal(slowPolicy.policyCalls.length, 1);
  assert.equal(slowPolicy.getElementById('registerForm').style.display, 'block');
  finishPolicy();
  await slowPolicy.ready;
  assert.equal(slowPolicy.getElementById('inviteField').style.display, 'block');
  restored(slowPolicy);

  const timedPolicy = page('register', path => response(path), { handler: () => new Promise(() => {}) });
  timedPolicy.expire();
  await timedPolicy.ready;
  assert.equal(timedPolicy.calls.length, 0);
  assert.ok(timedPolicy.getElementById('err').textContent.includes('注册设置加载超时'));
  restored(timedPolicy);
  console.log('auth requests: edge/JSON/API failures, deadlines, duplicate submits, UTF-8 password boundaries, invitation policy, closed failure and registration recovery passed');
}

main().catch(error => { console.error(error); process.exitCode = 1; });
