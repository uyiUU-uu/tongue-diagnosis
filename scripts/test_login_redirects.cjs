// Execute the real auth and login scripts without a browser or external account.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const root = path.resolve(__dirname, '..');
const read = file => fs.readFileSync(path.join(root, file), 'utf8');
const authScript = read('web/auth.js');
const loginScript = [...read('web/login.html').matchAll(/<script(?:\s[^>]*)?>([\s\S]*?)<\/script>/g)]
  .map(match => match[1]).join('\n');
const tick = () => new Promise(resolve => setImmediate(resolve));

function context({ pathname = '/mobile', search = '', hash = '', token = '' } = {}) {
  const elements = new Map(), redirects = [], reloads = [], values = new Map([['tongue_token', token]]);
  const getElementById = id => {
    if (!elements.has(id)) elements.set(id, {
      value: '', style: {}, listeners: {}, disabled: false, textContent: '',
      addEventListener(name, callback) { this.listeners[name] = callback; }, focus() {},
    });
    return elements.get(id);
  };
  const scope = {
    location: {
      pathname, search, hash, origin: 'https://tongue.example.com', replace: url => redirects.push(url),
      reload: () => reloads.push(pathname + search + hash),
    },
    localStorage: {
      getItem: key => values.get(key) || '', setItem: (key, value) => values.set(key, value),
      removeItem: key => values.delete(key),
    },
    document: {
      getElementById, readyState: 'complete', documentElement: {}, querySelectorAll: () => [],
    },
    Headers, URL, URLSearchParams, AbortController, encodeURIComponent, console,
    setTimeout: (callback, delay) => { if (!delay || delay < 1000) callback(); return 1; }, clearTimeout() {},
    fetch: async url => ({
      ok: true, status: 200, url: 'https://tongue.example.com' + url, redirected: false,
      headers: new Headers({ 'content-type': 'application/json' }),
      text: async () => JSON.stringify({ code: 0, data: url === '/api/v1/auth/registration-policy' ? { invite_required: false } : { token: 'new.token', username: 'friend' } }),
      json: async () => ({ code: 0, data: url === '/api/v1/auth/registration-policy' ? { invite_required: false } : { token: 'new.token', username: 'friend' } }),
    }),
    XMLHttpRequest: class { open() {} send() {} },
    WebSocket: class {},
    MutationObserver: class { observe() {} },
  };
  scope.window = scope;
  vm.createContext(scope);
  return { scope, redirects, reloads, values, getElementById, run: code => vm.runInContext(code, scope) };
}

async function main() {
  const guarded = context({ search: '?member_id=2', hash: '#history' });
  guarded.run(authScript);
  const expected = '/mobile?member_id=2#history';
  assert.equal(guarded.redirects[0], '/login?next=' + encodeURIComponent(expected));

  // Both an already-authenticated visitor and a successful login return to the mobile page.
  const search = '?next=' + encodeURIComponent(expected);
  const loggedIn = context({ pathname: '/login', search, token: 'existing.token' });
  loggedIn.run(loginScript);
  assert.deepEqual(loggedIn.redirects, [expected]);
  const login = context({ pathname: '/login', search });
  login.run(loginScript);
  login.getElementById('u').value = 'friend'; login.getElementById('p').value = 'password123';
  await login.getElementById('loginForm').listeners.submit({ preventDefault() {} });
  assert.deepEqual(login.redirects, [expected]);
  assert.equal(login.values.get('tongue_token'), 'new.token');

  for (const next of [
    'https://outside.example/mobile', '//outside.example/mobile', '/\\outside.example',
    '/%5c%5coutside.example', '/%2f%2foutside.example', '/login', '/login/',
    '/%6cogin?next=/mobile', '/profile/../login', '/mobile\n', '/%0amobile', '/%zz',
  ]) {
    const unsafe = context({ pathname: '/login', search: '?next=' + encodeURIComponent(next), token: 'existing.token' });
    unsafe.run(loginScript);
    assert.deepEqual(unsafe.redirects, ['/'], `unsafe next must fall back to home: ${JSON.stringify(next)}`);
  }
  const defaultLogin = context({ pathname: '/login', token: 'existing.token' });
  defaultLogin.run(loginScript);
  assert.deepEqual(defaultLogin.redirects, ['/']);

  const expired = context({ token: 'expired.token' });
  expired.scope.fetch = async () => ({ status: 401 });
  expired.run(authScript);
  await expired.scope.fetch('/api/v1/members');
  assert.deepEqual(expired.redirects, ['/login?next=%2Fmobile']);
  assert.equal(expired.values.get('tongue_token'), undefined);

  const wrongPassword = context({ token: 'valid.token' });
  wrongPassword.scope.fetch = async () => ({ status: 401 });
  wrongPassword.run(authScript);
  await wrongPassword.scope.fetch('/api/v1/auth/change-password');
  assert.deepEqual(wrongPassword.redirects, []);
  assert.equal(wrongPassword.values.get('tongue_token'), 'valid.token');

  // Execute each real account logout callback, including its network-error branch.
  for (const file of ['web/static/js/app.js', 'web/desktop.html']) {
    const source = read(file);
    const logout = source.match(/function accountLogout\(\) \{[\s\S]*?\n\}/)?.[0];
    assert.ok(logout, `missing accountLogout in ${file}`);
    for (const fails of [false, true]) {
      const account = context({ token: 'valid.token' });
      if (fails) account.scope.fetch = async () => { throw new Error('offline'); };
      account.run(authScript);
      account.run(logout);
      account.run('accountLogout()');
      await tick();
      assert.deepEqual(account.redirects, ['/login?next=%2Fmobile']);
      assert.equal(account.values.get('tongue_token'), undefined);
    }
    const changePassword = source.match(/function changeAccountPassword\(\) \{[\s\S]*?\n\}/)?.[0];
    const passwordLength = source.match(/function passwordUtf8Length\(value\) \{[\s\S]*?\n\}/)?.[0];
    assert.ok(changePassword, `missing changeAccountPassword in ${file}`);
    assert.ok(passwordLength, `missing passwordUtf8Length in ${file}`);
    const changed = context({ token: 'valid.token' });
    changed.scope.accountPwdSaving = false;
    changed.scope.showToast = () => {};
    changed.getElementById('acctCurPwd').value = 'oldPassword123';
    changed.getElementById('acctNewPwd').value = 'newPassword123';
    changed.getElementById('acctConfirmPwd').value = 'newPassword123';
    changed.run(authScript);
    changed.run(passwordLength);
    changed.run(changePassword);
    changed.run('changeAccountPassword()');
    await tick();
    assert.deepEqual(changed.redirects, ['/login?next=%2Fmobile']);
    assert.equal(changed.values.get('tongue_token'), undefined);
  }
  console.log('login redirects: mobile login, expired sessions, logout and unsafe next rejection passed');
}

if (require.main === module) main().catch(error => { console.error(error); process.exitCode = 1; });
module.exports = { context, loginScript, tick };
