/* 舌望家康 — 前端鉴权脚本（所有业务页面在 <head> 引入）
 *
 * 功能：
 * 1. 无 token 时跳转 /login
 * 2. 包装 window.fetch：同源 /api/、/uploads/ 请求自动携带 Authorization 头
 * 3. <img src="/uploads/..."> 自动追加 ?token=（<img> 无法带请求头）
 * 4. 包装 WebSocket：/api/v1/chat/ws 连接自动追加 ?token=
 * 5. 提供 window.tongueLogout() 退出登录
 */
(function () {
  'use strict';

  var TOKEN_KEY = 'tongue_token';

  function getToken() { return localStorage.getItem(TOKEN_KEY) || ''; }

  // 登录页自身不做守卫
  if (location.pathname === '/login') return;

  // 让登录、重新认证和主动退出都保留当前页面（例如手机端 /mobile）。
  // 登录页会再次校验 next，仅允许站内路径。
  window.tongueLoginUrl = function () {
    var next = location.pathname + (location.search || '') + (location.hash || '');
    return '/login?next=' + encodeURIComponent(next);
  };

  if (!getToken()) {
    location.replace(window.tongueLoginUrl());
    return;
  }

  // ---- 1. fetch 自动携带 Authorization ----
  // change-password 的 401 表示"当前密码错误"，不是 token 失效，不应强制退出
  var _AUTH_401_EXCLUDE = ['/api/v1/auth/change-password'];
  function isExcluded401(url) {
    for (var i = 0; i < _AUTH_401_EXCLUDE.length; i++) {
      if (url.indexOf(_AUTH_401_EXCLUDE[i]) !== -1) return true;
    }
    return false;
  }
  var _fetch = window.fetch.bind(window);
  window.fetch = function (input, init) {
    var url = typeof input === 'string' ? input : (input && input.url) || '';
    if (url.charAt(0) === '/' && url.indexOf('//') !== 0) {
      init = init || {};
      var headers = new Headers(init.headers || (typeof input !== 'string' && input ? input.headers : undefined) || {});
      if (!headers.has('Authorization')) headers.set('Authorization', 'Bearer ' + getToken());
      init.headers = headers;
      // 401 统一跳登录（排除 change-password：其 401 是"当前密码错误"而非 token 失效）
      return _fetch(input, init).then(function (resp) {
        if (resp.status === 401 && !isExcluded401(url)) {
          localStorage.removeItem(TOKEN_KEY);
          location.replace(window.tongueLoginUrl());
        }
        return resp;
      });
    }
    return _fetch(input, init);
  };

  // ---- 1b. XMLHttpRequest 自动携带 Authorization（老页面用 XHR 调 analyze）----
  var _open = XMLHttpRequest.prototype.open;
  var _send = XMLHttpRequest.prototype.send;
  XMLHttpRequest.prototype.open = function (method, url) {
    this.__tongueUrl = (typeof url === 'string') ? url : '';
    return _open.apply(this, arguments);
  };
  XMLHttpRequest.prototype.send = function () {
    var url = this.__tongueUrl || '';
    var isApi = url.indexOf('/api/') !== -1 && url.indexOf('://') === -1 ? true
              : url.indexOf(location.origin + '/api/') === 0;
    if (isApi) {
      try { this.setRequestHeader('Authorization', 'Bearer ' + getToken()); } catch (e) {}
      this.addEventListener('load', function () {
        // 排除 change-password：其 401 是"当前密码错误"而非 token 失效
        if (this.status === 401 && !isExcluded401(url)) {
          localStorage.removeItem(TOKEN_KEY);
          location.replace(window.tongueLoginUrl());
        }
      });
    }
    return _send.apply(this, arguments);
  };

  // ---- 2. /uploads/ 图片 URL 追加 token ----
  function appendToken(url) {
    if (!url || url.indexOf('/uploads/') !== 0) return url;
    if (url.indexOf('token=') !== -1) return url;
    return url + (url.indexOf('?') === -1 ? '?' : '&') + 'token=' + encodeURIComponent(getToken());
  }
  window.tongueImgUrl = appendToken;

  function patchImg(img) {
    var src = img.getAttribute('src');
    var patched = appendToken(src);
    if (patched !== src) img.setAttribute('src', patched);
  }
  function scanImgs(root) {
    var imgs = (root || document).querySelectorAll('img[src^="/uploads/"]');
    for (var i = 0; i < imgs.length; i++) patchImg(imgs[i]);
  }
  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', function () { scanImgs(document); });
  } else {
    scanImgs(document);
  }
  new MutationObserver(function (mutations) {
    mutations.forEach(function (m) {
      if (m.type === 'attributes') { patchImg(m.target); return; }
      m.addedNodes.forEach(function (node) {
        if (node.nodeType !== 1) return;
        if (node.tagName === 'IMG') patchImg(node);
        else scanImgs(node);
      });
    });
  }).observe(document.documentElement, { childList: true, subtree: true, attributes: true, attributeFilter: ['src'] });

  // ---- 3. WebSocket 自动追加 token ----
  var _WS = window.WebSocket;
  window.WebSocket = function (url, protocols) {
    if (typeof url === 'string' && url.indexOf('/api/v1/chat/ws') !== -1 && url.indexOf('token=') === -1) {
      url += (url.indexOf('?') === -1 ? '?' : '&') + 'token=' + encodeURIComponent(getToken());
    }
    return protocols ? new _WS(url, protocols) : new _WS(url);
  };
  window.WebSocket.prototype = _WS.prototype;
  window.WebSocket.CONNECTING = _WS.CONNECTING;
  window.WebSocket.OPEN = _WS.OPEN;
  window.WebSocket.CLOSING = _WS.CLOSING;
  window.WebSocket.CLOSED = _WS.CLOSED;

  // ---- 4. 退出登录 ----
  window.tongueLogout = function () {
    localStorage.removeItem(TOKEN_KEY);
    localStorage.removeItem('tongue_username');
    location.replace(window.tongueLoginUrl());
  };

  // ---- 5. 获取当前用户角色（从 JWT payload 解析）----
  // 用于前端预先判断权限（如知识库上传需要 admin/curator），
  // 避免用户填写完内容后才收到 403。
  // 注意：这只是 UI 预判，后端仍做权威校验。
  window.tongueGetRole = function () {
    var token = getToken();
    if (!token) return 'user';
    try {
      var parts = token.split('.');
      if (parts.length !== 3) return 'user';
      var payload = JSON.parse(atob(parts[1].replace(/-/g, '+').replace(/_/g, '/')));
      return payload.role || 'user';
    } catch (e) {
      return 'user';
    }
  };

  // ---- 6. 检查知识库写权限（admin / curator）----
  window.tongueCanEditKnowledge = function () {
    var role = window.tongueGetRole();
    return role === 'admin' || role === 'curator';
  };
})();
