/* Mobile navigation stores page position only; member/report ownership stays in the app. */
(function () {
  'use strict';
  var tabs = ['chat', 'home', 'diagnose', 'history', 'knowledge', 'profile'];
  function valid(tab) { return tabs.indexOf(tab) >= 0; }
  window.tongueInstallMobileNavigation = function (bridge) {
    var started = false, touch = null, scrollTimer = null;
    var key = 'tongueMobileNavigation';
    function state(tab, y) {
      var result = Object.assign({}, window.history.state || {});
      result[key] = { tab: tab, scrollY: Math.max(0, Number(y) || 0) };
      return result;
    }
    function hashTab() {
      var hash = new URLSearchParams((window.location.hash || '').replace(/^#/, ''));
      var tab = hash.get('tab');
      return valid(tab) ? tab : null;
    }
    function url(tab) {
      return window.location.pathname + (window.location.search || '') + '#tab=' + tab;
    }
    function record(tab, options) {
      if (!started || !valid(tab) || options && options.fromHistory) return;
      var current = window.history.state && window.history.state[key];
      if (current && current.tab === tab) {
        window.history.replaceState(state(tab, 0), '', url(tab));
      } else {
        if (current) window.history.replaceState(state(current.tab, window.scrollY), '', window.location.href);
        window.history.pushState(state(tab, 0), '', url(tab));
      }
    }
    function init() {
      if (started) return;
      started = true;
      if ('scrollRestoration' in window.history) window.history.scrollRestoration = 'manual';
      var query = new URLSearchParams(window.location.search || '');
      var requested = query.get('tab');
      var linkedReport = query.has('chat_history_id') || query.has('chat_member_id');
      var saved = window.history.state && window.history.state[key];
      var tab = linkedReport ? 'home' : (valid(requested) ? requested : hashTab() || (saved && valid(saved.tab) ? saved.tab : 'home'));
      var y = !linkedReport && saved && saved.tab === tab ? saved.scrollY : 0;
      var hint = query.get('capture_hint');
      query.delete('tab'); query.delete('capture_hint');
      var initialUrl = window.location.pathname + (query.toString() ? '?' + query.toString() : '') + '#tab=' + tab;
      window.history.replaceState(state(tab, y), '', initialUrl);
      bridge.showTab(tab, { fromHistory: true, scrollY: y });
      if (tab === 'diagnose' && (hint === 'camera' || hint === 'album')) {
        var host = document.getElementById('uploadZone');
        if (host) {
          var note = document.createElement('p'); note.id = 'captureGuideHint';
          note.className = 'capture-guide-hint'; note.setAttribute('role', 'status');
          note.textContent = hint === 'camera' ? '请点击“拍照检测”打开相机；如相机不可用，可选择相册中的照片。' : '请点击“相册选择”，选取清晰、完整的舌照。';
          host.parentNode.insertBefore(note, host);
        }
      }
    }
    function zoomed() { return window.visualViewport && Number(window.visualViewport.scale) > 1.01; }
    function overlayOpen() {
      if (document.querySelector('.camera-overlay.active,.modal-overlay.active,.detail-modal.active,.kb-editor-overlay.active')) return true;
      var consent = document.getElementById('consentOverlay');
      return !!(consent && consent.style.display !== 'none' && !consent.hidden);
    }
    function excluded(target) {
      if (!target) return true;
      if (target.nodeType !== 1) target = target.parentElement;
      if (!target) return true;
      if (target.closest && target.closest('input,textarea,select,button,a,label,[contenteditable],img,video,canvas,.upload-zone,.tab-bar,.camera-overlay,.modal-overlay,.detail-modal,.kb-editor-overlay,.consent-overlay,.trend-chart,.fp-grid,.source-card,.member-quick,[data-no-swipe]')) return true;
      for (var node = target; node && node !== document.body; node = node.parentElement) {
        if (node.scrollWidth > node.clientWidth + 4 && window.getComputedStyle && /auto|scroll/.test(window.getComputedStyle(node).overflowX)) return true;
      }
      return false;
    }
    document.addEventListener('touchstart', function (event) {
      touch = null;
      if (event.touches.length !== 1 || zoomed() || overlayOpen() || excluded(event.target)) return;
      var point = event.touches[0];
      // Leave edge gestures to the browser's back/forward navigation.
      if (point.clientX < 24 || point.clientX > window.innerWidth - 24) return;
      touch = { id: point.identifier, x: point.clientX, y: point.clientY, time: Date.now(), tab: bridge.getTab() };
    }, { passive: true });
    document.addEventListener('touchmove', function (event) {
      if (event.touches.length !== 1 || zoomed()) touch = null;
    }, { passive: true });
    document.addEventListener('touchcancel', function () { touch = null; }, { passive: true });
    document.addEventListener('touchend', function (event) {
      var start = touch; touch = null;
      if (!start || event.touches.length || event.changedTouches.length !== 1 || zoomed() || overlayOpen() || excluded(event.target)) return;
      var point = event.changedTouches[0];
      if (point.identifier !== start.id || bridge.getTab() !== start.tab) return;
      var dx = point.clientX - start.x, dy = point.clientY - start.y;
      if (Math.abs(dx) <= 80 || Math.abs(dy) >= 50 || Date.now() - start.time >= 500) return;
      var next = tabs.indexOf(start.tab) + (dx < 0 ? 1 : -1);
      if (next >= 0 && next < tabs.length) bridge.showTab(tabs[next]);
    }, { passive: true });
    window.addEventListener('popstate', function (event) {
      touch = null;
      var saved = event.state && event.state[key];
      var tab = saved && valid(saved.tab) ? saved.tab : hashTab() || 'home';
      bridge.showTab(tab, { fromHistory: true, scrollY: saved && saved.scrollY || 0 });
    });
    window.addEventListener('scroll', function () {
      if (scrollTimer) window.clearTimeout(scrollTimer);
      scrollTimer = window.setTimeout(function () {
        scrollTimer = null;
        var current = window.history.state && window.history.state[key];
        if (started && current && current.tab === bridge.getTab()) {
          window.history.replaceState(state(current.tab, window.scrollY), '', window.location.href);
        }
      }, 100);
    }, { passive: true });
    window.addEventListener('pagehide', function () { touch = null; if (bridge.releaseCamera) bridge.releaseCamera(); });
    var controller = { record: record, init: init };
    window.tongueMobileNavigation = controller;
    if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init);
    else init();
    return controller;
  };
})();
