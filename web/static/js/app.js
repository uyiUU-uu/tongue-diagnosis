// ============================================================
//  全局状态
// ============================================================
let selectedFile = null;
let currentMemberId = 0;
let memberVersion = 0;
let loadedProfileMemberId = 0;
let profileLoading = false;
let profileLoadSequence = 0;
let profileSaving = false;
let activeAnalyzeXhr = null;
let analysisSequence = 0;
let memberListVersion = 0;
 // 0 = 尚未选择成员，禁止静默归到默认档案
let editRequestVersion = 0;
let selectedGender = '';
let selectedGenderModal = '';
let avatarColors = ['#c0392b','#c29a5b','#6b8e6b','#c08a2e','#9c8c7b','#5e7f9a'];

// 颜色映射
var COLOR_MAP = { 'red':{'color':'#c0392b','label':'淡红'}, 'white':{'color':'#d8c8ae','label':'淡白'}, 'crimson':{'color':'#8e2b1e','label':'深红'} };
var COATED_MAP = { 'white':{'color':'#ece5d8','label':'白苔'}, 'yellow':{'color':'#c9a24b','label':'黄苔'}, 'nocoated':{'color':'#9c8c7b','label':'无苔'} };
var CRACK_MAP = { 'normal':{'color':'#6b8e6b','label':'无裂纹'}, 'crack':{'color':'#bc3b2a','label':'有裂纹'} };
var INDENT_MAP = { 'normal':{'color':'#6b8e6b','label':'无齿痕'}, 'indentation':{'color':'#c29a5b','label':'有齿痕'} };

// ============================================================
//  Tab 切换
// ============================================================
function switchTab(name, navigationOptions) {
  var pageMap = { 'chat':'page-chat', 'home':'page-home', 'diagnose':'page-diagnose', 'history':'page-history', 'knowledge':'page-knowledge', 'profile':'page-profile' };
  if (!pageMap[name]) return false;
  var cameraOverlayNode = document.getElementById('cameraOverlay');
  // A tab/back transition must release both active and still-opening camera requests.
  if (typeof closeCameraOverlay === 'function' &&
      ((typeof cameraOpening !== 'undefined' && cameraOpening) ||
       (typeof cameraStream !== 'undefined' && cameraStream) ||
       (cameraOverlayNode && cameraOverlayNode.classList.contains('active')))) closeCameraOverlay();
  ['detailModal', 'modalOverlay', 'kbEditorOverlay'].forEach(function(id) {
    var overlay = document.getElementById(id);
    if (overlay) overlay.classList.remove('active');
  });
  if (window.tongueMobileNavigation) window.tongueMobileNavigation.record(name, navigationOptions);
  document.querySelectorAll('.page').forEach(function(p) { p.classList.remove('active'); });
  document.querySelectorAll('.tab-item').forEach(function(t) { t.classList.remove('active'); });

  document.getElementById(pageMap[name]).classList.add('active');

  var tabIdx = { 'chat':0, 'home':1, 'diagnose':2, 'history':3, 'knowledge':4, 'profile':5 };
  document.querySelectorAll('.tab-item')[tabIdx[name]].classList.add('active');

  // 页面加载时刷新数据
  if (name === 'home') { loadHomeRecent(); setTimeout(function(){ loadMemberQuick(); loadHomeSummary(); }, 200); }
  if (name === 'history') { loadTrend(); loadHistory(); }
  if (name === 'knowledge') kbLoadDocs();
  if (name === 'profile') { loadProfileInfo(); loadStats(); loadFingerprint(); loadMemberList(); loadAccountInfo(); }
  if (name === 'chat') { initChat(); }

  window.scrollTo(0, navigationOptions && Number(navigationOptions.scrollY) > 0 ? Number(navigationOptions.scrollY) : 0);
  return true;
}

// ============================================================
//  手势滑动切换页面
// ============================================================
if (window.tongueInstallMobileNavigation) window.tongueInstallMobileNavigation({
  showTab: switchTab,
  getTab: function() {
    var active = document.querySelector('.page.active');
    return active ? active.id.replace('page-', '') : 'home';
  },
  releaseCamera: function() { if (typeof closeCameraOverlay === 'function') closeCameraOverlay(); }
});

function showFamilySection() {
  setTimeout(function() {
    document.getElementById('memberList').scrollIntoView({ behavior:'smooth' });
  }, 100);
}

// ============================================================
//  成员管理
// ============================================================
function loadMembersInto(selectId) {
  var listVersion = ++memberListVersion;
  return fetch('/api/v1/members').then(function(r) { return r.json(); }).then(function(resp) {
    if (listVersion !== memberListVersion || resp.code !== 0 || !resp.data) return;
    var sel = document.getElementById(selectId);
    if (!sel) return;
    sel.innerHTML = '';
    var ph = document.createElement('option');
    ph.value = ''; ph.textContent = '请选择成员'; ph.disabled = true;
    sel.appendChild(ph);
    resp.data.forEach(function(m) {
      var opt = document.createElement('option'); opt.value = m.id;
      opt.textContent = m.name + (m.record_count ? ' (' + m.record_count + ')' : ''); sel.appendChild(opt);
    });
    var saved = String(currentMemberId || sessionStorage.getItem('currentMemberId') || '');
    var valid = resp.data.some(function(m) { return String(m.id) === saved; });
    var next = valid ? Number(saved) : 0;
    sel.value = next || '';
    changeMember(next);
    syncMemberSelects();
    if (window.tongueReportChat) window.tongueReportChat.deepLink(reportChatBridge());
  }).catch(function() { showToast('成员列表加载失败，请重试', true); });
}

function resetProfileForm() {
  profileLoadSequence += 1;
  loadedProfileMemberId = 0;
  profileLoading = false;
  profileSaving = false;
  ['nickname', 'age', 'healthFocus'].forEach(function(id) {
    var input = document.getElementById(id);
    if (input) { input.value = ''; input.disabled = true; }
  });
  selectedGender = '';
  document.querySelectorAll('#page-profile .gender-option').forEach(function(el) { el.classList.remove('selected'); });
  var btn = document.getElementById('btnSave');
  if (btn) { btn.disabled = true; btn.textContent = '保存档案'; }
}

function changeMember(id) {
  id = Number(id) || 0;
  if (id === currentMemberId) { syncMemberSelects(); return; }
  currentMemberId = id;
  memberVersion += 1;
  sessionStorage.setItem('currentMemberId', id);
  lastDiagnosis = null;
  if (window.tongueReportChat) window.tongueReportChat.reset('auto');
  ['historyList', 'homeRecentList', 'alertList'].forEach(function(name) {
    var list = document.getElementById(name); if (list) list.textContent = '';
  });
  ['trendCard', 'fingerprintCard', 'healthGaugeSection', 'alertCard', 'analysisDuration'].forEach(function(name) {
    var card = document.getElementById(name); if (card) card.style.display = 'none';
  });
  ['statCount', 'statLast', 'statConstitution'].forEach(function(name) {
    var value = document.getElementById(name); if (value) value.textContent = name === 'statCount' ? '0' : '-';
  });
  resetProfileForm();
  resetUpload();
  if (activeAnalyzeXhr) { activeAnalyzeXhr.abort(); activeAnalyzeXhr = null; }
  var loading = document.getElementById('loadingBar');
  if (loading) loading.classList.remove('active');
  var analyzeButton = document.getElementById('btnAnalyze');
  if (analyzeButton) analyzeButton.disabled = !selectedFile;
  var resultsEl = document.getElementById('results');
  if (resultsEl) resultsEl.classList.remove('active');
  var content = document.getElementById('resultsContent');
  var empty = document.getElementById('resultsEmpty');
  if (content) content.style.display = 'none';
  if (empty) empty.style.display = 'block';
  ['detailModal', 'modalOverlay'].forEach(function(name) {
    var modal = document.getElementById(name);
    if (modal) modal.classList.remove('active');
  });
  syncMemberSelects();
  // A new socket gives the next member an independent conversation and ignores
  // any tokens still arriving from the previous member's request.
  if (chatWs) {
    var previous = chatWs;
    chatWs = null;
    previous.onmessage = null; previous.onclose = null; previous.onopen = null; previous.onerror = null;
    previous.close();
  }
  currentBotMsg = null;
  var messages = document.getElementById('chatMessages');
  if (messages) messages.textContent = '';
  refreshCurrentMemberPage();
}

function refreshCurrentMemberPage() {
  var active = document.querySelector('.page.active');
  var page = active ? active.id : 'page-home';
  if (page === 'page-profile') { loadProfileInfo(); loadStats(); loadFingerprint(); loadMemberList(); loadAccountInfo(); }
  if (page === 'page-history') { loadTrend(); loadHistory(); }
  if (page === 'page-home') { loadMemberQuick(); loadHomeSummary(); loadHomeRecent(); }
  if (page === 'page-chat') initChat();
  loadAlerts();
}

function onMemberChange() { changeMember(document.getElementById('memberSelect').value); }

function onMemberChangeHistory() { changeMember(document.getElementById('memberSelectHistory').value); }

function onMemberChangeProfile() { changeMember(document.getElementById('memberSelectProfile').value); }

function syncMemberSelects() {
  var main = document.getElementById('memberSelect');
  ['memberSelectHistory', 'memberSelectProfile'].forEach(function(id) {
    var sel = document.getElementById(id); if (!sel || !main) return;
    sel.innerHTML = '';
    Array.from(main.options).forEach(function(opt) {
      var clone = document.createElement('option'); clone.value = opt.value; clone.textContent = opt.textContent; clone.disabled = opt.disabled; sel.appendChild(clone);
    });
    sel.value = currentMemberId || '';
  });
  if (main) main.value = currentMemberId || '';
}

function loadMemberList() {
  fetch('/api/v1/members')
    .then(r => r.json())
    .then(resp => {
      if (resp.code !== 0 || !resp.data) return;
      var list = document.getElementById('memberList');
      list.innerHTML = '';
      if (resp.data.length === 0) {
        list.innerHTML = '<div style="text-align:center;padding:16px;color:var(--text-light);font-size:13px">还没有家庭成员</div>';
        return;
      }
      resp.data.forEach(function(m, idx) {
        var color = avatarColors[idx % avatarColors.length];
        var initial = (m.name || '?').charAt(0);
        var meta = [];
        if (m.age) meta.push(m.age + '岁');
        if (m.gender) meta.push(m.gender);
        if (m.health_focus) meta.push(m.health_focus);

        var actions = '<button class="btn-sm" onclick="editMember(' + m.id + ')">编辑</button>';
        if (m.id !== 1) actions += '<button class="btn-sm danger" onclick="deleteMember(' + m.id + ')">删除</button>';

        list.insertAdjacentHTML('beforeend',
          '<div class="member-card">' +
            '<div class="member-avatar" style="background:' + color + '">' + escapeHtml(initial) + '</div>' +
            '<div style="flex:1">' +
              '<div class="member-name">' + escapeHtml(m.name) + '</div>' +
              '<div class="member-meta">' + escapeHtml((meta.join(' · ') || '暂无信息')) + ' · 舌诊 ' + (m.record_count||0) + ' 次</div>' +
            '</div>' +
            '<div class="member-actions">' + actions + '</div>' +
          '</div>'
        );
      });
    });
}

function openAddModal() {
  editRequestVersion += 1;
  document.getElementById('modalTitle').textContent = '添加家庭成员';
  document.getElementById('editMemberId').value = '';
  document.getElementById('inputName').value = '';
  document.getElementById('inputAge').value = '';
  document.getElementById('inputFocus').value = '';
  selectedGenderModal = '';
  document.querySelectorAll('#modalOverlay .gender-option').forEach(function(e) { e.classList.remove('selected'); });
  document.getElementById('modalOverlay').classList.add('active');
}

function editMember(id) {
  var editVersion = ++editRequestVersion;
  var requestedVersion = memberVersion;

  fetch('/api/v1/profile?member_id=' + id)
    .then(r => r.json())
    .then(resp => {
      if (editVersion !== editRequestVersion || requestedVersion !== memberVersion) return;
      if (resp.code !== 0 || !resp.data) return;
      var m = resp.data;
      document.getElementById('modalTitle').textContent = '编辑成员';
      document.getElementById('editMemberId').value = id;
      document.getElementById('inputName').value = m.nickname || m.name || '';
      document.getElementById('inputAge').value = m.age || '';
      document.getElementById('inputFocus').value = m.health_focus || '';
      selectedGenderModal = m.gender || '';
      document.querySelectorAll('#modalOverlay .gender-option').forEach(function(e) {
        e.classList.toggle('selected', e.dataset.val === selectedGenderModal);
      });
      document.getElementById('modalOverlay').classList.add('active');
    });
}

function closeModal() { editRequestVersion += 1; document.getElementById('modalOverlay').classList.remove('active'); }

function selectGenderModal(el) {
  document.querySelectorAll('#modalOverlay .gender-option').forEach(function(e) { e.classList.remove('selected'); });
  el.classList.add('selected');
  selectedGenderModal = el.dataset.val;
}

function saveMember() {
  var name = document.getElementById('inputName').value.trim();
  if (!name) { showToast('请输入姓名', true); return; }
  var data = { name:name, nickname:name, age:parseInt(document.getElementById('inputAge').value)||null, gender:selectedGenderModal, health_focus:document.getElementById('inputFocus').value.trim() };
  var editId = document.getElementById('editMemberId').value;
  var url = editId ? '/api/v1/members/'+editId : '/api/v1/members';
  var method = editId ? 'PUT' : 'POST';
  fetch(url, { method:method, headers:{'Content-Type':'application/json'}, body:JSON.stringify(data) })
    .then(r => r.json())
    .then(resp => {
      if (resp.code === 0) { closeModal(); showToast(editId?'已更新':'已添加'); loadMemberList(); loadAllMemberSelects(); }
      else showToast(resp.message||'失败', true);
    });
}

function deleteMember(id) {
  if (!confirm('确定移除该成员？历史记录会保留原有归属。')) return;
  fetch('/api/v1/members/'+id, { method:'DELETE' })
    .then(r => r.json())
    .then(resp => { if (resp.code===0) { showToast('已删除'); loadMemberList(); loadAllMemberSelects(); } else showToast(resp.message||'失败',true); });
}

function loadAllMemberSelects() { return loadMembersInto('memberSelect'); }

// Upload and camera bindings are shared by the page handlers below.
var uploadZone = document.getElementById('uploadZone');
var cameraInput = document.getElementById('cameraInput');
var galleryInput = document.getElementById('galleryInput');
var previewImg = document.getElementById('previewImg');
var uploadPlaceholder = document.getElementById('uploadPlaceholder');
var uploadActions = document.getElementById('uploadActions');
var btnReselect = document.getElementById('btnReselect');
var btnAnalyze = document.getElementById('btnAnalyze');
var loadingBar = document.getElementById('loadingBar');
var loadingText = document.getElementById('loadingText');
var errorBox = document.getElementById('errorBox');
var results = document.getElementById('results');
var cameraHint = document.getElementById('cameraHint');
var cameraCheckTimer = null;
var cameraStream = null;
var cameraFacing = 'user';
var cameraOpening = false;
var cameraRequestId = 0;
var capturedBlob = null;
var cameraCaptureId = 0;
var cameraCapturePending = false;
var cameraPreviewUrl = '';
var selectedPreviewUrl = '';
var cameraOverlay = document.getElementById('cameraOverlay');
var cameraVideo = document.getElementById('cameraVideo');
var captureCanvas = document.getElementById('captureCanvas');
var cameraPreviewImg = document.getElementById('cameraPreviewImg');
var guideOverlay = document.getElementById('guideOverlay');
var cameraControls = document.getElementById('cameraControls');
var previewActions = document.getElementById('previewActions');
cameraInput.addEventListener('change', function() {
  if (cameraCheckTimer) { clearTimeout(cameraCheckTimer); cameraCheckTimer = null; }
  if (cameraInput.files && cameraInput.files.length) { cameraHint.style.display = 'none'; handleFile(cameraInput.files[0]); }
});
galleryInput.addEventListener('change', function() {
  if (galleryInput.files && galleryInput.files.length) handleFile(galleryInput.files[0]);
});

function openCamera() {
  if (cameraOpening || cameraStream) return;
  cameraHint.style.display = 'none';
  capturedBlob = null;
  cameraFacing = 'user';

  // 检测是否为安全上下文（HTTPS 或 localhost）
  var isSecure = (location.protocol === 'https:') || (location.hostname === 'localhost') || (location.hostname === '127.0.0.1');

  if (!isSecure) {
    // HTTP 环境下 getUserMedia 不可用，直接回退到 input capture
    fallbackToInputCapture();
    return;
  }

  // HTTPS 或 localhost 环境下，尝试 getUserMedia
  if (navigator.mediaDevices && navigator.mediaDevices.getUserMedia) {
    openCameraWithGuide();
  } else {
    // 浏览器不支持 getUserMedia，回退到 input capture
    fallbackToInputCapture();
  }
}

function stopCameraStream(stream) {
  if (stream) stream.getTracks().forEach(function(track) { track.stop(); });
}

function updateCameraControls() {
  var isFront = cameraFacing === 'user';
  var switchButton = document.getElementById('cameraSwitch');
  var shutterButton = document.getElementById('cameraShutter');
  document.getElementById('cameraSwitchLabel').textContent = isFront ? '切换后置' : '切换前置';
  switchButton.setAttribute('aria-label', isFront ? '切换后置摄像头' : '切换前置摄像头');
  switchButton.disabled = cameraOpening || cameraCapturePending;
  shutterButton.disabled = cameraOpening || cameraCapturePending;
  document.getElementById('cameraFacingStatus').textContent =
    cameraCapturePending ? '正在准备照片...' : (cameraOpening ? '正在打开' : '') + (isFront ? '前置摄像头' : '后置摄像头');
  // 后置拍摄保持正常方向；自拍预览与照片保持一致。
  cameraVideo.style.transform = isFront ? 'scaleX(-1)' : 'none';
}

function openCameraWithGuide(previousFacing) {
  if (cameraOpening) return;
  cameraOpening = true;
  var requestId = ++cameraRequestId;
  var requestedFacing = cameraFacing;
  stopCameraStream(cameraStream);
  cameraStream = null;
  cameraVideo.srcObject = null;
  cameraVideo.style.display = 'block';
  cameraPreviewImg.style.display = 'none';
  guideOverlay.style.display = 'flex';
  cameraControls.style.display = 'grid';
  previewActions.style.display = 'none';
  cameraOverlay.classList.add('active');
  updateCameraControls();
  var constraints = {
    video: {
      facingMode: previousFacing ? { exact: requestedFacing } : { ideal: requestedFacing },
      width: { ideal: 1280 },
      height: { ideal: 720 }
    },
    audio: false
  };

  return navigator.mediaDevices.getUserMedia(constraints).then(function(stream) {
    // 关闭后到达的权限/媒体响应不能重新打开相机或留下运行中的轨道。
    if (requestId !== cameraRequestId) { stopCameraStream(stream); return; }
    var track = stream.getVideoTracks()[0];
    var actualFacing = track && track.getSettings ? track.getSettings().facingMode : '';
    cameraFacing = (actualFacing === 'user' || actualFacing === 'environment') ? actualFacing : requestedFacing;
    cameraStream = stream;
    cameraVideo.srcObject = stream;
    cameraOpening = false;
    updateCameraControls();
    if (cameraVideo.play) {
      var playing = cameraVideo.play();
      if (playing && playing.catch) playing.catch(function() {});
    }
    if (actualFacing && actualFacing !== requestedFacing) {
      showToast('设备未提供所选摄像头，已使用' + (cameraFacing === 'user' ? '前置' : '后置') + '摄像头', true);
    }
    // 延迟计算 mask，等 DOM 布局完成
    setTimeout(updateGuideMask, 50);
  }).catch(function(err) {
    if (requestId !== cameraRequestId) return;
    cameraOpening = false;
    console.warn('getUserMedia 失败:', err.name, err.message);
    if (previousFacing) {
      cameraFacing = previousFacing;
      showToast('未能切换摄像头，正在恢复原摄像头', true);
      return openCameraWithGuide();
    }
    // 回退到 input capture
    closeCameraOverlay();
    fallbackToInputCapture();
  });
}

// 回退到 input capture（系统相机）
function fallbackToInputCapture() {
  cameraHint.innerHTML = '无法启动实时摄像头，可使用系统相机拍摄，或从相册选择照片。<br>' +
    '系统相机会优先请求前置；若仍显示后置，请使用系统相机的翻转按钮，或先自拍再从相册上传。' +
    '<button type="button" onclick="openSystemCamera()">打开系统相机（前置优先）</button>';
  cameraHint.style.display = 'block';
  openSystemCamera();
}

function openSystemCamera() {
  if (cameraCheckTimer) { clearTimeout(cameraCheckTimer); cameraCheckTimer = null; }
  cameraInput.setAttribute('capture', 'user');
  cameraInput.value = '';
  cameraInput.click();
}

// 更新全屏遮罩中舌头镂空的路径坐标（与轮廓线对齐）
function updateGuideMask() {
  var shape = document.querySelector('.guide-shape');
  var maskSvg = document.getElementById('guideMask');
  var pathEl = document.getElementById('tonguePath');
  if (!shape || !maskSvg || !pathEl) return;
  
  var shapeRect = shape.getBoundingClientRect();
  var overlay = document.getElementById('guideOverlay');
  var overlayRect = overlay.getBoundingClientRect();
  
  // 转换到 overlay 坐标系
  var sx = shapeRect.left - overlayRect.left;
  var sy = shapeRect.top - overlayRect.top;
  var sw = shapeRect.width;
  var sh = shapeRect.height;
  
  // SVG viewBox 是 0 0 200 280，将路径坐标映射到实际像素
  var scaleX = sw / 200;
  var scaleY = sh / 280;
  
  // 舌头形状路径（200x280 viewBox 中的坐标）
  var pts = [
    [100, 4], [152, 4], [188, 56], [188, 140], [188, 212], [142, 260],
    [100, 274], [58, 260], [12, 212], [12, 140], [12, 56], [48, 4], [100, 4]
  ];
  
  var d = 'M' + (sx + pts[0][0]*scaleX) + ' ' + (sy + pts[0][1]*scaleY);
  d += ' C ' + (sx + pts[1][0]*scaleX) + ' ' + (sy + pts[1][1]*scaleY) + ', ';
  d += (sx + pts[2][0]*scaleX) + ' ' + (sy + pts[2][1]*scaleY) + ', ';
  d += (sx + pts[3][0]*scaleX) + ' ' + (sy + pts[3][1]*scaleY);
  d += ' C ' + (sx + pts[4][0]*scaleX) + ' ' + (sy + pts[4][1]*scaleY) + ', ';
  d += (sx + pts[5][0]*scaleX) + ' ' + (sy + pts[5][1]*scaleY) + ', ';
  d += (sx + pts[6][0]*scaleX) + ' ' + (sy + pts[6][1]*scaleY);
  d += ' C ' + (sx + pts[7][0]*scaleX) + ' ' + (sy + pts[7][1]*scaleY) + ', ';
  d += (sx + pts[8][0]*scaleX) + ' ' + (sy + pts[8][1]*scaleY) + ', ';
  d += (sx + pts[9][0]*scaleX) + ' ' + (sy + pts[9][1]*scaleY);
  d += ' C ' + (sx + pts[10][0]*scaleX) + ' ' + (sy + pts[10][1]*scaleY) + ', ';
  d += (sx + pts[11][0]*scaleX) + ' ' + (sy + pts[11][1]*scaleY) + ', ';
  d += (sx + pts[12][0]*scaleX) + ' ' + (sy + pts[12][1]*scaleY);
  d += ' Z';
  
  pathEl.setAttribute('d', d);
  // 设置 maskSvg 的 viewBox 为 overlay 实际尺寸
  maskSvg.setAttribute('viewBox', '0 0 ' + overlayRect.width + ' ' + overlayRect.height);
}

function releaseCameraPreview() {
  if (cameraPreviewUrl) URL.revokeObjectURL(cameraPreviewUrl);
  cameraPreviewUrl = '';
  cameraPreviewImg.removeAttribute('src');
}

function releaseSelectedPreview() {
  if (selectedPreviewUrl) URL.revokeObjectURL(selectedPreviewUrl);
  selectedPreviewUrl = '';
}

// 保留摄像头原分辨率，以高质量 JPEG 编码一次，预览直接复用同一个 Blob。
function capturePhoto() {
  if (!cameraStream || cameraOpening || cameraCapturePending) return;
  var vw = cameraVideo.videoWidth;
  var vh = cameraVideo.videoHeight;
  if (!vw || !vh) { showToast('摄像头画面尚未就绪，请稍候', true); return; }
  captureCanvas.width = vw;
  captureCanvas.height = vh;
  var ctx = captureCanvas.getContext('2d');
  // 镜像翻转（与预览一致）
  ctx.save();
  if (cameraFacing === 'user') {
    ctx.scale(-1, 1);
    ctx.drawImage(cameraVideo, -vw, 0, vw, vh);
  } else {
    ctx.drawImage(cameraVideo, 0, 0, vw, vh);
  }
  ctx.restore();

  var requestId = cameraRequestId;
  var captureId = ++cameraCaptureId;
  cameraCapturePending = true;
  capturedBlob = null;
  releaseCameraPreview();
  updateCameraControls();
  function currentCapture() {
    return requestId === cameraRequestId && captureId === cameraCaptureId;
  }
  function failedCapture() {
    if (!currentCapture()) return;
    cameraCapturePending = false;
    capturedBlob = null;
    updateCameraControls();
    showToast('截图生成失败，请重新拍摄', true);
  }
  function completeCapture(blob) {
    if (!currentCapture()) return;
    if (!blob || !blob.size || !/^image\/(jpeg|png)$/.test(blob.type)) { failedCapture(); return; }
    capturedBlob = blob;
    function showPreview(src, ownedUrl) {
      if (!currentCapture()) { if (ownedUrl) URL.revokeObjectURL(ownedUrl); return; }
      cameraPreviewUrl = ownedUrl || '';
      cameraPreviewImg.src = src;
      cameraPreviewImg.style.display = 'block';
      cameraVideo.style.display = 'none';
      guideOverlay.style.display = 'none';
      cameraControls.style.display = 'none';
      previewActions.style.display = 'flex';
      cameraCapturePending = false;
      updateCameraControls();
    }
    if (typeof URL !== 'undefined' && URL.createObjectURL && URL.revokeObjectURL) {
      try {
        var url = URL.createObjectURL(blob);
        showPreview(url, url);
        return;
      } catch (_) { }
    }
    var reader = new FileReader();
    reader.onload = function(event) { showPreview(event.target.result, ''); };
    reader.onerror = failedCapture;
    reader.readAsDataURL(blob);
  }
  function fallbackCapture() {
    if (!currentCapture()) return;
    try {
      var dataUrl = captureCanvas.toDataURL('image/jpeg', 0.95);
      var encoded = /^data:(image\/(?:jpeg|png));base64,(.+)$/.exec(dataUrl);
      if (!encoded) { failedCapture(); return; }
      var bin = atob(encoded[2]);
      var arr = new Uint8Array(bin.length);
      for (var i = 0; i < bin.length; i++) arr[i] = bin.charCodeAt(i);
      completeCapture(new Blob([arr], { type: encoded[1] }));
    } catch (_) { failedCapture(); }
  }
  try {
    if (captureCanvas.toBlob) {
      captureCanvas.toBlob(function(blob) { if (blob) completeCapture(blob); else fallbackCapture(); }, 'image/jpeg', 0.95);
    } else { fallbackCapture(); }
  } catch (_) { fallbackCapture(); }
}

// 重新拍摄
function retakePhoto() {
  cameraCaptureId += 1;
  cameraCapturePending = false;
  releaseCameraPreview();
  cameraPreviewImg.style.display = 'none';
  cameraVideo.style.display = 'block';
  guideOverlay.style.display = 'flex';
  cameraControls.style.display = 'grid';
  previewActions.style.display = 'none';
  capturedBlob = null;
  updateCameraControls();
  setTimeout(updateGuideMask, 50);
}

// 使用拍摄的照片
function usePhoto() {
  if (cameraCapturePending || !capturedBlob || capturedBlob.size === 0) {
    showToast('图片正在生成中，请稍候再试', true);
    return;
  }
  var extension = capturedBlob.type === 'image/png' ? '.png' : capturedBlob.type === 'image/jpeg' ? '.jpg' : '';
  if (!extension) { showToast('图片格式不受支持，请重新拍摄', true); return; }
  var file = new File([capturedBlob], 'camera_capture' + extension, { type: capturedBlob.type });
  // 校验文件
  if (!file.type || !file.size) { showToast('图片数据异常，请重新拍摄', true); retakePhoto(); return; }
  closeCameraOverlay();
  handleFile(file);
}

// 关闭摄像头覆盖层
function closeCameraOverlay() {
  cameraRequestId += 1;
  cameraCaptureId += 1;
  cameraCapturePending = false;
  cameraOpening = false;
  cameraOverlay.classList.remove('active');
  if (cameraStream) {
    cameraStream.getTracks().forEach(function(t) { t.stop(); });
    cameraStream = null;
  }
  cameraVideo.srcObject = null;
  capturedBlob = null;
  releaseCameraPreview();
  cameraPreviewImg.style.display = 'none';
}

// 切换前后摄像头
function switchCameraFacing() {
  if (cameraOpening || cameraCapturePending || !cameraStream) return;
  var previousFacing = cameraFacing;
  cameraFacing = (cameraFacing === 'environment') ? 'user' : 'environment';
  return openCameraWithGuide(previousFacing);
}

// 从相册选择图片
function openGallery() {
  cameraHint.style.display = 'none';
  galleryInput.value = '';
  galleryInput.click();
}

// 重新选择图片（重置上传区域）
function resetUpload() {
  if (typeof getConsentRecovery === 'function') getConsentRecovery().invalidate();
  analysisSequence += 1;
  if (activeAnalyzeXhr) { activeAnalyzeXhr.abort(); activeAnalyzeXhr = null; }
  loadingBar.classList.remove('active');
  var duration = document.getElementById('analysisDuration');
  if (duration) duration.style.display = 'none';
  window.tongueClearResultState();
  var cancelButton = document.getElementById('btnCancelAnalysis');
  if (cancelButton) cancelButton.style.display = 'none';
  var steps = document.getElementById('loadingSteps');
  if (steps) steps.classList.remove('active');
  selectedFile = null;
  releaseSelectedPreview();
  previewImg.style.display = 'none';
  previewImg.src = '';
  uploadPlaceholder.style.display = 'block';
  uploadActions.style.display = 'flex';
  btnReselect.style.display = 'none';
  btnAnalyze.disabled = true;
  results.classList.remove('active');
  errorBox.style.display = 'none';
  cameraHint.style.display = 'none';
}

// 窗口大小变化时更新引导框遮罩
window.addEventListener('resize', function() {
  if (cameraOverlay.classList.contains('active') && guideOverlay.style.display !== 'none') {
    updateGuideMask();
  }
});

// 拖拽上传（桌面端支持）
uploadZone.addEventListener('dragover', function(e) { e.preventDefault(); uploadZone.classList.add('dragover'); });
uploadZone.addEventListener('dragleave', function(e) { uploadZone.classList.remove('dragover'); });
uploadZone.addEventListener('drop', function(e) { e.preventDefault(); uploadZone.classList.remove('dragover'); if (e.dataTransfer.files.length>0) handleFile(e.dataTransfer.files[0]); });

function handleFile(file) {
  if (typeof getConsentRecovery === 'function') getConsentRecovery().invalidate();
  if (!file.type.match(/image\/(jpeg|png|jpg)/)) { showError('仅支持 JPG / PNG 格式图片'); return; }
  if (file.size > 10*1024*1024) { showError('文件过大，最大 10MB'); return; }
  window.tongueClearResultState();
  analysisSequence += 1;
  if (activeAnalyzeXhr) { activeAnalyzeXhr.abort(); activeAnalyzeXhr = null; }
  loadingBar.classList.remove('active');
  var duration = document.getElementById('analysisDuration');
  if (duration) duration.style.display = 'none';
  selectedFile = file;
  errorBox.style.display = 'none';
  results.classList.remove('active');
  cameraHint.style.display = 'none';
  releaseSelectedPreview();
  previewImg.removeAttribute('src');
  btnAnalyze.disabled = true;
  var fileSequence = analysisSequence;
  function showPreview(src, ownedUrl) {
    if (fileSequence !== analysisSequence) { if (ownedUrl) URL.revokeObjectURL(ownedUrl); return; }
    selectedPreviewUrl = ownedUrl || '';
    previewImg.src = src;
    previewImg.style.display = 'block';
    uploadPlaceholder.style.display = 'none';
    uploadActions.style.display = 'none';
    btnReselect.style.display = 'block';
    btnAnalyze.disabled = false;
  }
  if (typeof URL !== 'undefined' && URL.createObjectURL && URL.revokeObjectURL) {
    try {
      var url = URL.createObjectURL(file);
      showPreview(url, url);
      return;
    } catch (_) { }
  }
  var reader = new FileReader();
  reader.onload = function(event) { showPreview(event.target.result, ''); };
  reader.onerror = function() {
    if (fileSequence !== analysisSequence) return;
    selectedFile = null;
    showError('图片预览失败，请重新选择照片');
  };
  reader.readAsDataURL(file);
}

function analyze(continuation) {
  if (!selectedFile) return;
  if (!currentMemberId) {
    showToast('请先在右上角选择成员，再进行诊断', true);
    var ms = document.getElementById('memberSelect');
    if (ms) { ms.style.outline = '2px solid #c0392b'; setTimeout(function(){ ms.style.outline = ''; }, 1800); }
    return;
  }
  if (typeof getConsentRecovery === 'function') getConsentRecovery().invalidate();
  var cancelButton = document.getElementById('btnCancelAnalysis');
  if (cancelButton) cancelButton.style.display = 'inline-block';
  var analysisStartedAt = Date.now();
  var duration = document.getElementById('analysisDuration');
  if (duration) { duration.textContent = ''; duration.style.display = 'none'; }
  btnAnalyze.disabled = true;
  loadingBar.classList.add('active');
  resetLoadingSteps();
  activateStep(1);
  loadingText.textContent = '正在上传图片...';
  errorBox.style.display = 'none';
  results.classList.remove('active');

  var analysisVersion = memberVersion;
  var analysisId = ++analysisSequence;
  var wantsGradcam = continuation && typeof continuation.generateGradcam === 'boolean' ? continuation.generateGradcam : document.getElementById('generateGradcam').checked;
  var consentRequest = { memberId: currentMemberId, memberVersion: analysisVersion, analysisId: analysisId, file: selectedFile,
    generateGradcam: !!wantsGradcam, afterConsent: !!(continuation && continuation.afterConsent) };
  var formData = new FormData();
  formData.append('file', selectedFile);
  formData.append('member_id', currentMemberId);
  formData.append('generate_gradcam', wantsGradcam ? 'true' : 'false');

  var xhr = new XMLHttpRequest();
  activeAnalyzeXhr = xhr;
  function currentAnalysis() {
    return analysisVersion === memberVersion && analysisId === analysisSequence;
  }
  function stopLoading(success) {
    activeAnalyzeXhr = null;
    if (cancelButton) cancelButton.style.display = 'none';
    loadingBar.classList.remove('active');
    btnAnalyze.disabled = !selectedFile;
    if (success) {
      finishLoadingSteps();
      loadingText.textContent = '分析完成！';
    } else {
      resetLoadingSteps();
      loadingText.textContent = '分析未完成';
    }
  }
  function fail(message) {
    if (!currentAnalysis()) return;
    stopLoading(false);
    showError(message);
  }
  xhr.upload.addEventListener('progress', function(e) { if (currentAnalysis() && e.lengthComputable) {
    var pct = Math.round(e.loaded/e.total*100);
    loadingText.textContent = '正在上传图片 ' + pct + '%';
  }});
  xhr.upload.addEventListener('load', function() {
    if (!currentAnalysis()) return;
    markStepDone(1);
    activateStep(2);
    loadingText.textContent = '图片已发送，等待服务器分析结果...';
  });
  xhr.addEventListener('load', function() {
    if (!currentAnalysis()) return;
    var response;
    try { response = JSON.parse(xhr.responseText); }
    catch (_) { fail('服务器响应异常 (HTTP ' + xhr.status + ')，请稍后再试'); return; }
    if (xhr.status === 200 && response && response.code === 0 && response.data) {
      stopLoading(true);
      showResults(response.data);
      showAnalysisDuration(xhr, Math.max(0, Date.now() - analysisStartedAt));
      return;
    }
    stopLoading(false);
    if (xhr.status === 403 && response && handleConsentError(response, consentRequest)) {
      showError(response.message || '需要先同意数据处理条款');
      return;
    }
    showError(response && (response.message || (typeof response.detail === 'string' ? response.detail : '')) ||
      '请求失败 (HTTP ' + xhr.status + ')');
  });
  xhr.addEventListener('error', function() {
    fail('网络连接中断，请检查网络后重试');
  });
  xhr.addEventListener('timeout', function() {
    fail('等待超过 2 分钟，请检查网络；可先在历史记录确认结果，再决定是否重试');
  });
  xhr.addEventListener('abort', function() {
    fail('已停止等待。服务器可能仍在处理，请先查看历史记录，避免重复提交。');
  });
  try {
    xhr.open('POST', '/api/v1/tongue/analyze');
    xhr.timeout = 120000;
    xhr.send(formData);
  } catch (_) { fail('未能发送分析请求，请检查网络后重试'); }
}

function cancelAnalysis() {
  if (typeof getConsentRecovery === 'function') getConsentRecovery().invalidate(); if (activeAnalyzeXhr) activeAnalyzeXhr.abort(); }

function showAnalysisDuration(xhr, elapsedMs) {
  var duration = document.getElementById('analysisDuration');
  if (!duration || !Number.isFinite(elapsedMs) || elapsedMs < 0) return;
  var message = '本次用时 ' + (elapsedMs / 1000).toFixed(1) + ' 秒';
  var header = xhr.getResponseHeader ? xhr.getResponseHeader('Server-Timing') || '' : '';
  var timing = /(?:^|,)\s*pipeline\s*;\s*dur=(\d+(?:\.\d+)?)(?=\s*(?:,|$))/i.exec(header);
  if (timing) {
    var serverMs = Number(timing[1]);
    if (Number.isFinite(serverMs) && serverMs <= elapsedMs + 50) {
      message += ' · 电脑处理 ' + (serverMs / 1000).toFixed(1) + ' 秒';
    }
  }
  duration.textContent = message;
  duration.style.display = 'block';
}

function showResults(data) {
  setFeature('Color', data.color); setFeature('Coated', data.coated); setFeature('Crack', data.crack); setFeature('Indent', data.indent);
  document.getElementById('suggestionBox').textContent = data.suggestion || '暂无诊断建议';
  var rejBox = document.getElementById('rejectedBox');
  if (data.rejected) { rejBox.style.display = 'block'; rejBox.textContent = data.suggestion || '诊断置信度过低'; } else { rejBox.style.display = 'none'; }
  var wl = document.getElementById('warningList'); wl.innerHTML = '';
  if (data.warnings && data.warnings.length > 0) { data.warnings.forEach(function(w) { var d = document.createElement('div'); d.className='warning-item'; d.textContent=w; wl.appendChild(d); }); }
  window.tongueRenderImages(data, previewImg.src);

  var hr = data.health_report;
  if (hr && !data.rejected) {
    document.getElementById('cbType').textContent = hr.constitution.type || '-';
    document.getElementById('cbDesc').textContent = hr.constitution.description || '-';
    renderAnalysisCards(hr);
    document.getElementById('dietAdvice').textContent = hr.diet_advice || '-';
    document.getElementById('lifestyleAdvice').textContent = hr.lifestyle_advice || '-';
    document.getElementById('reviewAdvice').textContent = hr.review_advice || '-';
  }

  results.classList.add('active');
  if (!data.rejected) loadAlerts();
  loadAllMemberSelects();
  window.tongueApplyResultState(data);
  window.tongueRenderPersistence(data, {
    memberId: currentMemberId,
    openHistory: function(historyId, memberId) {
      if (Number(currentMemberId) !== memberId) { showToast('请先选择这份记录所属的成员', true); return; }
      switchTab('history'); showDetail(historyId);
    }
  });
  updateChatContext(data);
}

function renderAnalysisCards(hr) {
  var grid = document.getElementById('analysisGrid'); grid.innerHTML = '';
  var cards = [ {icon:'<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 2C8 2 5 5 5 9c0 4 2 7 4 9 .5.5 1 1 2 1s1.5-.5 2-1c2-2 4-5 4-9 0-4-3-7-7-7z"/><path d="M9 13c.5 1 1.5 2 3 2s2.5-1 3-2"/></svg>',cls:'icon-bg-coral',data:hr.color_analysis,label:'舌色'}, {icon:'<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="3"/><circle cx="6" cy="6" r="2"/><circle cx="18" cy="6" r="2"/><circle cx="6" cy="18" r="2"/><circle cx="18" cy="18" r="2"/><path d="M8 7l2 3M16 7l-2 3M8 17l2-3M16 17l-2-3"/></svg>',cls:'icon-bg-sky',data:hr.coated_analysis,label:'苔色'}, {icon:'<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M2 12c2-3 4-6 6-6s4 6 6 6 4-6 6-6"/><path d="M2 18c2-3 4-6 6-6s4 6 6 6 4-6 6-6"/></svg>',cls:'icon-bg-amber',data:hr.crack_analysis,label:'裂纹'}, {icon:'<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 3c-3 0-6 2-6 6 0 4 2 9 4 9 1 0 1-1 2-3s1-3 2-3 1 1 2 3 1 3 2 3c2 0 4-5 4-9 0-4-3-6-6-6h-2z"/></svg>',cls:'icon-bg-lavender',data:hr.indent_analysis,label:'齿痕'} ];
  cards.forEach(function(c) {
    if (!c.data) return;
    var sev = ['normal', 'mild', 'moderate', 'severe'].indexOf(c.data.severity) >= 0 ? c.data.severity : 'unknown';
    var tagText = {'normal':'正常','mild':'轻度异常','moderate':'中度异常','severe':'需关注','unknown':'未知'}[sev] || sev;
    grid.insertAdjacentHTML('beforeend',
      '<div class="analysis-card '+sev+'">' +
        '<div class="ac-header"><span class="ac-icon-wrap '+c.cls+'">'+c.icon+'</span><span class="ac-title">'+c.label+' · '+escapeHtml((c.data.title||'-'))+'</span><span class="ac-tag '+sev+'">'+tagText+'</span></div>' +
        '<div class="ac-summary">'+escapeHtml((c.data.summary||''))+'</div>' +
        '<div class="ac-detail">'+escapeHtml((c.data.detail||''))+'</div>' +
      '</div>'
    );
  });
}

function setFeature(key, info) {
  if (!info) return;
  document.getElementById('r'+key).textContent = info.name;
  document.getElementById('c'+key).textContent = Math.round(info.confidence*100)+'%';
  var bar = document.getElementById('b'+key);
  bar.style.width = (info.confidence*100)+'%';
  bar.style.background = info.confidence >= 0.6 ? '#6b8e6b' : '#c08a2e';
}

function showError(msg) { errorBox.textContent = msg; errorBox.style.display = 'block'; }

// 健康提醒
function loadAlerts() {
  var requestedVersion = memberVersion;
  var requestedMember = currentMemberId;
  if (!requestedMember) { document.getElementById('alertCard').style.display = 'none'; return; }

  fetch('/api/v1/members/'+currentMemberId+'/alerts')
    .then(r => r.json())
    .then(resp => {
      if (requestedVersion !== memberVersion || requestedMember !== currentMemberId) return;
      if (window.tongueCurrentResultRejected) { document.getElementById('alertCard').style.display = 'none'; return; }
      var card = document.getElementById('alertCard');
      var list = document.getElementById('alertList'); list.innerHTML = '';
      if (resp.code === 0 && resp.data && resp.data.length > 0) {
        var iconMap = {'warning':'<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"/><line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/></svg>','severe':'<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><line x1="12" y1="8" x2="12" y2="12"/><line x1="12" y1="16" x2="12.01" y2="16"/></svg>','info':'<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><line x1="12" y1="16" x2="12" y2="12"/><line x1="12" y1="8" x2="12.01" y2="8"/></svg>'};
        resp.data.forEach(function(a) {
          list.insertAdjacentHTML('beforeend',
            '<div class="alert-box '+(a.level||'info')+'">' +
              '<div class="alert-icon">'+(iconMap[a.level]||'<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><line x1="12" y1="16" x2="12" y2="12"/><line x1="12" y1="8" x2="12.01" y2="8"/></svg>')+'</div>' +
              '<div><div class="alert-title">'+escapeHtml(a.title)+'</div><div class="alert-text">'+escapeHtml(a.message)+'</div></div>' +
            '</div>'
          );
        });
        card.style.display = 'block';
      } else { card.style.display = 'none'; }
    });
}

// ============================================================
//  首页最近舌诊
// ============================================================
function loadHomeRecent() {
  var requestedVersion = memberVersion;
  var requestedMember = currentMemberId;
  if (!requestedMember) { document.getElementById('homeRecentCard').style.display = 'none'; return; }

  fetch('/api/v1/history?limit=3&member_id=' + currentMemberId)
    .then(r => r.json())
    .then(resp => {
      if (requestedVersion !== memberVersion || requestedMember !== currentMemberId) return;
      var card = document.getElementById('homeRecentCard');
      var list = document.getElementById('homeRecentList');
      if (resp.code !== 0 || !resp.data || resp.data.length === 0) { card.style.display = 'none'; return; }
      card.style.display = 'block';
      list.innerHTML = '';
      resp.data.forEach(function(item) {
        var tags = [item.color_name, item.coated_name, item.crack_name, item.indent_name].filter(Boolean).join(' · ');
        list.insertAdjacentHTML('beforeend',
          '<div class="timeline-item">' +
            '<div class="timeline-node"></div>' +
            '<div class="timeline-content" onclick="switchTab(\'history\')">' +
              (item.image_url ? '<img class="timeline-thumb" src="'+escapeHtml(window.tongueImgUrl(item.image_url))+'" onerror="this.style.display=\'none\'" />' : '<div class="timeline-thumb"></div>') +
              '<div class="timeline-info"><div class="timeline-date">'+escapeHtml(item.created_at)+'</div><div class="timeline-tags">'+escapeHtml(tags)+'</div></div>' +
            '</div>' +
          '</div>'
        );
      });
    });
}

// ============================================================
//  历史趋势
// ============================================================
function loadTrend() {
  var requestedVersion = memberVersion;
  var requestedMember = currentMemberId;
  if (!requestedMember) { document.getElementById('trendCard').style.display = 'none'; return; }

  fetch('/api/v1/trend?limit=20&member_id='+currentMemberId)
    .then(r => r.json())
    .then(resp => {
      if (requestedVersion !== memberVersion || requestedMember !== currentMemberId) return;
      if (resp.code !== 0 || !resp.data || resp.data.length === 0) { document.getElementById('trendCard').style.display='none'; return; }
      document.getElementById('trendCard').style.display = 'block';
      renderTrend('trendColor', resp.data, 'color_raw', 'color_conf', COLOR_MAP);
      renderTrend('trendCoated', resp.data, 'coated_raw', 'coated_conf', COATED_MAP);
      renderTrend('trendCrack', resp.data, 'crack_raw', 'crack_conf', CRACK_MAP);
      renderTrend('trendIndent', resp.data, 'indent_raw', 'indent_conf', INDENT_MAP);
      renderEvolution();
    });
}

function renderTrend(containerId, data, rawKey, confKey, map) {
  var c = document.getElementById(containerId); c.innerHTML = '';
  data.forEach(function(item) {
    var raw = item[rawKey], conf = item[confKey]||0;
    var info = map[raw] || {color:'#ccc',label:raw};
    var date = item.created_at ? item.created_at.substring(5,10) : '';
    var height = Math.max(10, conf*48);
    c.insertAdjacentHTML('beforeend',
      '<div class="trend-bar-group">' +
        '<div class="trend-bar" style="height:'+height+'px;background:'+info.color+'" title="'+escapeHtml(info.label)+' '+Math.round(conf*100)+'%"></div>' +
        '<div class="trend-bar-value">'+Math.round(conf*100)+'%</div>' +
        '<div class="trend-bar-date">'+escapeHtml(date)+'</div>' +
      '</div>'
    );
  });
}

// ============================================================
//  舌象演化轨迹分析（创新）
// ============================================================
function renderEvolution() {
  var requestedVersion = memberVersion;
  var requestedMember = currentMemberId;

  var card = document.getElementById('trendCard');
  if (!card) return;
  var oldPanel = document.getElementById('evoPanel');
  if (oldPanel) oldPanel.remove();
  fetch('/api/v1/trend/evolution?member_id='+currentMemberId)
    .then(function(r) { return r.json(); })
    .then(function(resp) {
      if (requestedVersion !== memberVersion || requestedMember !== currentMemberId) return;
      if (resp.code !== 0 || !resp.data || !resp.data.evolution_trace || resp.data.evolution_trace.length < 2) return;
      var d = resp.data;
      var panel = document.createElement('div');
      panel.id = 'evoPanel';
      var html = '';

      // 演化轨迹
      html += '<div class="evo-panel"><div class="evo-title"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" width="16" height="16"><path d="M3 17l6-6 4 4 8-8"/><path d="M14 7h7v7"/></svg>舌象演化轨迹</div>';
      var colorMap = {white:'淡白舌',red:'淡红舌',crimson:'深红舌'};
      var coatedMap = {nocoated:'无苔',white:'白苔',yellow:'黄苔'};
      var crackMap = {crack:'裂纹',normal:'无裂纹'};
      var indentMap = {indentation:'齿痕',normal:'无齿痕'};
      var badgeColors = { color:{white:'#E8E0D8',red:'#D05A43',crimson:'#8E2B1E'}, coated:{nocoated:'#F0E6DF',white:'#F5F0E8',yellow:'#E8C15A'}, crack:{crack:'#F5D9C0',normal:'#E0EADF'}, indent:{indentation:'#EBDFC8',normal:'#E0EADF'} };
      d.evolution_trace.slice(-6).forEach(function(t) {
        var cRaw = t.color && t.color.raw ? t.color.raw : '';
        var coRaw = t.coated && t.coated.raw ? t.coated.raw : '';
        var crRaw = t.crack && t.crack.raw ? t.crack.raw : '';
        var iRaw = t.indent && t.indent.raw ? t.indent.raw : '';
        var date = t.date ? t.date.substring(5,10) : '';
        html += '<div class="evo-row"><span class="evo-date">'+escapeHtml(date)+'</span>' +
          '<span class="evo-badge" style="background:'+(badgeColors.color[cRaw]||'#ECE4D6')+'">'+escapeHtml((colorMap[cRaw]||cRaw))+'</span>' +
          '<span class="evo-badge" style="background:'+(badgeColors.coated[coRaw]||'#ECE4D6')+'">'+escapeHtml((coatedMap[coRaw]||coRaw))+'</span>' +
          '<span class="evo-badge" style="background:'+(badgeColors.crack[crRaw]||'#ECE4D6')+'">'+escapeHtml((crackMap[crRaw]||crRaw))+'</span>' +
          '<span class="evo-badge" style="background:'+(badgeColors.indent[iRaw]||'#ECE4D6')+'">'+escapeHtml((indentMap[iRaw]||iRaw))+'</span>' +
          (t.constitution ? '<span class="evo-const">'+escapeHtml(t.constitution.length>7?t.constitution.substring(0,6)+'…':t.constitution)+'</span>' : '') +
          '</div>';
      });
      html += '</div>';

      // EWMA 预测
      if (d.ewma_forecast && Object.keys(d.ewma_forecast).length > 0) {
        var feats = { color:'舌色', coated:'苔色', crack:'裂纹', indent:'齿痕' };
        html += '<div class="forecast-panel">';
        Object.keys(feats).forEach(function(k) {
          var f = d.ewma_forecast[k]; if (!f) return;
          var dirClass = f.direction === 'up' ? 'dir-up' : (f.direction === 'down' ? 'dir-down' : 'dir-flat');
          var dirTxt = f.direction === 'up' ? '↗ 上升' : (f.direction === 'down' ? '↘ 下降' : '→ 平稳');
          html += '<div class="forecast-card"><div class="forecast-name">'+feats[k]+' · EWMA预测</div><div class="forecast-value '+dirClass+'">'+dirTxt+'</div><div class="forecast-dir">'+escapeHtml((f.note||''))+'</div></div>';
        });
        html += '</div>';
      }

      // 稳定度圆环
      if (typeof d.stability_score === 'number') {
        var score = Math.round(d.stability_score);
        html += '<div class="stability-ring" style="background:conic-gradient(#BC3B2A '+score+'%, #F0E6DF '+score+'% 100%)"><span class="stability-score">'+score+'</span></div><div style="text-align:center;font-size:12px;color:#6B6B6B;margin-bottom:12px">舌象稳定度评分</div>';
      }

      // 关键洞察
      if (d.key_insights && d.key_insights.length > 0) {
        html += '<div class="key-insights">';
        d.key_insights.forEach(function(ins) {
          html += '<div class="insight-item"><svg viewBox="0 0 24 24" fill="none" stroke="#C08A2E" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" width="16" height="16" style="flex-shrink:0"><path d="M9 18h6"/><path d="M10 21h4"/><path d="M12 3a6 6 0 0 0-4 10c.6.7 1 1.5 1 2.5h6c0-1 .4-1.8 1-2.5a6 6 0 0 0-4-10z"/></svg><span>'+escapeHtml(ins)+'</span></div>';
        });
        html += '</div>';
      }

      panel.innerHTML = html;
      card.appendChild(panel);
    });
}

// ============================================================
//  历史列表
// ============================================================
function loadHistory() {
  var requestedVersion = memberVersion;
  var requestedMember = currentMemberId;
  return window.tongueLoadHistory({
    memberId: requestedMember, scopeVersion: requestedVersion,
    isCurrent: function() { return requestedVersion === memberVersion && requestedMember === currentMemberId; },
    render: function(records, list) {
      records.forEach(function(item) {
        var tags = item.rejected ? '<span class="history-tag">信息不足 · 建议重拍</span>' : '';
        if (!item.rejected && item.color_name) tags += '<span class="history-tag">'+escapeHtml(item.color_name)+'</span>';
        if (!item.rejected && item.coated_name) tags += '<span class="history-tag">'+escapeHtml(item.coated_name)+'</span>';
        if (!item.rejected && item.crack_name) tags += '<span class="history-tag">'+escapeHtml(item.crack_name)+'</span>';
        if (!item.rejected && item.indent_name) tags += '<span class="history-tag">'+escapeHtml(item.indent_name)+'</span>';
        list.insertAdjacentHTML('beforeend',
          '<div class="history-item" onclick="showDetail('+item.id+')">' +
            (item.image_url ? '<img class="history-thumb" src="'+escapeHtml(window.tongueImgUrl(item.image_url))+'" onerror="this.style.display=\'none\'" />' : '<div class="history-thumb"></div>') +
            '<div class="history-info"><div class="history-date">'+escapeHtml(item.created_at)+'</div><div class="history-tags">'+tags+'</div><div class="history-constitution">'+(!item.rejected && item.constitution?'体质：'+escapeHtml(item.constitution):'')+'</div></div>' +
            '<button class="history-delete" onclick="event.stopPropagation();deleteRecord('+item.id+')">删除</button>' +
          '</div>'
        );
      });
    }
  });
}

function showDetail(id) {
  var requestedVersion = memberVersion;
  var requestedMember = currentMemberId;
  fetch('/api/v1/history/' + id).then(function(r) { return r.json(); }).then(function(resp) {
    if (requestedVersion !== memberVersion || requestedMember !== currentMemberId) return;
    if (resp.code !== 0 || !resp.data || Number(resp.data.member_id) !== requestedMember) return;
    document.getElementById('detailBody').innerHTML = window.tongueHistoryDetailHtml(resp.data);
    document.getElementById('detailModal').classList.add('active');
  });
}

function closeDetail() { document.getElementById('detailModal').classList.remove('active'); }

function deleteRecord(id) {
  if (!confirm('确定删除？')) return;
  fetch('/api/v1/history/'+id, { method:'DELETE' })
    .then(r => r.json())
    .then(resp => { if (resp.code===0) { loadHistory(); loadTrend(); } else alert('删除失败'); });
}

// ============================================================
//  我的 — 档案 & 指纹
// ============================================================
function loadProfileInfo() {
  resetProfileForm();
  if (!currentMemberId) return Promise.resolve();
  var requestedMember = currentMemberId;
  var requestedVersion = memberVersion;
  var requestedProfile = profileLoadSequence;
  profileLoading = true;
  var btn = document.getElementById('btnSave');
  btn.textContent = '档案加载中...';
  return fetch('/api/v1/profile?member_id=' + requestedMember)
    .then(function(r) { return r.json(); })
    .then(function(resp) {
      if (requestedVersion !== memberVersion || requestedMember !== currentMemberId || requestedProfile !== profileLoadSequence) return;
      if (resp.code !== 0 || !resp.data) { showToast('档案加载失败，请重新选择成员', true); return; }
      var d = resp.data;
      document.getElementById('nickname').value = d.nickname || d.name || '';
      document.getElementById('age').value = d.age == null ? '' : d.age;
      document.getElementById('healthFocus').value = d.health_focus || '';
      selectedGender = d.gender || '';
      document.querySelectorAll('#page-profile .gender-option').forEach(function(el) { el.classList.toggle('selected', el.dataset.val === selectedGender); });
      loadedProfileMemberId = requestedMember;
      ['nickname', 'age', 'healthFocus'].forEach(function(id) { document.getElementById(id).disabled = false; });
    })
    .catch(function() {
      if (requestedVersion === memberVersion && requestedProfile === profileLoadSequence) showToast('档案加载失败，请重试', true);
    })
    .finally(function() {
      if (requestedVersion !== memberVersion || requestedMember !== currentMemberId || requestedProfile !== profileLoadSequence) return;
      profileLoading = false;
      btn.textContent = '保存档案';
      btn.disabled = loadedProfileMemberId !== currentMemberId;
    });
}

function saveProfile() {
  if (!currentMemberId || profileLoading || profileSaving || loadedProfileMemberId !== currentMemberId) {
    showToast('请等待当前成员的档案加载完成', true); return;
  }
  var savedMember = loadedProfileMemberId;
  var savedVersion = memberVersion;
  var data = { name: document.getElementById('nickname').value.trim() || '未命名', nickname: document.getElementById('nickname').value.trim(), age: parseInt(document.getElementById('age').value) || null, gender: selectedGender, health_focus: document.getElementById('healthFocus').value.trim() };
  var btn = document.getElementById('btnSave');
  profileSaving = true; btn.disabled = true; btn.textContent = '保存中...';
  return fetch('/api/v1/profile?member_id=' + savedMember, { method: 'PUT', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(data) })
    .then(function(r) { return r.json(); })
    .then(function(resp) {
      if (savedVersion !== memberVersion || savedMember !== currentMemberId) return;
      showToast(resp.code === 0 ? '保存成功' : '保存失败', resp.code !== 0);
      if (resp.code === 0) loadAllMemberSelects();
    })
    .catch(function() { if (savedVersion === memberVersion) showToast('保存失败，请重试', true); })
    .finally(function() {
      if (savedVersion !== memberVersion || savedMember !== currentMemberId) return;
      profileSaving = false; btn.textContent = '保存档案';
      btn.disabled = profileLoading || loadedProfileMemberId !== currentMemberId;
    });
}

function loadStats() {
  var requestedVersion = memberVersion;
  var requestedMember = currentMemberId;
  return window.tongueLoadStatistics({
    countId: 'statCount', lastId: 'statLast', constitutionId: 'statConstitution',
    memberId: requestedMember,
    isCurrent: function() { return requestedVersion === memberVersion && requestedMember === currentMemberId; }
  });
}

function loadFingerprint() {
  var requestedVersion = memberVersion;
  var requestedMember = currentMemberId;
  if (!requestedMember) { document.getElementById('fingerprintCard').style.display = 'none'; return; }

  fetch('/api/v1/members/'+currentMemberId+'/fingerprint')
    .then(r => r.json())
    .then(resp => {
      if (requestedVersion !== memberVersion || requestedMember !== currentMemberId) return;
      var card = document.getElementById('fingerprintCard');
      if (resp.code !== 0 || !resp.data || resp.data.total_records === 0) { card.style.display = 'none'; return; }
      card.style.display = 'block';
      var fp = resp.data;
      document.getElementById('fpId').textContent = '指纹ID: ' + fp.fingerprint_id + '  |  基于最近 ' + fp.total_records + ' 次舌诊';
      var grid = document.getElementById('fpGrid'); grid.innerHTML = '';
      var labels = { color:'舌色', coated:'苔色', crack:'裂纹', indent:'齿痕' };
      var colorMap = { 'red':'#c0392b','white':'#d8c8ae','crimson':'#8e2b1e','yellow':'#c9a24b','nocoated':'#9c8c7b','normal':'#6b8e6b','crack':'#bc3b2a','indentation':'#c29a5b' };
      ['color','coated','crack','indent'].forEach(function(dim) {
        var stat = fp.feature_distribution[dim]; if (!stat) return;
        var distHtml = ''; var total = stat.total||1;
        stat.distribution.forEach(function(d) { var pct = Math.round(d.count/total*100); distHtml += '<div class="fp-dist-segment" style="width:'+pct+'%;background:'+(colorMap[d.name]||'#ccc')+'"></div>'; });
        var distLabels = stat.distribution.map(function(d) { return d.name+' '+d.count+'次'; }).join(' · ');
        grid.insertAdjacentHTML('beforeend',
          '<div class="fp-item"><div class="fp-item-label">'+labels[dim]+'</div><div class="fp-item-value">'+escapeHtml(stat.dominant_name)+'</div>' +
          '<div class="fp-item-ratio">'+stat.dominant_count+'/'+stat.total+' ('+Math.round(stat.ratio*100)+'%)</div>' +
          '<div class="fp-dist"><div class="fp-dist-bar">'+distHtml+'</div></div><div class="fp-dist-labels">'+escapeHtml(distLabels)+'</div></div>'
        );
      });
    });
}

function selectGender(el) {
  if (profileLoading || loadedProfileMemberId !== currentMemberId) return;
  document.querySelectorAll('#page-profile .gender-option').forEach(function(e) { e.classList.remove('selected'); });
  el.classList.add('selected'); selectedGender = el.dataset.val;
}

// ============================================================
//  Toast
// ============================================================
function showToast(msg, isError) {
  var t = document.getElementById('toast');
  t.textContent = msg; t.style.background = isError ? '#c0392b' : '#6b8e6b'; t.style.color = '#fff';
  t.classList.add('active');
  setTimeout(function() { t.classList.remove('active'); }, 2000);
}


// ============================================================
//  AI 助手 — WebSocket 聊天
// ============================================================
var chatWs = null;
var chatCtx = {};
var lastDiagnosis = null;

function initChat() {
  if (window.tongueReportChat && (window.tongueReportChat.state.selecting || window.tongueReportChat.state.blocked)) return;
  if (chatWs && (chatWs.readyState === WebSocket.OPEN || chatWs.readyState === WebSocket.CONNECTING)) return;
  try {
    var proto = location.protocol === 'https:' ? 'wss' : 'ws';
    chatWs = new WebSocket(proto + '://' + location.host + '/api/v1/chat/ws');
    var socket = chatWs;
    chatWs.onopen = function() {
      if (chatWs !== socket) return;
      document.getElementById('llmStatus').textContent = '已连接';
      document.getElementById('llmStatus').style.background = 'rgba(40,200,80,0.3)';
      // 发送当前上下文
      sendChatContext();
    };
    chatWs.onclose = function() {
      if (chatWs !== socket) return;
      document.getElementById('llmStatus').textContent = '未连接';
      document.getElementById('llmStatus').style.background = 'rgba(255,255,255,0.2)';
      chatWs = null;
      if (window.tongueReportChat) window.tongueReportChat.disconnected();
      finalizeMsgBot();
    };
    chatWs.onmessage = function(e) {
      if (chatWs !== socket) return;
      var data;
      try { data = JSON.parse(e.data); } catch (_) { return; }
      if (data.type === 'context_updated') {
        if (window.tongueReportChat) window.tongueReportChat.accept(data.data);
        return;
      }
      if (data.type === 'error' && data.context_invalid) {
        if (window.tongueReportChat) window.tongueReportChat.fail(data.content);
        showToast(data.content || '报告绑定已失效，请重新选择报告', true);
        finalizeMsgBot();
        return;
      }
      if (window.tongueReportChat && !window.tongueReportChat.state.ready) {
        if (data.type === 'error') { window.tongueReportChat.fail(data.content); showToast(data.content, true); }
        return;
      }
      if (data.type === 'agent_start') {
        addAgentPanel(data.intent, data.tool_chain || []);
        return;
      } else if (data.type === 'agent_step') {
        updateAgentStep(data.tool, 'running');
        return;
      } else if (data.type === 'agent_step_done') {
        var summary = '';
        if (data.result && typeof data.result === 'object') {
          if (data.result.summary) summary = data.result.summary;
          else if (data.result.result && data.result.result.length !== undefined) summary = data.result.result.length + ' 条结果';
        } else if (data.summary) { summary = data.summary; }
        updateAgentStep(data.tool, 'done', summary ? (' · ' + summary) : '');
        return;
      } else if (data.type === 'agent_step_error') {
        updateAgentStep(data.tool, 'error', '');
        return;
      } else if (data.type === 'agent_done') {
        // Agent 工具执行完毕，继续流式输出自然语言总结
        appendMsgBot('\n\n');
        return;
      }
      if (data.type === 'start') {
        addMsgBotStart();
      } else if (data.type === 'token') {
        appendMsgBot(data.content);
      } else if (data.type === 'sources') {
        addSourcesCard(data.data);
      } else if (data.type === 'done') {
        finalizeMsgBot();
      } else if (data.type === 'error') {
        appendMsgBot('[错误] ' + data.content);
      }
    };
  } catch(ex) {
    console.error('WebSocket error:', ex);
  }
}

function sendChatContext() {
  if (!chatWs || chatWs.readyState !== WebSocket.OPEN) return;
  var ctx = {};
  if (lastDiagnosis) ctx.diagnosis = lastDiagnosis;
  if (currentMemberId) ctx.member_id = currentMemberId;
  chatCtx = ctx;
  if (window.tongueReportChat) window.tongueReportChat.begin(ctx);
  chatWs.send(JSON.stringify({ type: 'context', data: ctx }));
}

function resetReportChatConnection() {
  if (chatWs) {
    var old = chatWs; chatWs = null;
    old.onmessage = null; old.onclose = null; old.onopen = null; old.onerror = null;
    old.close();
  }
  currentBotMsg = null; currentTyping = null; agentPanel = null;
  var messages = document.getElementById('chatMessages'); if (messages) messages.textContent = '';
  var input = document.getElementById('chatInput'); if (input) input.value = '';
}

function reportChatBridge() {
  return {
    getMemberId: function() { return currentMemberId; }, getVersion: function() { return memberVersion; },
    restart: resetReportChatConnection, changeMember: changeMember,
    setDiagnosis: function(data) { lastDiagnosis = data; },
    closeDetail: closeDetail, showChat: function() { switchTab('chat'); }, notify: showToast
  };
}

function openHistoryConsult(id, memberId) {
  return window.tongueReportChat.select(id, memberId, reportChatBridge());
}

function useLatestChatReport() {
  window.tongueReportChat.latest(reportChatBridge());
}

function updateChatContext(diagnosisData) {
  lastDiagnosis = diagnosisData;
  if (window.tongueReportChat) window.tongueReportChat.reset('current', diagnosisData);
  resetReportChatConnection();
  var page = document.querySelector('.page.active');
  if (page && page.id === 'page-chat') initChat();
}

function sendMessage() {
  if (!currentMemberId) { showToast('请先选择家庭成员，再开始对话', true); return; }
  var input = document.getElementById('chatInput');
  var msg = input.value.trim();
  if (!msg) return;
  if (!chatWs || chatWs.readyState !== WebSocket.OPEN) {
    showToast('AI 助手未连接，正在重连...', true);
    initChat();
    return;
  }
  if (window.tongueReportChat && !window.tongueReportChat.state.ready) { showToast('报告尚未确认，请等待确认或重新选择报告', true); return; }
  input.value = '';
  addMsgUser(msg);
  chatWs.send(JSON.stringify({ message: msg }));
}

function sendQuickMsg(msg) {
  document.getElementById('chatInput').value = msg;
  sendMessage();
}

function addMsgUser(text) {
  var div = document.createElement('div');
  div.className = 'msg user';
  div.textContent = text;
  var container = document.getElementById('chatMessages');
  removeWelcome(container);
  container.appendChild(div);
  container.scrollTop = container.scrollHeight;
}

var currentBotMsg = null;
var currentTyping = null;
function addMsgBotStart() {
  var container = document.getElementById('chatMessages');
  removeWelcome(container);
  currentBotMsg = document.createElement('div');
  currentBotMsg.className = 'msg bot';
  currentTyping = document.createElement('span');
  currentTyping.className = 'typing-indicator';
  currentTyping.innerHTML = '<span class="typing-dot"></span><span class="typing-dot"></span><span class="typing-dot"></span>';
  currentBotMsg.appendChild(currentTyping);
  var cursor = document.createElement('span');
  cursor.className = 'msg-cursor';
  currentBotMsg.appendChild(cursor);
  container.appendChild(currentBotMsg);
  container.scrollTop = container.scrollHeight;
}

function appendMsgBot(text) {
  if (!currentBotMsg) return;
  if (currentTyping) { currentTyping.remove(); currentTyping = null; }
  var cursor = currentBotMsg.querySelector('.msg-cursor');
  if (cursor) cursor.remove();
  // 用 textNode 追加而非 textContent +=，避免抹掉气泡内的 Agent 面板等子元素
  currentBotMsg.appendChild(document.createTextNode(text));
  if (!currentBotMsg.querySelector('.msg-cursor')) {
    var c = document.createElement('span');
    c.className = 'msg-cursor';
    currentBotMsg.appendChild(c);
  }
  var container = document.getElementById('chatMessages');
  container.scrollTop = container.scrollHeight;
}

function finalizeMsgBot() {
  if (!currentBotMsg) return;
  if (currentTyping) { currentTyping.remove(); currentTyping = null; }
  var cursor = currentBotMsg.querySelector('.msg-cursor');
  if (cursor) cursor.remove();
  currentBotMsg = null;
}

var agentPanel = null;
function addAgentPanel(intent, toolChain) {
  var container = document.getElementById('chatMessages');
  removeWelcome(container);
  if (!currentBotMsg) addMsgBotStart();
  agentPanel = document.createElement('div');
  agentPanel.className = 'agent-panel';
  var intentCN = { history_query:'查询历史记录', trend_analysis:'分析健康趋势', health_advice:'生成健康方案', knowledge:'检索中医知识库', full_check:'全面健康检查' };
  var toolIcons = {
    query_history: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="3" y="4" width="18" height="18" rx="2"/><path d="M16 2v4M8 2v4M3 10h18"/></svg>',
    analyze_tongue_from_path: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="3" y="6" width="18" height="14" rx="2"/><circle cx="12" cy="13" r="4"/><path d="M8 6l2-3h4l2 3"/></svg>',
    generate_trend_analysis: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M3 17l6-6 4 4 8-8"/><path d="M14 7h7v7"/></svg>',
    search_knowledge: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M4 19.5A2.5 2.5 0 0 1 6.5 17H20"/><path d="M6.5 2H20v20H6.5A2.5 2.5 0 0 1 4 19.5v-15A2.5 2.5 0 0 1 6.5 2z"/></svg>',
    generate_health_plan: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"/><path d="M22 4L12 14.01l-3-3"/></svg>',
  };
  agentPanel.innerHTML = '<div class="agent-title">' +
    '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="12" cy="12" r="3"/><path d="M12 1v6M12 17v6M4.22 4.22l4.24 4.24M15.54 15.54l4.24 4.24M1 12h6M17 12h6M4.22 19.78l4.24-4.24M15.54 8.46l4.24-4.24"/></svg>' +
    'Agent · ' + escapeHtml(intentCN[intent] || intent) + '</div><div class="agent-steps">' +
    toolChain.map(function(t) { return '<div class="agent-step" data-tool="'+escapeHtml(t)+'"><div class="agent-step-icon running"></div><div class="agent-step-label">正在调用：'+escapeHtml(t.replace(/_/g,' '))+'</div></div>'; }).join('') +
    '</div>';
  currentBotMsg.appendChild(agentPanel);
  var container2 = document.getElementById('chatMessages');
  container2.scrollTop = container2.scrollHeight;
}

function updateAgentStep(toolName, status, resultSummary) {
  if (!agentPanel) return;
  // Agent 面板接管该气泡：清理打字动画，避免三点持续脉动
  if (currentTyping) { currentTyping.remove(); currentTyping = null; }
  if (currentBotMsg) {
    var _c = currentBotMsg.querySelector('.msg-cursor');
    if (_c) _c.remove();
  }
  var stepEl = agentPanel.querySelector('[data-tool="'+toolName+'"]');
  if (!stepEl) return;
  var icon = stepEl.querySelector('.agent-step-icon');
  var label = stepEl.querySelector('.agent-step-label');
  if (status === 'done') {
    icon.className = 'agent-step-icon done';
    icon.innerHTML = '<svg viewBox="0 0 24 24" fill="none" stroke="#6B8E6B" stroke-width="3"><path d="M20 6L9 17l-5-5"/></svg>';
    if (resultSummary) {
      var resEl = document.createElement('span');
      resEl.className = 'agent-step-result';
      resEl.textContent = resultSummary;
      label.appendChild(resEl);
    }
  } else if (status === 'error') {
    icon.className = 'agent-step-icon error';
    icon.innerHTML = '<svg viewBox="0 0 24 24" fill="none" stroke="#BC3B2A" stroke-width="2"><circle cx="12" cy="12" r="10"/><line x1="15" y1="9" x2="9" y2="15"/><line x1="9" y1="9" x2="15" y2="15"/></svg>';
  }
  var container = document.getElementById('chatMessages');
  container.scrollTop = container.scrollHeight;
}

function addSourcesCard(sources) {
  window.tongueAppendSourcesCard(sources, document.getElementById('chatMessages'));
}

function removeWelcome(container) {
  var w = container.querySelector('.chat-welcome');
  if (w) w.remove();
}

// ============================================================
//  知识库 — CRUD + 搜索
// ============================================================
var kbListSequence = 0;
function kbLoadDocs() {
  var ownSequence = ++kbListSequence;
  document.getElementById('kbList').textContent = '文档加载中...';
  return fetch('/api/v1/knowledge/docs')
    .then(function(r) { return r.json(); })
    .then(function(resp) {
      var list = document.getElementById('kbList');
      if (ownSequence !== kbListSequence) return;
      if (!resp || resp.code !== 0) { list.textContent = (resp && (resp.message || resp.detail)) || '知识库加载失败，请点击刷新文档重试'; return; }
      if (resp.code !== 0 || !resp.data || resp.data.length === 0) {
        list.innerHTML = '<div class="kb-empty"><div class="icon"><svg viewBox="0 0 200 160" fill="none" xmlns="http://www.w3.org/2000/svg"><path d="M40 40 L100 20 L160 40 L160 120 L100 140 L40 120 Z" fill="#F7EFE0" stroke="#EBDFC8" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/><path d="M100 20 L100 140" stroke="#C29A5B" stroke-width="2" stroke-linecap="round" opacity="0.5"/><path d="M40 40 L100 60" stroke="#C29A5B" stroke-width="2" stroke-linecap="round" opacity="0.4"/><path d="M100 60 L160 40" stroke="#C29A5B" stroke-width="2" stroke-linecap="round" opacity="0.4"/><rect x="52" y="68" width="40" height="22" rx="4" fill="#fff" stroke="#EBDFC8" stroke-width="1.5"/><rect x="58" y="74" width="22" height="2" rx="1" fill="#C29A5B" opacity="0.7"/><rect x="58" y="80" width="28" height="1.5" rx="0.75" fill="#EBDFC8"/><rect x="58" y="84" width="20" height="1.5" rx="0.75" fill="#EBDFC8"/><rect x="108" y="68" width="40" height="22" rx="4" fill="#fff" stroke="#E0EADF" stroke-width="1.5"/><rect x="114" y="74" width="22" height="2" rx="1" fill="#6B8E6B" opacity="0.7"/><rect x="114" y="80" width="28" height="1.5" rx="0.75" fill="#E0EADF"/><rect x="114" y="84" width="20" height="1.5" rx="0.75" fill="#E0EADF"/><rect x="60" y="100" width="80" height="26" rx="5" fill="#fff" stroke="#EBD9C8" stroke-width="1.5"/><rect x="68" y="107" width="32" height="3" rx="1.5" fill="#BC3B2A" opacity="0.6"/><rect x="68" y="114" width="64" height="2" rx="1" fill="#EBD9C8"/><rect x="68" y="119" width="50" height="2" rx="1" fill="#EBD9C8"/><path d="M70 22 C78 10, 92 8, 100 12" stroke="#6B8E6B" stroke-width="2.5" stroke-linecap="round" fill="none" opacity="0.9"/><path d="M68 26 C74 18, 82 14, 88 16" stroke="#6B8E6B" stroke-width="1.5" stroke-linecap="round" fill="none" opacity="0.7"/><ellipse cx="148" cy="138" rx="18" ry="10" fill="#EFF3EE" stroke="#E0EADF" stroke-width="1.5"/><path d="M140 138 C142 130, 150 130, 156 134" stroke="#6B8E6B" stroke-width="2" stroke-linecap="round" fill="none" opacity="0.8"/><path d="M144 136 C146 132, 152 132, 154 134" stroke="#6B8E6B" stroke-width="1.5" stroke-linecap="round" fill="none" opacity="0.6"/></svg></div><p>暂无知识文档</p><p style="font-size:12px;margin-top:4px">点击右下角 + 添加知识</p></div>';
        return;
      }
      list.innerHTML = '';
      resp.data.forEach(function(doc) {
        var preview = doc.content ? doc.content.substring(0, 100) : '';
        if (doc.content && doc.content.length > 100) preview += '...';
        list.insertAdjacentHTML('beforeend',
          '<div class="kb-item" onclick="kbEditDoc(' + doc.id + ')">' +
            '<div class="kb-item-title">' + escapeHtml(doc.title) + '</div>' +
            '<div class="kb-item-meta">' +
              (doc.category ? '<span class="kb-item-cat">' + escapeHtml(doc.category) + '</span>' : '') +
              '<span>' + (doc.created_at || '') + '</span>' +
              (doc.tags ? '<span>标签: ' + escapeHtml(doc.tags) + '</span>' : '') +
            '</div>' +
            (preview ? '<div class="kb-item-preview">' + escapeHtml(preview) + '</div>' : '') +
            '<div class="kb-item-actions"><button type="button" class="kb-item-edit" onclick="event.stopPropagation();kbEditDoc(' + doc.id + ')">编辑</button>' +
            '<button type="button" class="kb-item-delete" onclick="event.stopPropagation();kbDeleteDoc(' + doc.id + ', this)">删除</button></div>' +
          '</div>'
        );
      });
    }).catch(function() {
    if (ownSequence === kbListSequence) document.getElementById('kbList').textContent = '知识库连接失败，请点击刷新文档重试';
  });
}

function kbSearch() {
  var q = document.getElementById('kbSearchInput').value.trim();
  if (!q) return kbLoadDocs();
  var ownSequence = ++kbListSequence;
  document.getElementById('kbList').textContent = '正在搜索...';
  return fetch('/api/v1/knowledge/search?q=' + encodeURIComponent(q))
    .then(function(r) { return r.json(); })
    .then(function(resp) {
      var list = document.getElementById('kbList');
      if (ownSequence !== kbListSequence) return;
      if (!resp || resp.code !== 0) { list.textContent = (resp && (resp.message || resp.detail)) || '知识库加载失败，请点击刷新文档重试'; return; }
      if (resp.code !== 0 || !resp.data || resp.data.length === 0) {
        list.innerHTML = '<div class="kb-empty"><div class="icon"><svg viewBox="0 0 200 160" fill="none" xmlns="http://www.w3.org/2000/svg"><circle cx="80" cy="70" r="42" fill="#FBF1E8" stroke="#EBD9C8" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/><circle cx="80" cy="70" r="26" fill="#fff" stroke="#BC3B2A" stroke-width="2" opacity="0.9"/><line x1="98" y1="88" x2="132" y2="122" stroke="#BC3B2A" stroke-width="5" stroke-linecap="round"/><line x1="90" y1="88" x2="110" y2="108" stroke="#C08A2E" stroke-width="2" stroke-linecap="round" opacity="0.6"/><line x1="114" y1="110" x2="128" y2="122" stroke="#C08A2E" stroke-width="2" stroke-linecap="round" opacity="0.6"/><circle cx="148" cy="30" r="18" fill="#FBF3E5" stroke="#F0E4CB" stroke-width="2"/><path d="M142 22 L146 30 L154 28 L150 36 L152 44 L144 40 L138 44 L136 34 L130 30 L140 28 Z" fill="#C08A2E" opacity="0.85" stroke-linejoin="round"/><path d="M40 130 L56 112 L64 120 L80 104" stroke="#6B8E6B" stroke-width="3" stroke-linecap="round" stroke-linejoin="round" fill="none" opacity="0.9"/><path d="M42 134 C50 126, 58 128, 66 120" stroke="#6B8E6B" stroke-width="2" stroke-linecap="round" fill="none" opacity="0.6"/><rect x="120" y="100" width="56" height="46" rx="6" fill="#fff" stroke="#EBDFC8" stroke-width="2"/><rect x="128" y="110" width="32" height="3" rx="1.5" fill="#C29A5B" opacity="0.6"/><rect x="128" y="118" width="40" height="2.5" rx="1.25" fill="#EBDFC8"/><rect x="128" y="125" width="34" height="2.5" rx="1.25" fill="#EBDFC8"/><rect x="128" y="132" width="22" height="2.5" rx="1.25" fill="#EBDFC8"/></svg></div><p>未找到相关文档</p></div>';
        return;
      }
      list.innerHTML = '';
      resp.data.forEach(function(doc) {
        var preview = doc.content ? doc.content.substring(0, 100) : '';
        if (doc.content && doc.content.length > 100) preview += '...';
        list.insertAdjacentHTML('beforeend',
          '<div class="kb-item" onclick="kbEditDoc(' + doc.id + ')">' +
            '<div class="kb-item-title">' + escapeHtml(doc.title) + '</div>' +
            '<div class="kb-item-meta">' +
              (doc.category ? '<span class="kb-item-cat">' + escapeHtml(doc.category) + '</span>' : '') +
              '<span>' + (doc.created_at || '') + '</span>' +
            '</div>' +
            (preview ? '<div class="kb-item-preview">' + escapeHtml(preview) + '</div>' : '') +
            '<div class="kb-item-actions"><button type="button" class="kb-item-edit" onclick="event.stopPropagation();kbEditDoc(' + doc.id + ')">编辑</button>' +
            '<button type="button" class="kb-item-delete" onclick="event.stopPropagation();kbDeleteDoc(' + doc.id + ', this)">删除</button></div>' +
          '</div>'
        );
      });
    }).catch(function() {
    if (ownSequence === kbListSequence) document.getElementById('kbList').textContent = '知识库连接失败，请点击刷新文档重试';
  });
}

var kbEditorController = typeof window.tongueCreateKnowledgeEditor === 'function' ? window.tongueCreateKnowledgeEditor({
  notify: function(message) { showToast(message); },
  onSaved: function() { document.getElementById('kbSearchInput').value = ''; kbLoadDocs(); }
}) : null;
function kbEditorAction(method, value) {
  if (!kbEditorController) { showToast('页面资源尚未更新，请刷新页面后重试上传'); return Promise.resolve(); }
  return kbEditorController[method](value);
}

function kbSetMode(mode) { return kbEditorAction('setMode', mode); }
function kbFileChanged() { return kbEditorAction('fileChanged'); }
function kbTitleChanged() { return kbEditorAction('titleChanged'); }

function kbShowEditor() {
  // 预先检查知识库写权限（admin / curator），避免用户填写后才发现无权限
  if (typeof window.tongueCanEditKnowledge === 'function' && !window.tongueCanEditKnowledge()) {
    showToast('当前账号没有上传知识文档的权限，需要管理员或知识库编辑角色', true);
    return Promise.resolve();
  }
  return kbEditorAction('show');
}

function kbEditDoc(id) { return kbEditorAction('edit', id); }

function kbDeleteDoc(id, button) {
  if (typeof window.tongueDeleteKnowledgeDoc !== 'function') { showToast('页面资源尚未更新，请刷新页面后重试'); return Promise.resolve(); }
  return window.tongueDeleteKnowledgeDoc(id, { button: button, notify: showToast, onDeleted: function() { kbSearch(); } });
}

function kbCloseEditor() { return kbEditorAction('close'); }

function kbSaveDoc() { return kbEditorAction('save'); }

function escapeHtml(text) {
  return window.tongueEscapeHtml(text);
}


// ============================================================
//  新增: Splash 启动页
// ============================================================
(function initSplash() {
  var shown = sessionStorage.getItem('splashShown');
  var splash = document.getElementById('splashScreen');
  if (!splash) return;
  if (shown === '1') {
    splash.style.display = 'none';
    return;
  }
  setTimeout(function() {
    splash.classList.add('hide');
    sessionStorage.setItem('splashShown', '1');
    setTimeout(function() { splash.style.display = 'none'; }, 500);
  }, 2500);
})();

// ============================================================
//  新增: 多步骤 Loading 控制
// ============================================================
function resetLoadingSteps() {
  ['step1','step2','step3','step4'].forEach(function(id) {
    var el = document.getElementById(id);
    if (!el) return;
    el.classList.remove('active','done');
    var circle = el.querySelector('.step-circle');
    if (circle) {
      var defaultSvg = circle.getAttribute('data-default');
      if (defaultSvg) circle.innerHTML = defaultSvg;
    }
  });
  var pb = document.getElementById('loadingProgressBar');
  if (pb) pb.style.width = '0%';
}
function activateStep(num) {
  var id = 'step' + num;
  var el = document.getElementById(id);
  if (!el) return;
  el.classList.add('active');
  var pb = document.getElementById('loadingProgressBar');
  if (pb) pb.style.width = Math.min(100, (num - 1) * 33.33) + '%';
}
function markStepDone(num) {
  var id = 'step' + num;
  var el = document.getElementById(id);
  if (!el) return;
  el.classList.remove('active');
  el.classList.add('done');
  var circle = el.querySelector('.step-circle');
  if (circle) {
    if (!circle.getAttribute('data-default')) circle.setAttribute('data-default', circle.innerHTML);
    circle.innerHTML = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"><polyline points="20 6 9 17 4 12"/></svg>';
  }
}
function finishLoadingSteps() {
  for (var i = 1; i <= 4; i++) markStepDone(i);
  var pb = document.getElementById('loadingProgressBar');
  if (pb) pb.style.width = '100%';
}

// ============================================================
//  打印/导出报告：打开 A4 报告页（可编辑 + 审签），不在 App 页面上直接打印
// ============================================================
function printReport() {
  var opened = typeof window.tongueOpenA4Report === 'function'
    ? window.tongueOpenA4Report() : false;
  if (!opened) {
    if (typeof showToast === 'function') {
      showToast('本次结果尚未保存到历史记录，暂时无法生成报告', true);
    }
  }
}

// ============================================================
//  新增: 首页 成员快速切换
// ============================================================
function loadMemberQuick() {
  var requestedVersion = memberVersion;
  var requestedMember = currentMemberId;

  var container = document.getElementById('memberQuick');
  if (!container) return;
  fetch('/api/v1/members')
    .then(function(r) { return r.json(); })
    .then(function(resp) {
      if (requestedVersion !== memberVersion || requestedMember !== currentMemberId) return;
      container.innerHTML = '';
      if (resp.code !== 0 || !resp.data || resp.data.length === 0) return;
      resp.data.forEach(function(m, idx) {
        var color = avatarColors[idx % avatarColors.length];
        var initial = (m.name || '?').charAt(0);
        var isActive = String(currentMemberId) === String(m.id);
        container.insertAdjacentHTML('beforeend',
          '<div class="member-quick-item ' + (isActive ? 'active' : '') + '" onclick="quickSelectMember(' + m.id + ')">' +
            '<div class="member-quick-avatar" style="background:' + color + '">' + escapeHtml(initial) + '</div>' +
            '<div class="member-quick-name">' + escapeHtml((m.name || '')) + '</div>' +
          '</div>'
        );
      });
    });
}
function quickSelectMember(id) { changeMember(id); showToast('已切换成员'); }

function loadHomeSummary() {
  var requestedVersion = memberVersion;
  var requestedMember = currentMemberId;
  return window.tongueLoadStatistics({
    countId: 'summaryCount', lastId: 'summaryLast', constitutionId: 'summaryConstitution',
    memberId: requestedMember,
    isCurrent: function() { return requestedVersion === memberVersion && requestedMember === currentMemberId; }
  });
}

// ============================================================
//  初始化
// ============================================================
loadAllMemberSelects();
loadHomeRecent();
setTimeout(function() { loadMemberQuick(); loadHomeSummary(); }, 300);
// ============================================================
//  数据处理同意（隐私合规）
// ============================================================
var CONSENT_VERSION = '1.0';
var consentResolved = false;
var analysisConsent = null;
function getConsentRecovery() {
  if (!analysisConsent) analysisConsent = window.tongueCreateConsentRecovery({
    version: CONSENT_VERSION,
    getCurrent: function() { return { memberId: currentMemberId, memberVersion: memberVersion, analysisId: analysisSequence, file: selectedFile }; },
    resume: function(request) { analyze({ generateGradcam: request.generateGradcam, afterConsent: true }); },
    onAccepted: function() { consentResolved = true; },
    notify: showToast
  });
  return analysisConsent;
}


/**
 * 启动时检查同意状态：若系统要求同意且用户未同意，弹出同意弹窗。
 * 已同意或系统不强制时静默放行。
 */
function checkConsentOnLoad() {
  fetch('/api/v1/auth/consent/status')
    .then(function(resp) { return resp.json(); })
    .then(function(json) {
      if (json.code !== 0 || consentResolved) return;
      var data = json.data || {};
      if (data.require_user_consent && !data.has_consent) {
        showConsentModal(data.version || CONSENT_VERSION);
      }
    })
    .catch(function() { /* 静默失败，不阻塞主流程 */ });
}

function showConsentModal(version) { getConsentRecovery().show(version || CONSENT_VERSION); }

function hideConsentModal() { getConsentRecovery().hide(); }

function acceptConsent() { return getConsentRecovery().accept(); }

function declineConsent() { getConsentRecovery().decline(); }

/**
 * 处理 analyze/upload 接口的 403 同意拒绝响应。
 * 返回 true 表示已处理（应中止后续逻辑），false 表示非同意错误。
 */
function handleConsentError(respJson, request) {
  if (respJson && respJson.code === 403 && respJson.data && respJson.data.consent_required === true) {
    getConsentRecovery().require(request, respJson.data.version || CONSENT_VERSION);
    showToast(respJson.message || '需要先同意数据处理条款', true);
    return true;
  }
  return false;
}

// 启动后异步检查同意状态
checkConsentOnLoad();
// ============================================================
//  我的账号（任务 ID 26）
// ============================================================
var accountLoading = false;
var accountNicknameSaving = false;
var accountPwdSaving = false;

function _setText(id, text) {
  var el = document.getElementById(id);
  if (el) el.textContent = text == null ? '' : String(text);
}

function _setValue(id, value) {
  var el = document.getElementById(id);
  if (el) el.value = value == null ? '' : String(value);
}

function loadAccountInfo() {
  if (accountLoading) return;
  accountLoading = true;
  _setValue('acctCurPwd', '');
  _setValue('acctNewPwd', '');
  _setValue('acctConfirmPwd', '');
  fetch('/api/v1/auth/me').then(function(r) { return r.json(); }).then(function(resp) {
    accountLoading = false;
    if (resp.code !== 0 || !resp.data) {
      showToast(resp.message || '账号信息加载失败', true);
      return;
    }
    var d = resp.data;
    _setValue('acctUsername', d.username || '');
    _setValue('acctNickname', d.nickname || '');
    var box = document.getElementById('acctConsentBox');
    if (box) {
      if (d.consent_at) {
        box.textContent = '已同意（版本 ' + (d.consent_version || '1.0') + '，' + d.consent_at + '）';
        box.style.color = '#333';
      } else {
        box.textContent = '尚未同意数据处理条款';
        box.style.color = 'var(--primary)';
      }
    }
  }).catch(function() {
    accountLoading = false;
    showToast('账号信息加载失败，请重试', true);
  });
}

function saveAccountNickname() {
  if (accountNicknameSaving) return;
  var input = document.getElementById('acctNickname');
  if (!input) return;
  var nickname = input.value.trim();
  if (nickname.length > 32) { showToast('昵称最长 32 个字符', true); return; }
  accountNicknameSaving = true;
  var btn = document.getElementById('btnSaveNickname');
  if (btn) { btn.disabled = true; btn.textContent = '保存中...'; }
  fetch('/api/v1/auth/me', {
    method: 'PATCH',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ nickname: nickname })
  }).then(function(r) { return r.json(); }).then(function(resp) {
    accountNicknameSaving = false;
    if (btn) { btn.disabled = false; btn.textContent = '保存昵称'; }
    if (resp.code === 0) {
      showToast('昵称已保存');
      if (resp.data && resp.data.nickname != null) _setValue('acctNickname', resp.data.nickname);
      else _setValue('acctNickname', '');
    } else {
      showToast(resp.message || '保存失败', true);
    }
  }).catch(function() {
    accountNicknameSaving = false;
    if (btn) { btn.disabled = false; btn.textContent = '保存昵称'; }
    showToast('网络错误，请重试', true);
  });
}

function passwordUtf8Length(value) {
  var bytes = 0;
  for (var i = 0; i < value.length; i++) {
    var code = value.charCodeAt(i);
    if (code < 0x80) bytes += 1;
    else if (code < 0x800) bytes += 2;
    else if (code >= 0xd800 && code <= 0xdbff && i + 1 < value.length &&
             value.charCodeAt(i + 1) >= 0xdc00 && value.charCodeAt(i + 1) <= 0xdfff) {
      bytes += 4;
      i++;
    } else bytes += 3;
  }
  return bytes;
}

function changeAccountPassword() {
  if (accountPwdSaving) return;
  var cur = (document.getElementById('acctCurPwd').value || '');
  var np = (document.getElementById('acctNewPwd').value || '');
  var cp = (document.getElementById('acctConfirmPwd').value || '');
  if (!cur) { showToast('请输入当前密码', true); return; }
  if (np.length < 8) { showToast('新密码长度至少为 8 个字符', true); return; }
  if (passwordUtf8Length(np) > 72) { showToast('新密码最多为 72 字节（字母和数字各占 1 字节，汉字通常占 3 字节）', true); return; }
  if (!/[A-Za-z]/.test(np) || !/[0-9]/.test(np)) { showToast('新密码需至少包含一个字母和一个数字', true); return; }
  if (np === cur) { showToast('新密码不能与当前密码相同', true); return; }
  if (np !== cp) { showToast('两次输入的新密码不一致', true); return; }
  accountPwdSaving = true;
  var btn = document.getElementById('btnChangePwd');
  if (btn) { btn.disabled = true; btn.textContent = '提交中...'; }
  fetch('/api/v1/auth/change-password', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ current_password: cur, new_password: np, confirm_password: cp })
  }).then(function(r) { return r.json(); }).then(function(resp) {
    accountPwdSaving = false;
    if (btn) { btn.disabled = false; btn.textContent = '提交修改'; }
    if (resp.code === 0) {
      showToast('密码已修改，请重新登录');
      setTimeout(function() {
        localStorage.removeItem('tongue_token');
        localStorage.removeItem('tongue_username');
        location.replace(window.tongueLoginUrl ? window.tongueLoginUrl() : '/login');
      }, 800);
    } else {
      // FastAPI HTTPException 返回 {detail: "..."}，兼容 message 字段
      showToast(resp.detail || resp.message || '修改失败', true);
    }
  }).catch(function() {
    accountPwdSaving = false;
    if (btn) { btn.disabled = false; btn.textContent = '提交修改'; }
    showToast('网络错误，请重试', true);
  });
}

function accountLogout() {
  var btn = document.getElementById('btnLogout');
  if (btn) { btn.disabled = true; btn.textContent = '退出中...'; }
  fetch('/api/v1/auth/logout', { method: 'POST' }).then(function(r) { return r.json(); }).then(function() {
    localStorage.removeItem('tongue_token');
    localStorage.removeItem('tongue_username');
    location.replace(window.tongueLoginUrl ? window.tongueLoginUrl() : '/login');
  }).catch(function() {
    localStorage.removeItem('tongue_token');
    localStorage.removeItem('tongue_username');
    location.replace(window.tongueLoginUrl ? window.tongueLoginUrl() : '/login');
  });
}
