/* Shared presentation helpers. User text stays text, and image credentials are
 * attached before setting src so dynamically updated result images work too. */
(function () {
  'use strict';
  window.tongueEscapeHtml = function (value) {
    return String(value == null ? '' : value).replace(/[&<>"']/g, function (ch) {
      return { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[ch];
    });
  };
  window.tongueImageSource = function (data, kind) {
    var url = data[kind + '_image_url'];
    if (url && url.indexOf('/uploads/') === 0) return window.tongueImgUrl ? window.tongueImgUrl(url) : url;
    var b64 = data[kind + '_image'];
    return b64 ? 'data:image/png;base64,' + b64 : '';
  };
  window.tongueSetImage = function (id, src) {
    var img = document.getElementById(id);
    if (!img) return;
    if (src) {
      img.src = window.tongueImgUrl ? window.tongueImgUrl(src) : src;
      img.style.display = '';
    } else {
      img.removeAttribute('src');
      img.style.display = 'none';
    }
  };
  window.tongueRenderImages = function (data, preview) {
    // 当前分析已有本地照片时直接复用；历史记录仍使用受保护的服务器 URL。
    var original = preview || data.image_url || '';
    var segmented = window.tongueImageSource(data, 'segmented');
    var gradcam = window.tongueImageSource(data, 'gradcam');
    window.tongueSetImage('imgOriginal', original);
    window.tongueSetImage('imgSegmented', segmented);
    window.tongueSetImage('imgGradcamOriginal', gradcam ? (segmented || original) : '');
    window.tongueSetImage('imgGradcam', gradcam);
    window.tongueSetImage('imgDetection', window.tongueImageSource(data, 'detection'));
    var card = document.getElementById('gradcamCard');
    if (card) card.style.display = gradcam ? 'block' : 'none';
    var hint = document.getElementById('gradcamHint');
    if (hint) {
      hint.style.display = gradcam ? 'none' : 'block';
      hint.textContent = '本次未生成解释热力图。下次分析前可勾选“生成解释热力图”，查看模型关注的区域。';
    }
  };

  // Result availability and storage are independent states. Both entry points
  // use these helpers so rejected legacy reports cannot reveal old conclusions.
  window.tongueCurrentResultRejected = false;
  var displayedReport = null;
  window.tongueClearResultState = function () {
    displayedReport = null;
    window.tongueCurrentResultRejected = false;
    ['resultState', 'persistenceBox', 'rejectedActions'].forEach(function(id) {
      var node = document.getElementById(id); if (node) node.style.display = 'none';
    });
  };
  window.tongueApplyResultState = function (data) {
    var rejected = !!data.rejected;
    window.tongueCurrentResultRejected = rejected;
    function visible(id, show, display) {
      var node = document.getElementById(id); if (node) node.style.display = show ? (display || '') : 'none';
    }
    var state = document.getElementById('resultState');
    if (state) {
      state.style.display = 'block';
      state.textContent = rejected ? '信息不足，暂不能解读本次舌象' : '舌象分析完成 · 结果仅供辅助参考';
    }
    visible('resultFeatures', !rejected);
    visible('suggestionBox', !rejected);
    ['constitutionBanner', 'analysisCard', 'adviceCard'].forEach(function(id) {
      visible(id, !rejected && !!data.health_report);
    });
    visible('rejectedActions', rejected, 'flex');
    if (rejected) {
      ['Color', 'Coated', 'Crack', 'Indent'].forEach(function(key) {
        var name = document.getElementById('r' + key); if (name) name.textContent = '暂不能判断';
        var conf = document.getElementById('c' + key); if (conf) conf.textContent = '';
        var bar = document.getElementById('b' + key); if (bar) bar.style.width = '0%';
      });
      ['cbType', 'cbDesc', 'dietAdvice', 'lifestyleAdvice', 'reviewAdvice', 'analysisGrid'].forEach(function(id) {
        var node = document.getElementById(id); if (node) node.textContent = '';
      });
      ['alertCard', 'gradcamCard', 'gradcamHint'].forEach(function(id) { visible(id, false); });
    }
  };
  window.tongueRetakeAnalysis = function () {
    if (typeof window.closeDetail === 'function') window.closeDetail();
    if (typeof window.closeModal === 'function') window.closeModal();
    if (typeof window.resetUpload === 'function' && typeof window.switchTab === 'function') {
      window.resetUpload(); window.switchTab('diagnose');
      var zone = document.getElementById('uploadZone');
      if (zone && zone.scrollIntoView) zone.scrollIntoView({ behavior: 'smooth', block: 'center' });
    } else {
      window.location.href = window.matchMedia && window.matchMedia('(max-width: 768px)').matches ? '/mobile' : '/';
    }
  };
  window.tongueConsultHistory = function (historyId, memberId) {
    if (!Number.isSafeInteger(Number(historyId)) || Number(historyId) <= 0 || !Number.isSafeInteger(Number(memberId)) || Number(memberId) <= 0) return false;
    if (typeof window.openHistoryConsult === 'function') return window.openHistoryConsult(Number(historyId), Number(memberId));
    var path = window.matchMedia && window.matchMedia('(max-width: 768px)').matches ? '/mobile' : '/';
    window.location.href = path + '?chat_member_id=' + Number(memberId) + '&chat_history_id=' + Number(historyId);
    return true;
  };
  window.tongueHistoryDetailHtml = function (record, options) {
    options = options || {};
    var e = window.tongueEscapeHtml;
    var body = '<div class="history-date" style="font-size:18px;margin-bottom:12px">' + e(record.created_at) + '</div>';
    var a4 = Number.isSafeInteger(Number(record.id)) && Number(record.id) > 0
      ? '<button type="button" class="btn-sm" onclick="tongueOpenA4Report(' + Number(record.id) + ')">生成 A4 报告</button>' : '';
    var action = !options.readOnly && Number.isSafeInteger(Number(record.id)) && Number(record.id) > 0 && Number.isSafeInteger(Number(record.member_id)) && Number(record.member_id) > 0 ?
      '<p><button type="button" class="btn-sm" data-history-consult="' + Number(record.id) + '" data-member-id="' + Number(record.member_id) + '" onclick="tongueConsultHistory(' + Number(record.id) + ',' + Number(record.member_id) + ')">围绕本次报告咨询</button>' + (a4 ? ' ' + a4 : '') + '</p>' : (a4 ? '<p>' + a4 + '</p>' : '');
    if (record.rejected) {
      return body + '<div class="suggestion-box" role="status">本次信息不足，未形成可参考的舌象结论；未纳入变化趋势。请在光线均匀、舌体完整清晰的条件下重新拍摄。</div>' +
        (options.readOnly ? '' : '<button type="button" class="btn-primary" onclick="tongueRetakeAnalysis()">重新拍摄舌照</button>') + action;
    }
    var tags = '';
    ['color', 'coated', 'crack', 'indent'].forEach(function(task) {
      if (record[task + '_name']) tags += '<span class="history-tag">' + e(record[task + '_name']) +
        (typeof record[task + '_conf'] === 'number' ? ' (' + Math.round(record[task + '_conf'] * 100) + '%)' : '') + '</span>';
    });
    body += '<div class="history-tags" style="margin-bottom:12px">' + tags + '</div>';
    if (record.constitution) body += '<p>体质倾向：' + e(record.constitution) + '</p>';
    body += '<div class="suggestion-box">' + e(record.suggestion || '暂无分析建议') + '</div>';
    var report = record.health_report || {};
    [['diet_advice', '饮食建议'], ['lifestyle_advice', '作息建议'], ['review_advice', '复查建议']].forEach(function(pair) {
      if (report[pair[0]]) body += '<p><strong>' + pair[1] + '：</strong>' + e(report[pair[0]]) + '</p>';
    });
    return body + action;
  };
  window.tongueRenderPersistence = function (data, options) {
    options = options || {};
    var member = document.getElementById('memberSelect');
    var option = member && member.options && member.selectedIndex >= 0 ? member.options[member.selectedIndex] : null;
    var memberName = options.memberName || (option && option.textContent) || '当前成员';
    var memberId = Number(data.member_id || options.memberId || 0);
    var owner = document.getElementById('resultMember');
    if (owner) owner.textContent = '本次分析对象：' + memberName;
    var id = Number(data.history_id);
    var saved = Number.isSafeInteger(id) && id > 0 && (!data.persistence_status || data.persistence_status === 'saved');
    var status = saved ? 'saved' : (data.persistence_status || 'unknown');
    if (status === 'saved' && !saved) status = 'unknown';
    var messages = {
      saved: '已保存到 ' + memberName + ' 的档案',
      failed: '本次记录保存失败。页面内容仍可查看，请下载留存，无需立即重新分析。',
      disabled: '本次未开启历史保存。请下载留存，之后不会在历史记录中显示。',
      unknown: '历史保存状态暂不能确认。请先下载留存，并在历史记录中核对。'
    };
    displayedReport = { data: data, memberName: memberName, memberId: memberId, viewedAt: new Date().toLocaleString(), storage: messages[status] || messages.unknown };
    var box = document.getElementById('persistenceBox'); if (box) box.style.display = 'block';
    var message = document.getElementById('persistenceMessage');
    if (message) message.textContent = messages[status] || messages.unknown;
    var button = document.getElementById('savedHistoryButton');
    if (button) {
      button.style.display = saved ? '' : 'none';
      button.onclick = saved && typeof options.openHistory === 'function' ? function () { options.openHistory(id, memberId); } : null;
    }
  };
  // 当前结果对应的历史记录编号：仅当已成功落库时返回，供 A4 报告页使用。
  window.tongueCurrentReportHistoryId = function () {
    if (!displayedReport || !displayedReport.data) return 0;
    var data = displayedReport.data;
    var id = Number(data.history_id);
    var saved = Number.isSafeInteger(id) && id > 0
      && (!data.persistence_status || data.persistence_status === 'saved');
    return saved ? id : 0;
  };
  // 打开 A4 报告页（仅当本次结果已落库）。返回 false 表示暂无可打开的报告。
  window.tongueOpenA4Report = function (historyId) {
    var id = Number(historyId) || (window.tongueCurrentReportHistoryId
      ? window.tongueCurrentReportHistoryId() : 0);
    if (!id) return false;
    window.open('/report?history_id=' + encodeURIComponent(id), '_blank');
    return true;
  };
  window.tongueDownloadCurrentReport = function () {
    if (!displayedReport) return false;
    var report = displayedReport, data = report.data;
    var lines = ['舌象分析记录（辅助参考）', '所属成员：' + report.memberName + '（ID ' + report.memberId + '）',
      '本次查看时间：' + report.viewedAt, '请求编号：' + (data.request_id || '未提供'), report.storage,
      '结果状态：' + (data.rejected ? '信息不足，暂不能解读' : '分析完成，仅供辅助参考')];
    if (data.rejected) {
      lines.push('本次未形成可参考结论，请在光线均匀、舌体完整清晰的条件下重新拍摄。');
    } else {
      [['color', '舌色'], ['coated', '苔色'], ['crack', '裂纹'], ['indent', '齿痕']].forEach(function(pair) {
        var item = data[pair[0]] || {};
        lines.push(pair[1] + '：' + (item.name || '未知') + (typeof item.confidence === 'number' ? '（模型置信度 ' + Math.round(item.confidence * 100) + '%）' : ''));
      });
      if (data.suggestion) lines.push('分析建议：' + data.suggestion);
      var hr = data.health_report || {};
      if (hr.constitution && hr.constitution.type) lines.push('体质倾向：' + hr.constitution.type);
      [['diet_advice', '饮食建议'], ['lifestyle_advice', '作息建议'], ['review_advice', '复查建议']].forEach(function(pair) {
        if (hr[pair[0]]) lines.push(pair[1] + '：' + hr[pair[0]]);
      });
    }
    lines.push('本记录不能替代专业人员评估。');
    var url = '';
    try {
      url = URL.createObjectURL(new Blob(['\ufeff' + lines.join('\n')], { type: 'text/plain;charset=utf-8' }));
      var link = document.createElement('a'); link.href = url; link.download = '舌象分析记录.txt';
      document.body.appendChild(link); link.click(); link.remove();
      setTimeout(function () { URL.revokeObjectURL(url); }, 1000);
      return true;
    } catch (_) {
      if (url) URL.revokeObjectURL(url);
      var message = document.getElementById('persistenceMessage');
      if (message) message.textContent += ' 当前浏览器未能下载，请保留页面或截图留存。';
      return false;
    }
  };

  window.tongueSafeSourceUrl = function (value) {
    var raw = String(value || '').trim();
    if (!/^https?:\/\//i.test(raw)) return '';
    try {
      var url = new URL(raw);
      return url.protocol === 'http:' || url.protocol === 'https:' ? url.href : '';
    } catch (error) { return ''; }
  };
  window.tongueAppendSourcesCard = function (sources, container) {
    if (!Array.isArray(sources) || !sources.length || !container) return;
    var wrap = document.createElement('div');
    wrap.className = 'sources-wrap';
    var header = document.createElement('div');
    header.className = 'sources-header';
    header.textContent = '参考来源 · ' + sources.length + ' 篇';
    wrap.appendChild(header);
    sources.forEach(function(source) {
      var s = source || {};
      var card = document.createElement('div');
      card.className = 'source-card';
      // Citation and scope remain visible when the excerpt is collapsed.
      card.style.maxHeight = 'none';
      card.style.overflow = 'visible';
      function addText(className, label, value) {
        var text = Array.isArray(value) ? value.join('、') : String(value == null ? '' : value);
        if (!text.trim()) return;
        var row = document.createElement('div');
        row.className = className;
        row.textContent = label + text;
        row.style.overflowWrap = 'anywhere';
        card.appendChild(row);
      }
      addText('source-title', '', s.title || '知识库文档');
      addText('source-summary', '', s.summary);
      var meta = [];
      if (s.category) meta.push('分类：' + s.category);
      if (s.keyword) meta.push('关键词：' + s.keyword);
      if (s.matched_terms && s.matched_terms.length) meta.push('匹配词：' + (Array.isArray(s.matched_terms) ? s.matched_terms.join('、') : s.matched_terms));
      addText('source-meta', '', meta.join(' | '));
      var sourceTypes = { literature_summary: '文献摘要', literature: '研究文献', txt: '上传 TXT', manual: '文字录入' };
      addText('source-meta', '资料类型：', typeof sourceTypes[s.source_type] === 'string' ? sourceTypes[s.source_type] : s.source_type);
      addText('source-meta', '文献引用：', s.citation);
      addText('source-meta', '资料范围：', s.evidence_scope);
      addText('source-meta', '研究限制：', s.limitations);
      addText('source-meta', '检索提示：', s.retrieval_note);
      var sourceUrl = window.tongueSafeSourceUrl(s.source_url);
      if (sourceUrl) {
        var link = document.createElement('a');
        link.className = 'source-expand-btn';
        link.textContent = '查看原文来源';
        link.setAttribute('href', sourceUrl);
        link.setAttribute('target', '_blank');
        link.setAttribute('rel', 'noopener noreferrer');
        card.appendChild(link);
      }
      var text = String(s.excerpt || '');
      if (text) {
        var excerptWrap = document.createElement('div');
        excerptWrap.className = 'source-excerpt-wrap';
        var excerpt = document.createElement('div');
        excerpt.className = text.length > 100 ? 'source-excerpt collapsed' : 'source-excerpt';
        excerpt.textContent = text;
        excerptWrap.appendChild(excerpt);
        if (text.length > 100) {
          var button = document.createElement('button');
          button.className = 'source-expand-btn';
          button.type = 'button';
          button.textContent = '展开摘录';
          button.onclick = function() {
            var collapsed = excerpt.classList.contains('collapsed');
            if (collapsed) excerpt.classList.remove('collapsed');
            else excerpt.classList.add('collapsed');
            button.textContent = collapsed ? '收起摘录' : '展开摘录';
          };
          excerptWrap.appendChild(button);
        }
        card.appendChild(excerptWrap);
      }
      wrap.appendChild(card);
    });
    container.appendChild(wrap);
    container.scrollTop = container.scrollHeight;
  };

  var deletingKnowledgeDocs = Object.create(null);
  window.tongueDeleteKnowledgeDoc = function (id, options) {
    options = options || {};
    var notify = typeof options.notify === 'function' ? options.notify : function () {};
    id = Number(id);
    if (!Number.isSafeInteger(id) || id <= 0) {
      notify('文档编号无效，请刷新列表后重试');
      return Promise.resolve(false);
    }
    if (deletingKnowledgeDocs[id]) return Promise.resolve(false);
    var button = options.button;
    var card = button && button.closest ? button.closest('.kb-item') : null;
    var titleNode = card && card.querySelector('.kb-item-title');
    var title = titleNode ? titleNode.textContent : '该文献';
    if (!window.confirm('确定删除《' + title + '》？\n删除后无法恢复，后续 AI 问答将不再检索这篇文献。')) {
      return Promise.resolve(false);
    }
    deletingKnowledgeDocs[id] = true;
    var previousText = button ? button.textContent : '';
    if (button) { button.disabled = true; button.textContent = '删除中…'; }
    function errorMessage(payload, status) {
      if (status === 401) return '登录已过期，请重新登录后重试';
      if (status === 403) return '当前账号没有删除文档的权限';
      if (payload && typeof payload.detail === 'string') return payload.detail;
      if (payload && typeof payload.message === 'string') return payload.message;
      if (status >= 500) return '删除失败，服务暂时不可用，请稍后重试';
      return '删除失败，请刷新列表后重试';
    }
    return fetch('/api/v1/knowledge/docs/' + id, { method: 'DELETE' }).then(function (response) {
      return response.json().catch(function () {
        throw new Error(response.ok ? '服务响应异常，请刷新列表核对文献' : errorMessage(null, response.status));
      }).then(function (payload) {
        var alreadyDeleted = response.status === 404 && payload && payload.detail === '文档不存在';
        if (!alreadyDeleted && (!response.ok || !payload || payload.code !== 0)) {
          throw new Error(errorMessage(payload, response.status));
        }
        notify(alreadyDeleted ? '文献已不存在，列表已刷新' : '文献已删除');
        if (typeof options.onDeleted === 'function') options.onDeleted();
        return true;
      });
    }).catch(function (error) {
      notify(error.name === 'TypeError' ? '连接服务失败，请检查网络后重试删除' : (error.message || '删除失败，请重试'));
      return false;
    }).finally(function () {
      delete deletingKnowledgeDocs[id];
      if (button) { button.disabled = false; button.textContent = previousText; }
    });
  };

  // Both page variants share cancellation, validation and save state so an old
  // upload/edit response cannot close or overwrite a newly opened editor.
  window.tongueCreateKnowledgeEditor = function (options) {
    var generation = 0;
    var controller = null;
    var busy = false;
    var mode = 'upload';
    var selectedFile = null;
    var automaticTitle = '';
    var titleEdited = false;
    var editLoaded = true;
    var maxSize = 5 * 1024 * 1024;
    function get(id) { return document.getElementById(id); }
    function setError(message) {
      get('kbEditorError').textContent = message || '';
      get('kbEditorError').style.display = message ? 'block' : 'none';
    }
    function applyMode() {
      var editing = !!get('kbEditId').value;
      var upload = !editing && mode === 'upload';
      get('kbCreateModeRow').style.display = editing ? 'none' : 'block';
      get('kbUploadGroup').style.display = upload ? 'block' : 'none';
      get('kbContentGroup').style.display = upload ? 'none' : 'block';
      get('kbTitleLabel').textContent = upload ? '标题（可选，默认使用文件名）' : '标题';
      get('kbModeUpload').setAttribute('aria-pressed', String(upload));
      get('kbModeText').setAttribute('aria-pressed', String(!upload));
      get('kbModeUpload').style.fontWeight = upload ? '700' : '400';
      get('kbModeText').style.fontWeight = upload ? '400' : '700';
      get('kbSaveButton').textContent = busy ? (editing ? '加载或保存中...' : '提交中...') : (upload ? '上传文档' : '保存');
    }
    function setBusy(value, label) {
      busy = value;
      ['kbInputFile', 'kbInputTitle', 'kbInputCategory', 'kbInputContent', 'kbInputTags', 'kbModeUpload', 'kbModeText'].forEach(function(id) {
        get(id).disabled = value;
      });
      get('kbSaveButton').disabled = value || (!!get('kbEditId').value && !editLoaded);
      applyMode();
      if (value && label) get('kbSaveButton').textContent = label;
    }
    function cancelPending() {
      generation += 1;
      if (controller) controller.abort();
      controller = null;
    }
    function reset() {
      cancelPending();
      selectedFile = null;
      automaticTitle = '';
      titleEdited = false;
      editLoaded = true;
      mode = 'upload';
      ['kbEditId', 'kbInputTitle', 'kbInputCategory', 'kbInputContent', 'kbInputTags', 'kbInputFile'].forEach(function(id) { get(id).value = ''; });
      get('kbFileHint').textContent = '支持 UTF-8 / GBK 编码的 TXT 文件，最大 5 MB。';
      setError('');
      setBusy(false);
    }
    function errorMessage(payload, status, url) {
      payload = payload || {};
      if (url === '/api/v1/knowledge/docs/upload' && (status === 404 || status === 405)) return '当前服务尚未启用 TXT 上传。请更新服务后重试，或切换“文字输入”添加内容。';
      if (status === 401) return '登录已过期，请重新登录后重试';
      if (typeof payload.detail === 'string') return payload.detail;
      if (Array.isArray(payload.detail)) return payload.detail.map(function(item) { return typeof item === 'string' ? item : ((item && item.msg) || '提交数据无效'); }).join('；');
      if (payload.message) return payload.message;
      if (status === 413) return '文件过大，最大支持 5 MB';
      if (status === 403) return '当前账号没有添加文档的权限';
      if (status >= 500) return '服务暂时无法处理文档，请稍后重试';
      return '操作失败，请重试';
    }
    function request(url, init) {
      controller = typeof AbortController === 'function' ? new AbortController() : null;
      if (controller) init.signal = controller.signal;
      return fetch(url, init).then(function(response) {
        return response.json().catch(function() {
          if (!response.ok) throw new Error(errorMessage(null, response.status, url));
          throw new Error('服务响应异常，请重试');
        }).then(function(payload) {
          if (!response.ok || !payload || payload.code !== 0) throw new Error(errorMessage(payload, response.status, url));
          return payload;
        });
      }).catch(function(error) {
        if (error.name === 'TypeError') throw new Error('连接服务失败，请检查网络后重试');
        throw error;
      });
    }
    function show() {
      reset();
      get('kbEditorTitle').textContent = '添加知识';
      get('kbEditorOverlay').classList.add('active');
    }
    function close() {
      get('kbEditorOverlay').classList.remove('active');
      reset();
    }
    function setMode(value) {
      if (busy || get('kbEditId').value) return;
      mode = value === 'text' ? 'text' : 'upload';
      setError('');
      applyMode();
    }
    function fileChanged() {
      if (busy) return;
      selectedFile = null;
      setError('');
      get('kbFileHint').textContent = '支持 UTF-8 / GBK 编码的 TXT 文件，最大 5 MB。';
      var file = get('kbInputFile').files && get('kbInputFile').files[0];
      if (!file) return;
      if (!/\.txt$/i.test(file.name)) { get('kbInputFile').value = ''; setError('请选择 .TXT 文本文件'); return; }
      if (file.size > maxSize) { get('kbInputFile').value = ''; setError('文件过大，最大支持 5 MB'); return; }
      if (!file.size) { get('kbInputFile').value = ''; setError('文件为空，请选择有内容的 TXT 文件'); return; }
      selectedFile = file;
      var title = get('kbInputTitle');
      var nextTitle = file.name.replace(/\.txt$/i, '');
      if (!title.value.trim() || (!titleEdited && title.value === automaticTitle)) title.value = nextTitle;
      automaticTitle = nextTitle;
      get('kbFileHint').textContent = '已选择：' + file.name + ' · ' + Math.max(1, Math.ceil(file.size / 1024)) + ' KB。点击“上传文档”保存到知识库。';
    }
    function edit(id) {
      show();
      get('kbEditId').value = id;
      mode = 'text';
      editLoaded = false;
      get('kbEditorTitle').textContent = '编辑知识';
      setBusy(true, '加载中...');
      var ownGeneration = ++generation;
      return request('/api/v1/knowledge/docs/' + id, { method: 'GET' }).then(function(payload) {
        if (ownGeneration !== generation) return;
        var data = payload.data;
        if (!data) throw new Error('文档加载失败，请重试');
        get('kbInputTitle').value = data.title || '';
        get('kbInputCategory').value = data.category || '';
        get('kbInputContent').value = data.content || '';
        get('kbInputTags').value = data.tags || '';
        editLoaded = true;
      }).catch(function(error) {
        if (ownGeneration === generation) setError(error.message || '文档加载失败，请重试');
      }).finally(function() {
        if (ownGeneration !== generation) return;
        controller = null;
        setBusy(false);
      });
    }
    function save() {
      if (busy) return Promise.resolve();
      setError('');
      var id = get('kbEditId').value;
      var title = get('kbInputTitle').value.trim();
      var category = get('kbInputCategory').value.trim() || 'general';
      var tags = get('kbInputTags').value.trim();
      var upload = !id && mode === 'upload';
      var url, init;
      if (id && !editLoaded) { setError('原文尚未加载，请重新打开文档后再保存'); return Promise.resolve(); }
      if (upload) {
        // Read FileList again for mobile pickers and restored pages that may
        // populate the native input without dispatching a change event.
        var currentFile = get('kbInputFile').files && get('kbInputFile').files[0];
        if (currentFile !== selectedFile) fileChanged();
        if (!selectedFile) { setError('请先选择 TXT 文件'); return Promise.resolve(); }
        title = get('kbInputTitle').value.trim();
        var form = new FormData();
        form.append('file', selectedFile);
        form.append('title', title);
        form.append('category', category);
        form.append('tags', tags);
        url = '/api/v1/knowledge/docs/upload';
        init = { method: 'POST', body: form };
      } else {
        var content = get('kbInputContent').value.trim();
        if (!title) { setError('请输入标题'); return Promise.resolve(); }
        if (!content) { setError('请输入内容'); return Promise.resolve(); }
        url = id ? '/api/v1/knowledge/docs/' + id : '/api/v1/knowledge/docs';
        init = { method: id ? 'PUT' : 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ title: title, content: content, category: category, tags: tags }) };
      }
      var ownGeneration = ++generation;
      setBusy(true, upload ? '上传中...' : '保存中...');
      return request(url, init).then(function() {
        if (ownGeneration !== generation) return;
        close();
        options.notify(upload ? '已上传' : (id ? '已更新' : '已添加'));
        options.onSaved();
      }).catch(function(error) {
        if (ownGeneration === generation) setError(error.message || '网络连接失败，请重试');
      }).finally(function() {
        if (ownGeneration !== generation) return;
        controller = null;
        setBusy(false);
      });
    }
    return { show: show, close: close, edit: edit, save: save, setMode: setMode, fileChanged: fileChanged, titleChanged: function() { titleEdited = true; } };
  };
})();
