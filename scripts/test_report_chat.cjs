// Real report-selection and socket handlers with synthetic members/reports only.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const root = path.resolve(__dirname, '..');
const read = name => fs.readFileSync(path.join(root, name), 'utf8');
const tick = () => new Promise(resolve => setImmediate(resolve));
function extract(source, name) {
  const start = source.indexOf('function ' + name + '(');
  assert.ok(start >= 0, name);
  const end = source.indexOf('\nfunction ', start + 10);
  return source.slice(start, end < 0 ? undefined : end);
}
function harness(file) {
  const nodes = new Map(), sockets = [], notices = [], tokens = [], questions = [];
  function node() {
    return {textContent:'', value:'', style:{}, options:[], classList:{add(){},remove(){}}, querySelector(){return null;},
      appendChild(child){this.options.push(child);}, get selectedIndex(){return this.options.findIndex(option=>String(option.value)===String(this.value));}};
  }
  const get = id => { if (!nodes.has(id)) nodes.set(id,node()); return nodes.get(id); };
  class Socket {
    static OPEN=1; static CONNECTING=0;
    constructor(){this.readyState=0;this.sent=[];sockets.push(this);}
    open(){this.readyState=1;this.onopen?.();}
    send(value){this.sent.push(JSON.parse(value));}
    close(){this.readyState=3;this.onclose?.();}
    receive(data){this.onmessage?.({data:JSON.stringify(data)});}
  }
  const scope = { console, Number, URLSearchParams, WebSocket:Socket, currentMemberId:1, memberVersion:0, chatWs:null, chatCtx:{}, lastDiagnosis:null, currentBotMsg:null,
    document:{getElementById:get,createElement:node,querySelector:()=>({id:'page-chat'})},
    location:{protocol:'http:',host:'fixture.test',pathname:'/',search:''},
    showToast:(...args)=>notices.push(args),closeDetail(){}, addMsgUser:value=>questions.push(value),
    addMsgBotStart(){},appendMsgBot:value=>tokens.push(value),addSourcesCard(){},finalizeMsgBot(){},
    addAgentPanel(){},updateAgentStep(){},setTimeout(){},
    fetch:url=>Promise.resolve({ok:true,json:()=>Promise.resolve(url==='/api/v1/members'?{code:0,data:[{id:1,name:'成员甲',is_active:1},{id:2,name:'成员乙',is_active:1}]}:{code:0,data:{id:Number(url.split('/').pop()),member_id:1,created_at:'2026-10-29 09:00:00',rejected:0}})}) };
  scope.window=scope;
  vm.createContext(scope);vm.runInContext(read('web/static/js/frontend.js'),scope);vm.runInContext(read('web/static/js/report-chat.js'),scope);
  scope.changeMember=id=>{if(id!==scope.currentMemberId){scope.currentMemberId=id;scope.memberVersion++;scope.lastDiagnosis=null;scope.tongueReportChat.reset('auto');scope.resetReportChatConnection();}};
  scope.switchTab=name=>{if(name==='chat')scope.initChat();};
  const source=read(file);
  for(const name of ['initChat','sendChatContext','resetReportChatConnection','reportChatBridge','openHistoryConsult','useLatestChatReport','updateChatContext','sendMessage'])vm.runInContext(extract(source,name),scope);
  return {scope,get,sockets,notices,tokens,questions};
}
async function check(file) {
  const t=harness(file),s=t.scope;
  await s.openHistoryConsult(41,1);
  assert.equal(s.lastDiagnosis.history_id,41);assert.equal(t.sockets.length,1);
  let socket=t.sockets.at(-1);socket.open();
  assert.equal(socket.sent[0].data.diagnosis.history_id,41);
  assert.equal(socket.sent.filter(x=>x.message).length,0,'selection never sends a question');
  t.get('chatInput').value='解释这份报告';s.sendMessage();
  assert.equal(socket.sent.length,1,'no question before report acknowledgment');
  socket.receive({type:'context_updated',data:{member_id:1,member_name:'成员甲',history_id:41,created_at:'2026-10-29 09:00:00',rejected:false}});
  assert.match(t.get('chatReportBindingText').textContent,/成员甲.*2026-10-29/);
  s.sendMessage();assert.equal(socket.sent.at(-1).message,'解释这份报告');
  // Deletion or archiving can invalidate an already acknowledged context.
  socket.receive({type:'error',content:'临时生成失败',context_invalid:false});
  assert.equal(s.tongueReportChat.state.ready,true,'ordinary model errors preserve a valid report binding');
  socket.receive({type:'error',content:'报告已删除，请重新选择',context_invalid:true});
  assert.equal(s.tongueReportChat.state.ready,false);
  assert.match(t.get('chatReportBindingText').textContent,/未绑定报告.*报告已删除/);
  const sentBeforeInvalid=socket.sent.length;
  t.get('chatInput').value='保留待发送问题';s.sendMessage();
  assert.equal(socket.sent.length,sentBeforeInvalid,'invalidated acknowledged context blocks further questions');
  assert.equal(t.get('chatInput').value,'保留待发送问题');
  await s.openHistoryConsult(41,1);socket=t.sockets.at(-1);socket.open();
  socket.receive({type:'context_updated',data:{member_id:1,member_name:'成员甲',history_id:41,created_at:'2026-10-29 09:00:00',rejected:false}});
  assert.equal(s.tongueReportChat.state.ready,true,'a fresh valid selection restores the acknowledgment gate');
  const staleHandler=socket.onmessage;
  const previousTokens=t.tokens.slice();
  t.get('chatMessages').textContent='前一报告对话';await s.openHistoryConsult(42,1);
  assert.equal(t.get('chatMessages').textContent,'');
  staleHandler({data:JSON.stringify({type:'token',content:'不应出现的旧响应'})});
  assert.deepEqual(t.tokens,previousTokens,'old stream cannot reach the selected report');
  socket=t.sockets.at(-1);socket.open();
  socket.receive({type:'context_updated',data:{member_id:1,member_name:'成员甲',history_id:99,created_at:'wrong',rejected:false}});
  assert.equal(s.tongueReportChat.state.ready,false,'mismatched report ack cannot silently bind latest');
  assert.match(t.get('chatReportBindingText').textContent,/未绑定报告/);
  t.get('chatInput').value='不可发送';s.sendMessage();assert.equal(socket.sent.length,1);
  await s.openHistoryConsult(43,1);socket=t.sockets.at(-1);socket.open();
  socket.receive({type:'context_updated',data:{member_id:1,member_name:'成员甲',history_id:43,created_at:'2026-10-28',rejected:true}});
  assert.match(t.get('chatReportBindingText').textContent,/信息不足.*拍照/);
  socket.close();s.initChat();socket=t.sockets.at(-1);socket.open();
  assert.equal(socket.sent[0].data.diagnosis.history_id,43,'reconnection retains the explicit report');
  s.useLatestChatReport();socket=t.sockets.at(-1);socket.open();
  assert.equal(socket.sent[0].data.diagnosis,undefined,'return to latest removes explicit selection');
  socket.receive({type:'context_updated',data:{member_id:1,member_name:'成员甲',history_id:null,created_at:null,rejected:false}});
  assert.match(t.get('chatReportBindingText').textContent,/暂无已保存报告/);
  // A forged member/report link and archived member cannot fall back to latest.
  await s.openHistoryConsult(44,2);assert.equal(s.tongueReportChat.state.blocked,true);assert.equal(s.currentMemberId,1);
  await s.openHistoryConsult(44,3);assert.equal(s.tongueReportChat.state.blocked,true);
  const before=t.sockets.length;await s.openHistoryConsult(-1,1);assert.equal(t.sockets.length,before);
  s.changeMember(2);assert.equal(s.lastDiagnosis,null);assert.equal(s.tongueReportChat.state.mode,'auto');
  // Changing members while the detail is loading discards that response.
  const pending=[];s.fetch=()=>new Promise(resolve=>pending.push(data=>resolve({ok:true,json:()=>Promise.resolve(data)})));
  const selection=s.openHistoryConsult(41,1);s.changeMember(1);
  pending[0]({code:0,data:[{id:1,name:'成员甲'}]});pending[1]({code:0,data:{id:41,member_id:1}});await selection;
  assert.equal(s.lastDiagnosis,null);assert.equal(s.tongueReportChat.state.mode,'auto');
  const html=s.tongueHistoryDetailHtml({id:41,member_id:1,created_at:'今天',rejected:1,constitution:'旧体质'});
  assert.match(html,/data-history-consult="41"/);assert.ok(!html.includes('旧体质'));
  assert.ok(!s.tongueHistoryDetailHtml({id:41,member_id:1,rejected:1},{readOnly:true}).includes('onclick='));
  s.openHistoryConsult=undefined;s.matchMedia=()=>({matches:true});s.tongueConsultHistory(41,1);
  assert.equal(s.location.href,'/mobile?chat_member_id=1&chat_history_id=41');
  const link=harness(file);
  link.scope.location.search='?chat_member_id=1&chat_history_id=41';
  link.scope.tongueReportChat.deepLink(link.scope.reportChatBridge());await tick();await tick();
  assert.equal(link.scope.lastDiagnosis.history_id,41,'a deep link is fetched and verified before binding');
  assert.equal(link.sockets.at(-1).sent.length,0,'a deep link never sends a question');
  // The actual member-switch functions must synchronize every visible selector
  // when a verified link selects another member programmatically.
  const cross=harness(file), c=cross.scope, source=read(file);
  Object.assign(c,{resetProfileForm(){},resetUpload(){},refreshCurrentMemberPage(){},activeAnalyzeXhr:null,selectedFile:null,sessionStorage:{setItem(){}}});
  for(const name of ['changeMember',file.endsWith('app.js')?'syncMemberSelects':'syncPageMemberSelect'])vm.runInContext(extract(source,name),c);
  cross.get('memberSelect').options=[{value:1,textContent:'成员甲'},{value:2,textContent:'成员乙'}];cross.get('memberSelect').value='1';
  c.fetch=url=>Promise.resolve({ok:true,json:()=>Promise.resolve(url==='/api/v1/members'?{code:0,data:[{id:1,name:'成员甲'},{id:2,name:'成员乙'}]}:{code:0,data:{id:85,member_id:2,created_at:'2026-10-29'}})});
  await c.openHistoryConsult(85,2);
  assert.equal(c.currentMemberId,2);assert.equal(c.lastDiagnosis.member_id,2);
  const selectors=file.endsWith('app.js')?['memberSelect','memberSelectHistory','memberSelectProfile']:['memberSelect','historyMemberSelect','profileMemberSelect'];
  for(const id of selectors)assert.equal(String(cross.get(id).value),'2',file+': '+id+' follows the report member');
  c.tongueRenderPersistence({member_id:2,history_id:85,persistence_status:'saved'});
  assert.match(cross.get('resultMember').textContent,/成员乙/,'the next result owner label agrees with its member ID');
  cross.get('memberSelect').value='1';c.changeMember(2);
  for(const id of selectors)assert.equal(String(cross.get(id).value),'2','same-member synchronization repairs a stale selector');
  console.log(file+': report binding, acknowledgment gate, reconnect, old-stream isolation, latest mode, denied/stale links and rejection passed');
}
(async()=>{for(const file of ['web/desktop.html','web/static/js/app.js'])await check(file);})().catch(error=>{console.error(error);process.exitCode=1;});
