"""Real-browser smoke checks with synthetic routes only; no live server/account."""
import io,json,mimetypes
from pathlib import Path
from urllib.parse import parse_qs, urlparse
from PIL import Image
from playwright.sync_api import sync_playwright, expect

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/interaction_fixes_20261030/browser'
ORIGIN='http://ux-review.test'

def payload(saved='saved',rejected=False):
    analysis={'title':'合成观察','summary':'合成数据，仅用于页面验证','detail':'无真实用户数据','severity':'normal'}
    return {'code':0,'data':{
        'member_id':1,'history_id':12 if saved=='saved' else None,'request_id':'synthetic-request',
        'persistence_status':saved,'persistence_message':{'saved':'分析记录已保存，可在历史记录中查看。','failed':'本次分析已完成，但历史记录未保存成功。','disabled':'本次分析未保存到历史记录。'}[saved],
        **{t:{'name':'合成特征','name_raw':'normal' if t in ('crack','indent') else 'red' if t=='color' else 'white','confidence':.8} for t in ('color','coated','crack','indent')},
        'suggestion':'本次信息不足，请重新拍摄清晰照片。' if rejected else '合成报告，仅用于页面验证。',
        'rejected':rejected,'warnings':[],'image_url':'/uploads/fixture.png','segmented_image_url':'/uploads/fixture.png',
        'health_report':{'constitution':{'type':'不应显示的旧推断' if rejected else '合成报告体质','description':'合成说明'},
            **{t+'_analysis':dict(analysis) for t in ('color','coated','crack','indent')},
            'diet_advice':'不应显示的旧饮食' if rejected else '合成饮食说明','lifestyle_advice':'合成作息说明','review_advice':'重新拍摄'},
    }}

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    photo=io.BytesIO();Image.new('RGB',(360,420),(180,120,130)).save(photo,format='PNG');photo=photo.getvalue()
    results=[]
    with sync_playwright() as p:
        browser=p.chromium.launch(headless=True)
        for variant,path,size in [('desktop','/',{'width':1366,'height':900}),('mobile','/mobile',{'width':390,'height':844})]:
            context=browser.new_context(viewport=size)
            context.add_init_script("localStorage.setItem('tongue_token','e30.eyJyb2xlIjoidXNlciJ9.fixture');sessionStorage.setItem('currentMemberId','1');sessionStorage.setItem('splashShown','1');")
            state={'saved':'saved','rejected':False};errors=[];requests=[]
            def route_handler(route):
                request=route.request;url=urlparse(request.url);u=url.path;requests.append(u+('?' + url.query if url.query else ''))
                if url.netloc!='ux-review.test':return route.abort()
                if u in ('/','/mobile','/auth.js') or u.startswith('/static/'):
                    local=ROOT/'web'/({'/':'desktop.html','/mobile':'app.html','/auth.js':'auth.js'}.get(u,u.removeprefix('/')))
                    if local.is_file():return route.fulfill(body=local.read_bytes(),content_type=mimetypes.guess_type(local.name)[0] or 'application/octet-stream')
                if u.startswith('/uploads/'):return route.fulfill(body=photo,content_type='image/png')
                if u=='/api/v1/tongue/analyze':data=payload(state['saved'],state['rejected'])
                elif u=='/api/v1/members':data={'code':0,'data':[{'id':1,'name':'演示成员甲','record_count':601},{'id':2,'name':'演示成员乙','record_count':0}]}
                elif u=='/api/v1/history/stats':
                    member_id=parse_qs(url.query).get('member_id',[None])[0]
                    data={'code':0,'data':{'total_records':601 if member_id!='2' else 0,'usable_records':600 if member_id!='2' else 0,'rejected_records':1 if member_id!='2' else 0,'latest_record':{'id':12,'member_id':1,'created_at':'2026-10-30 12:00:00','constitution':'合成体质','rejected':False} if member_id!='2' else None,'scope':'member' if member_id else 'account','member_id':int(member_id) if member_id else None,'includes_archived_members':not bool(member_id)}}
                elif u=='/api/v1/history':data={'code':0,'data':[{'id':12,'member_id':1,'created_at':'2026-10-30 12:00:00','color_name':'合成特征','constitution':'合成体质','rejected':False}]}
                elif u=='/api/v1/history/12':data={'code':0,'data':{**payload()['data'],'id':12,'created_at':'2026-10-30 12:00:00','constitution':'合成报告体质'}}
                elif u=='/api/v1/auth/consent/status':data={'code':0,'data':{'has_consent':True,'require_user_consent':False,'version':'1.0'}}
                elif u=='/api/v1/auth/me':data={'code':0,'data':{'username':'fixture','nickname':'演示账号','role':'user'}}
                elif u=='/api/v1/health':data={'code':0,'data':{'ready':True,'device':'fixture','models_loaded':True,'checks':{},'llm_available':False}}
                else:data={'code':0,'data':[]}
                return route.fulfill(json=data)
            context.route('**/*',route_handler)
            page=context.new_page();page.on('pageerror',lambda exc:errors.append(str(exc)))
            page.goto(ORIGIN+path,wait_until='networkidle')
            page.wait_for_function("document.getElementById('memberSelect').value === '1'")
            count_id='dashStatCount' if variant=='desktop' else 'summaryCount'
            expect(page.locator('#'+count_id)).to_have_text('601')
            if variant=='desktop':assert page.locator('#gaugeValue').count()==0
            page.evaluate("switchTab('diagnose')")
            def analyze():
                page.locator('#galleryInput').set_input_files({'name':'synthetic.png','mimeType':'image/png','buffer':photo})
                expect(page.locator('#btnAnalyze')).to_be_enabled()
                page.locator('#btnAnalyze').click()
                page.wait_for_function("!document.getElementById('btnAnalyze').disabled && !document.getElementById('loadingBar').classList.contains('active')")
            analyze()
            expect(page.get_by_text('合成报告体质',exact=True)).to_be_visible()
            assert '已保存' in page.locator('#persistenceMessage').inner_text()
            if variant=='mobile':
                page.emulate_media(media='print')
                expect(page.locator('#results')).to_be_visible()
                expect(page.locator('#resultMember')).to_contain_text('演示成员甲')
                page.emulate_media(media='screen')
            page.screenshot(path=str(OUT/(variant+'_saved.png')),full_page=True,animations='disabled')
            page.locator('#savedHistoryButton').click()
            expect(page.locator('#detailModal')).to_have_class('detail-modal active')
            expect(page.locator('#detailBody')).to_contain_text('合成报告体质')
            page.evaluate("closeDetail();switchTab('diagnose')")
            # A different member cannot silently reuse the selected image.
            page.locator('#memberSelect').select_option('2')
            assert page.evaluate('selectedFile === null')
            expect(page.locator('#btnAnalyze')).to_be_disabled()
            if variant=='mobile':
                page.emulate_media(media='print')
                expect(page.locator('#results')).to_be_hidden()
                expect(page.get_by_text('合成报告体质',exact=True)).to_be_hidden()
                page.emulate_media(media='screen')
            page.locator('#memberSelect').select_option('1')
            state.update(saved='failed',rejected=True);analyze()
            body=page.locator('body').inner_text()
            assert '不应显示的旧推断' not in body and '不应显示的旧饮食' not in body
            assert '保存失败' in page.locator('#persistenceMessage').inner_text()
            assert '重新拍摄' in body or '重拍' in body
            if variant=='mobile':
                page.emulate_media(media='print')
                expect(page.locator('#results')).to_be_visible()
                expect(page.locator('#constitutionBanner')).to_be_hidden()
                expect(page.locator('#analysisCard')).to_be_hidden()
                expect(page.locator('#adviceCard')).to_be_hidden()
                page.emulate_media(media='screen')
            with page.expect_download() as download:
                page.get_by_role('button',name='下载本次记录 TXT',exact=True).click()
            downloaded=Path(download.value.path()).read_text(encoding='utf-8-sig')
            assert '不应显示的旧推断' not in downloaded and '不应显示的旧饮食' not in downloaded
            assert '信息不足' in downloaded and '演示成员甲' in downloaded
            page.screenshot(path=str(OUT/(variant+'_rejected_unsaved.png')),full_page=True,animations='disabled')
            state.update(saved='disabled',rejected=False);analyze()
            expect(page.get_by_text('合成报告体质',exact=True)).to_be_visible()
            assert '未开启历史保存' in page.locator('#persistenceMessage').inner_text()
            if variant=='mobile':
                page.emulate_media(media='print')
                expect(page.get_by_text('合成报告体质',exact=True)).to_be_visible()
                page.emulate_media(media='screen')
            page.screenshot(path=str(OUT/(variant+'_disabled.png')),full_page=True,animations='disabled')
            assert not errors,errors
            assert not any('limit=999' in u for u in requests)
            checks=['aggregate count above 500','saved result and history link','member-photo reset','rejected legacy report hidden','unsaved message and download','normal report restored','no page errors']
            if variant=='mobile':checks.append('print respects reset, rejection and normal recovery')
            results.append({'page':variant,'checks':checks,'requests':len(requests)})
            context.close()
        browser.close()
    (OUT/'summary.json').write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(results))

if __name__=='__main__':main()
