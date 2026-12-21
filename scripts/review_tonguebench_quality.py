"""External research-data grouping and disagreement triage; never train."""
import sys, json, hashlib, io, zipfile, sqlite3, html
from pathlib import Path
from collections import defaultdict, Counter
import numpy as np
from PIL import Image, ImageOps, ImageFilter
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.multitask.model import create_multitask_model
from src.multitask.prediction import TASK_THRESHOLDS
from src.utils.training_manifest import load_training_checkpoint
from src.utils.transforms import get_multitask_predict_transform
OUT=ROOT/'outputs/tonguebench_quality_20261030'
SRC=ROOT/'outputs/public_dataset_intake_20261030'

def dhash(im):
    a=np.asarray(im.convert('L').resize((9,8)),dtype=np.int16)
    return int(''.join('1' if x else '0' for x in (a[:,1:]>a[:,:-1]).flat),2)

def main():
    OUT.mkdir(exist_ok=True);(OUT/'thumbnails').mkdir(exist_ok=True)
    torch.set_num_threads(4)
    weights=ROOT/'weights/multitask/best_multitask_recovery_20261029_s7.pth'
    digest=hashlib.sha256(weights.read_bytes()).hexdigest()
    device='cuda:0' if torch.cuda.is_available() else 'cpu'
    checkpoint=load_training_checkpoint(weights,map_location=device)
    model=create_multitask_model().to(device)
    model.load_state_dict(checkpoint['model_state_dict']);model.eval()
    transform=get_multitask_predict_transform(checkpoint['img_size'])
    labels={r['image_name']:r['source_labels'] for r in json.loads((SRC/'source_annotations.json').read_text(encoding='utf-8'))}
    known=defaultdict(set)
    for task in ('classification','detection','segmentation'):
        manifest=json.loads((ROOT/f'outputs/training_data_v3/{task}.json').read_text(encoding='utf-8'))
        for split,rows in manifest['partitions'].items():
            for row in rows:known[row['pixel_sha256']].add(task+':'+split)
    rows=[]
    cache=OUT/'scan.json'
    if cache.exists():
        saved=json.loads(cache.read_text(encoding='utf-8'))
        assert saved['weights_sha256']==digest
        rows=saved['rows']
    else:
        with zipfile.ZipFile(SRC/'TongueBench Dataset.zip') as z:
            names=sorted(n for n in z.namelist() if n.lower().endswith('.jpg'))
            for start in range(0,len(names),16):
                batch=[]; items=[]
                for name in names[start:start+16]:
                    raw=z.read(name)
                    with Image.open(io.BytesIO(raw)) as source:
                        im=ImageOps.exif_transpose(source).convert('RGB')
                        pixel=hashlib.sha256(str(im.size).encode()+im.tobytes()).hexdigest()
                        w,h=im.size
                        gray=im.convert('L').resize((256,256))
                        a=np.asarray(gray,dtype=np.float32)
                        lap=-4*a[1:-1,1:-1]+a[:-2,1:-1]+a[2:,1:-1]+a[1:-1,:-2]+a[1:-1,2:]
                        # Screening signals only: never assert medical image usability.
                        flags=[]
                        if min(w,h)<256:flags.append('low_resolution')
                        if float(a.std())<12:flags.append('low_contrast_review')
                        if float(lap.var())<12:flags.append('low_detail_review')
                        small=im.copy();small.thumbnail((320,320));small.save(OUT/'thumbnails'/Path(name).name,quality=85)
                        crop=im.crop((int(w*.05),int(h*.05),int(w*.95),int(h*.95)))
                        hashes=[dhash(im),dhash(ImageOps.mirror(im)),dhash(crop)]
                        items.append({'name':Path(name).name,'member':name,'sha256':hashlib.sha256(raw).hexdigest(),'pixel_sha256':pixel,'hashes':hashes,'width':w,'height':h,'quality_flags':flags,'laplacian_variance':float(lap.var()),'existing_pixel_matches':sorted(known.get(pixel,set())),'source':labels[Path(name).name]})
                        batch.append(transform(im))
                with torch.inference_mode():
                    x=torch.stack(batch).to(device);pred=model(x);flip=model(torch.flip(x,dims=[3]))
                    for task in ('indent','crack'):
                        p=((pred[task].softmax(-1)+flip[task].softmax(-1))*.5)[:,0].cpu().tolist()
                        for item,value in zip(items,p):item[task+'_probability']=value
                rows.extend(items)
                if start%160==0:print('External photos checked',len(rows),'/',len(names),flush=True)
        cache.write_text(json.dumps({'weights_sha256':digest,'checkpoint_epoch':checkpoint['epoch']+1,'rows':rows},ensure_ascii=False),encoding='utf-8')
    parent=list(range(len(rows)))
    def root(x):
        while parent[x]!=x:parent[x]=parent[parent[x]];x=parent[x]
        return x
    def join(a,b):
        a,b=root(a),root(b)
        if a!=b:parent[max(a,b)]=min(a,b)
    edges=[]
    for i,r in enumerate(rows):
        for j in range(i):
            q=rows[j]
            exact=r['pixel_sha256']==q['pixel_sha256']
            # Candidate linkage, not identity confirmation; require two matching views.
            distances=[(a^b).bit_count() for a,b in zip(r['hashes'],q['hashes'])]
            mirrored=[(r['hashes'][0]^q['hashes'][1]).bit_count(),(r['hashes'][1]^q['hashes'][0]).bit_count()]
            near=sum(d<=4 for d in distances)>=2 or max(mirrored)<=4
            if exact or near:
                join(i,j);edges.append({'a':r['name'],'b':q['name'],'type':'exact_pixels' if exact else 'near_duplicate_candidate','distances':distances})
    groups=defaultdict(list)
    for i,r in enumerate(rows):groups[root(i)].append(r)
    conflicts=[]; candidates=[]
    conn=sqlite3.connect(ROOT/'local_data/research_datasets.sqlite')
    conn.executescript('''CREATE TABLE IF NOT EXISTS research_groups(source_id TEXT,archive_member TEXT,group_id TEXT,evidence TEXT,PRIMARY KEY(source_id,archive_member)); CREATE TABLE IF NOT EXISTS review_candidates(source_id TEXT,archive_member TEXT,task TEXT,source_label INTEGER,probability REAL,threshold REAL,reason TEXT,status TEXT,PRIMARY KEY(source_id,archive_member,task));''')
    for key,members in groups.items():
        group='tb_'+members[0]['pixel_sha256'][:20]
        for task,column in [('indent','齿痕舌'),('crack','裂纹舌')]:
            if len({r['source'][column] for r in members})>1:conflicts.append({'group':group,'task':task,'members':[r['name'] for r in members],'status':'pending_review','kind':'within_candidate_group_label_difference'})
        for r in members:
            r['group_id']=group
            conn.execute('INSERT OR REPLACE INTO research_groups VALUES(?,?,?,?)',('tonguebench',r['member'],group,'conservative_image_similarity_not_patient_identity'))
            conn.execute('UPDATE samples SET pixel_sha256=? WHERE source_id=? AND archive_member=?',(r['pixel_sha256'],'tonguebench',r['member']))
            for task,column in [('indent','齿痕舌'),('crack','裂纹舌')]:
                p=r[task+'_probability']; y=r['source'][column];t=TASK_THRESHOLDS[task]
                if int(p>t)!=y:
                    reason='source_negative_model_positive' if y==0 else 'source_positive_model_negative'
                    item={'name':r['name'],'group':group,'task':task,'source_label':y,'probability':p,'threshold':t,'reason':reason,'status':'pending_review'}
                    candidates.append(item)
                    conn.execute('INSERT OR REPLACE INTO review_candidates VALUES(?,?,?,?,?,?,?,?)',('tonguebench',r['member'],task,y,p,t,reason,'pending_review'))
    conn.commit();assert conn.execute('PRAGMA integrity_check').fetchone()[0]=='ok';conn.close()
    for filename,data in [('groups.json',{rows[k]['group_id']:[r['name'] for r in v] for k,v in groups.items()}),('similarity_edges.json',edges),('group_label_differences.json',conflicts),('review_candidates.json',candidates)]:
        (OUT/filename).write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')
    selected=[];used=set()
    for task,reason in [('indent','source_negative_model_positive'),('crack','source_positive_model_negative')]:
        pool=sorted([r for r in candidates if r['task']==task and r['reason']==reason],key=lambda r:abs(r['probability']-r['threshold']),reverse=True)
        count=0
        for r in pool:
            if r['group'] in used:continue
            selected.append(r);used.add(r['group']);count+=1
            if count==24:break
    page=['<meta charset="utf-8"><title>重点复核清单</title><style>body{font-family:sans-serif;max-width:1100px;margin:auto}article{display:inline-block;width:320px;vertical-align:top;margin:12px}img{max-width:300px}</style><h1>齿痕与裂纹重点复核</h1><p>仅为来源标签与模型预测分歧。原标签保持不变；相似组不代表同一受试者；尚未准入训练。</p>']
    for r in selected:page.append('<article><img src="thumbnails/'+html.escape(r['name'])+'"><p>'+html.escape(r['name'])+'</p><p>'+html.escape(r['task']+' / '+r['reason'])+f'</p><p>来源标签={r["source_label"]}；模型阳性概率={r["probability"]:.3f}；阈值={r["threshold"]}</p></article>')
    (OUT/'index.html').write_text(''.join(page),encoding='utf-8')
    summary={'images':len(rows),'groups':len(groups),'similarity_edges':len(edges),'group_label_differences':len(conflicts),'quality_screen_flags':dict(Counter(f for r in rows for f in r['quality_flags'])),'existing_pixel_match_images':sum(bool(r['existing_pixel_matches']) for r in rows),'disagreements':dict(Counter(r['task']+':'+r['reason'] for r in candidates)),'selected_review_images':len(selected),'training_accepted':0,'weights_sha256':digest,'thresholds':TASK_THRESHOLDS,'tta':True,'scope':'external classification crop-stage triage; no segmentation; no threshold tuning; not independent clinical accuracy; no test prediction; no patient mapping'}
    (OUT/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8');print(json.dumps(summary),flush=True)

if __name__=='__main__':main()
