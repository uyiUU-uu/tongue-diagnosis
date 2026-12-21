"""Read-only train/val crack label and source-pair audit, no test image reads."""
import json,hashlib,io,random,html
from pathlib import Path
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor
from PIL import Image,ImageOps
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/crack_lineage_20261030'

def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def pixel(path):
 with Image.open(path) as im:
  im=ImageOps.exif_transpose(im).convert('RGB')
  return hashlib.sha256(str(im.size).encode()+im.tobytes()).hexdigest()

def inspect(item):
 split,row=item; label=row['labels']['crack']; name=Path(row['path']).name;cls='crack' if label==0 else 'normal'
 result={'split':split,'manifest_path':row['path'],'group':row['group'],'label':label,'class':cls,'frozen_bytes_match':digest(ROOT/row['path'])==row['sha256']}
 matches=[]
 for category in ('crack','normal'):
  path=ROOT/'data/tongue_crack_seg'/category/name
  if path.is_file():
   sha=digest(path);same=sha==row['sha256'] or pixel(path)==row['pixel_sha256']
   matches.append({'path':path.relative_to(ROOT).as_posix(),'category':category,'content_match':same})
 result['same_name_task_copies']=matches
 result['direct_task_evidence']=any(m['content_match'] and m['category']==cls for m in matches)
 result['opposite_label_content_match']=any(m['content_match'] and m['category']!=cls for m in matches)
 # Pair exact names only. Never infer augmented -> original pixel alignment.
 original=ROOT/'data/tongue_crack'/cls/name
 result['original_same_name']=original.relative_to(ROOT).as_posix() if original.is_file() else None
 result['offline_augmented']='__aug' in name or name.startswith('aug_')
 result['seg_task_path']=next((m['path'] for m in matches if m['content_match'] and m['category']==cls),None)
 if original.is_file():
  with Image.open(original) as im:result['original_size']=list(im.size)
  seg=ROOT/(result['seg_task_path'] or row['path'])
  with Image.open(seg) as im:result['seg_size']=list(im.size)
  result['original_seg_identical_bytes']=digest(original)==digest(seg)
  result['original_seg_identical_pixels']=result['original_seg_identical_bytes'] or pixel(original)==pixel(seg)
 return result

def main():
 OUT.mkdir(exist_ok=True);(OUT/'images').mkdir(exist_ok=True)
 manifest=ROOT/'outputs/training_data_v3/classification.json'
 data=json.loads(manifest.read_text(encoding='utf-8'))
 todo=[(s,r) for s in ('train','val') for r in data['partitions'][s] if 'crack' in r['labels']]
 rows=[]
 with ThreadPoolExecutor(max_workers=4) as pool:
  for i,r in enumerate(pool.map(inspect,todo)):
   rows.append(r)
   if (i+1)%1000==0:print('Crack records checked',i+1,'/',len(todo),flush=True)
 (OUT/'lineage_records.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf-8')
 summary={'scope':'train/val only; no test image reads/prediction; folder provenance is not expert truth','manifest_sha256':digest(manifest),'records':len(rows),'frozen_byte_mismatches':sum(not r['frozen_bytes_match'] for r in rows),'direct_task_evidence':sum(r['direct_task_evidence'] for r in rows),'opposite_label_content_matches':sum(r['opposite_label_content_match'] for r in rows),'same_name_originals':sum(bool(r['original_same_name']) for r in rows),'offline_augmented':sum(r['offline_augmented'] for r in rows),'by_partition_label':{},'unresolved_direct_evidence':[]}
 for split in ('train','val'):
  for label in (0,1):
   rs=[r for r in rows if r['split']==split and r['label']==label]
   summary['by_partition_label'][f'{split}:{label}']={'files':len(rs),'source_groups':len({r['group'] for r in rs}),'direct_task_evidence':sum(r['direct_task_evidence'] for r in rs),'same_name_originals':sum(bool(r['original_same_name']) for r in rs)}
 summary['unresolved_direct_evidence']=[r['manifest_path'] for r in rows if not r['direct_task_evidence']]
 summary['original_seg_identical_bytes']=sum(r.get('original_seg_identical_bytes',False) for r in rows)
 summary['original_seg_identical_pixels']=sum(r.get('original_seg_identical_pixels',False) for r in rows)
 summary['changed_pairs']=[r['manifest_path'] for r in rows if r['original_same_name'] and not r.get('original_seg_identical_pixels')]
 # Reproducible technical source-pair sample, balanced by partition and label.
 rng=random.Random(7);selected=[];used=set()
 for split in ('train','val'):
  for label in (0,1):
   pool=[r for r in rows if r['split']==split and r['label']==label and r['original_same_name'] and not r['offline_augmented']]
   rng.shuffle(pool);n=0
   for r in pool:
    if r['group'] in used:continue
    selected.append(r);used.add(r['group']);n+=1
    if n==12:break
 page=['<meta charset="utf-8"><title>裂纹标签与原图对照</title><h1>现有裂纹训练标签溯源</h1><p>左为同名原图，右为训练输入。文件名配对不证明处理来源；标签仅显示现有标签，未由本次审计重新确认。固定种子7，各分区/标签最多12个源图组。</p>']
 for i,r in enumerate(selected):
  page.append('<h3>'+html.escape(f"{r['split']} / {r['class']} / {r['manifest_path']}")+'</h3>')
  for tag,path in [('original',r['original_same_name']),('training',r['seg_task_path'] or r['manifest_path'])]:
   with Image.open(ROOT/path) as source:
    im=ImageOps.exif_transpose(source).convert('RGB');im.thumbnail((380,380));im.save(OUT/'images'/f'{i}_{tag}.jpg',quality=90)
   page.append(f'<img width="320" src="images/{i}_{tag}.jpg">')
 (OUT/'index.html').write_text(''.join(page),encoding='utf-8')
 (OUT/'selected_pairs.json').write_text(json.dumps(selected,ensure_ascii=False,indent=2),encoding='utf-8')
 summary['review_pairs']=len(selected)
 (OUT/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
 print(json.dumps(summary,ensure_ascii=True),flush=True)

if __name__=='__main__':main()
