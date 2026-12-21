"""Trace named research cases without modifying images or clinical labels."""
import json,hashlib,sqlite3,html
from pathlib import Path
from collections import defaultdict
from PIL import Image,ImageOps,ImageDraw
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'outputs/crack_source_recovery_20261030'

def main():
 cases=json.loads((ROOT/'outputs/crack_pair_quality_20261030/review_observations.json').read_text(encoding='utf-8'))
 targets=[r for r in cases if r['index'] in (7,45) or r['semantic_attention']]
 inventory=json.loads((OUT/'local_inventory.json').read_text(encoding='utf-8'))
 records=[];artifact_variants=[]
 for case in targets:
  stem=Path(case['training_path']).stem
  paths=[Path(p) for p in inventory['matches'] if Path(p).stem.split('__aug')[0]==stem]
  versions=[]
  for path in paths:
   suffix=path.suffix.lower()
   if suffix not in ('.jpg','.jpeg','.png','.txt','.json'):continue
   item={'path':path.relative_to(ROOT).as_posix(),'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'augmented':'__aug' in path.stem}
   if suffix in ('.jpg','.jpeg','.png'):
    item['kind']='image'
    with Image.open(path) as im:
     im=ImageOps.exif_transpose(im).convert('RGB');item['size']=list(im.size)
     item['pixel_sha256']=hashlib.sha256(str(im.size).encode()+im.tobytes()).hexdigest()
   else:item['kind']='derived_detection_label'
   versions.append(item)
  artifact=case['index'] in (7,45)
  result={'sample_index':case['index'],'group':case['group'],'source_label':case['label'],'training_path':case['training_path'],'versions':versions,'case_type':'annotation_artifact' if artifact else 'semantic_review','clean_original_verified':False,'expert_annotation_evidence_found':False,'status':'unresolved_keep_hold','reviewer':None,'review_decision':None,'evidence_note':'No independent per-image crack classification review located; detection conversions are not substitutes'}
  records.append(result)
  if artifact:
   seen=set()
   for v in versions:
    if v['kind']=='image' and not v['augmented'] and v['pixel_sha256'] not in seen:
     seen.add(v['pixel_sha256']);artifact_variants.append((case['index'],v))
 # Unique named variants; a white contour is present in every displayed artifact variant.
 width=1000;height=max(1,(len(artifact_variants)+3)//4)*300
 sheet=Image.new('RGB',(width,height),'white');draw=ImageDraw.Draw(sheet)
 for i,(idx,v) in enumerate(artifact_variants):
  x=(i%4)*250;y=(i//4)*300
  with Image.open(ROOT/v['path']) as source:
   im=ImageOps.exif_transpose(source).convert('RGB');im.thumbnail((240,240));sheet.paste(im,(x,y+30))
  draw.text((x+3,y+3),f'case #{idx} variant {i}',fill='black')
 sheet.save(OUT/'artifact_versions.jpg',quality=94)
 (OUT/'source_cases.json').write_text(json.dumps(records,ensure_ascii=False,indent=2),encoding='utf-8')
 (OUT/'artifact_variants.json').write_text(json.dumps([{'sample_index':i,**v} for i,v in artifact_variants],ensure_ascii=False,indent=2),encoding='utf-8')
 summary={'cases':len(records),'artifact_cases':2,'semantic_cases':7,'located_named_files':len(inventory['matches']),'image_versions':sum(v['kind']=='image' for r in records for v in r['versions']),'unique_nonaugmented_artifact_variants':len(artifact_variants),'local_archives_found':len(inventory['archives']),'verified_clean_originals':0,'verified_expert_classification_records':0,'releases_from_hold':0}
 (OUT/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
 c=sqlite3.connect(ROOT/'local_data/research_datasets.sqlite')
 c.execute('CREATE TABLE IF NOT EXISTS source_followups(case_id TEXT PRIMARY KEY,group_id TEXT,status TEXT,evidence_json TEXT)')
 for r in records:c.execute('INSERT OR REPLACE INTO source_followups VALUES(?,?,?,?)',('crack_source_'+str(r['sample_index']),r['group'],r['status'],json.dumps(r,ensure_ascii=False)))
 c.commit();assert c.execute('PRAGMA integrity_check').fetchone()[0]=='ok';c.close()
 page=['<meta charset="utf-8"><h1>原始来源追查</h1><p>所有病例保留原标签、暂缓状态；未找到足以放行的无描边版本或专家复核依据。source_cases.json可填写复核人、决定及证据，当前为空。</p><img width="1000" src="artifact_versions.jpg">']
 for r in records:
  page.append('<h3>样本#'+str(r['sample_index'])+' / '+html.escape(r['case_type'])+'</h3><p>'+html.escape(r['training_path'])+'</p><p>当前来源标签='+str(r['source_label'])+'；状态待补原始依据</p><ul>')
  for v in r['versions']:page.append('<li>'+html.escape(v['path'])+' / '+v['kind']+'</li>')
  page.append('</ul>')
 (OUT/'index.html').write_text(''.join(page),encoding='utf-8')
 print(json.dumps(summary,ensure_ascii=True))

if __name__=='__main__':main()
