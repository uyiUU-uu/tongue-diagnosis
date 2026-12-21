"""Fixed-sample paired external-input diagnostic, not training or deployment."""
import sys,json,hashlib,random,zipfile,io,html
from pathlib import Path
from collections import defaultdict
from types import SimpleNamespace
import torch
from PIL import Image,ImageOps
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.multitask.model import create_multitask_model
from src.multitask.prediction import TASK_THRESHOLDS
from src.utils.transforms import get_multitask_predict_transform
from src.utils.training_manifest import load_training_checkpoint
from src.segmentation.inference import TongueSegmenter
from api.services.inference_service import InferenceService,NoTongueDetectedError
OUT=ROOT/'outputs/tonguebench_crop_comparison_20261030'

def main():
 OUT.mkdir(exist_ok=True);(OUT/'images').mkdir(exist_ok=True)
 torch.set_num_threads(4)
 src=ROOT/'outputs/tonguebench_quality_20261030'
 scan=json.loads((src/'scan.json').read_text(encoding='utf-8'))['rows']
 groups=json.loads((src/'groups.json').read_text(encoding='utf-8'));group_of={n:g for g,ns in groups.items() for n in ns}
 decisions={r['name']:r for r in json.loads((src/'isolation_decisions.json').read_text(encoding='utf-8'))}
 strata=defaultdict(list)
 for r in scan:
  if decisions[r['name']]['status']=='quarantine':strata[(r['source']['齿痕舌'],r['source']['裂纹舌'])].append(r)
 chosen=[];seen=set();rng=random.Random(7)
 for key,pool in sorted(strata.items()):
  rng.shuffle(pool);n=0
  for r in pool:
   g=group_of[r['name']]
   if g in seen:continue
   chosen.append(r);seen.add(g);n+=1
   if n==24:break
 assert len(chosen)==96
 (OUT/'fixed_sample.json').write_text(json.dumps([r['name'] for r in chosen],indent=2),encoding='utf-8')
 weight=ROOT/'weights/multitask/best_multitask_recovery_20261029_s7.pth'
 segweight=ROOT/'weights/segmentation/best_unet.pth';assert segweight.is_file()
 ckpt=load_training_checkpoint(weight,map_location='cuda:0')
 model=create_multitask_model().to('cuda:0');model.load_state_dict(ckpt['model_state_dict']);model.eval()
 transform=get_multitask_predict_transform(ckpt['img_size'])
 seg=TongueSegmenter(str(segweight),device=torch.device('cuda:0'))
 stub=SimpleNamespace(mm=SimpleNamespace(segmenter=seg))
 results=[]
 with zipfile.ZipFile(ROOT/'outputs/public_dataset_intake_20261030/TongueBench Dataset.zip') as z:
  for i,r in enumerate(chosen):
   with Image.open(io.BytesIO(z.read(r['member']))) as f:im=ImageOps.exif_transpose(f).convert('RGB')
   record={'name':r['name'],'source_indent':r['source']['齿痕舌'],'source_crack':r['source']['裂纹舌'],'group':group_of[r['name']]}
   try:
    crop,overlay,mask=InferenceService._segment_with_validation(stub,im)
   except NoTongueDetectedError as e:
    record.update({'status':'segmentation_rejected','reason':str(e)});results.append(record);continue
   for label,pic in [('raw',im),('crop',crop),('overlay',overlay)]:
    thumb=pic.copy();thumb.thumbnail((380,380));thumb.save(OUT/'images'/(r['name']+'.'+label+'.jpg'),quality=88)
   with torch.inference_mode():
    x=torch.stack([transform(im),transform(crop)]).to('cuda:0');a=model(x);b=model(torch.flip(x,dims=[3]))
    for task in ('indent','crack'):
     p=((a[task].softmax(-1)+b[task].softmax(-1))*.5)[:,0].cpu().tolist()
     record[task]={'raw_probability':p[0],'crop_probability':p[1],'threshold':TASK_THRESHOLDS[task]}
   record['status']='paired';record['crop_size']=list(crop.size);results.append(record)
   if (i+1)%12==0:print('Paired crops',i+1,'/',len(chosen),flush=True)
 summary={'sample':96,'seed':7,'strata':'24 per source indent/crack label combination; unique similarity groups; no disagreement-based selection','paired':sum(r['status']=='paired' for r in results),'rejected':sum(r['status']!='paired' for r in results),'classifier_sha256':hashlib.sha256(weight.read_bytes()).hexdigest(),'segmenter_sha256':hashlib.sha256(segweight.read_bytes()).hexdigest(),'settings':'service mask TTA, area validation, 1024px cap and 5% padding; no extra photometry; classifier probability flip TTA; unchanged thresholds','tasks':{}}
 for task in ('indent','crack'):
  scores={}
  for mode in ('raw','crop'):
   tp=fp=fn=tn=0
   for r in results:
    if r['status']!='paired':continue
    y=r['source_'+task];pred=r[task][mode+'_probability']>TASK_THRESHOLDS[task]
    tp+=int(y==1 and pred);fn+=int(y==1 and not pred);fp+=int(y==0 and pred);tn+=int(y==0 and not pred)
   scores[mode]={'tp':tp,'fp':fp,'fn':fn,'tn':tn,'recall':tp/(tp+fn) if tp+fn else None,'precision':tp/(tp+fp) if tp+fp else None}
  summary['tasks'][task]=scores
 (OUT/'paired_predictions.json').write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf-8')
 (OUT/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
 page=['<meta charset="utf-8"><h1>固定样本：原图与分割裁剪对照</h1><p>来源标签不等于本项目已复核真值；96张分层样本不能估计全库或患者级表现。红色为分割叠加。</p>']
 for r in results:
  page.append('<h3>'+html.escape(r['name'])+'</h3>')
  if r['status']!='paired':page.append('<p>分割拒绝</p>');continue
  for mode in ('raw','overlay','crop'):page.append('<img width="250" src="images/'+html.escape(r['name']+'.'+mode+'.jpg')+'">')
  page.append('<p>'+html.escape(json.dumps({k:r[k] for k in ('source_indent','source_crack','indent','crack')},ensure_ascii=False))+'</p>')
 (OUT/'index.html').write_text(''.join(page),encoding='utf-8');print(json.dumps(summary),flush=True)

if __name__=='__main__':main()
