"""Technical checks for 48 frozen train/val pairs; no semantic relabeling."""
from pathlib import Path
import json,hashlib,html
import numpy as np
import cv2
from PIL import Image,ImageOps,ImageDraw
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/crack_pair_quality_20261030'

def load(path):
 with Image.open(ROOT/path) as im:return ImageOps.exif_transpose(im).convert('RGB')

def main():
 OUT.mkdir(exist_ok=True)
 records=json.loads((ROOT/'outputs/crack_lineage_20261030/selected_pairs.json').read_text(encoding='utf-8'))
 results=[]
 for i,r in enumerate(records):
  original=load(r['original_same_name']);training=load(r['manifest_path'])
  a=cv2.cvtColor(np.array(original),cv2.COLOR_RGB2GRAY);b=cv2.cvtColor(np.array(training),cv2.COLOR_RGB2GRAY)
  resized=np.array(training.resize((300,300)).convert('L'))
  flags=[]
  if min(training.size)<256:flags.append('small_input_review')
  detail=float(cv2.Laplacian(resized,cv2.CV_64F).var())
  if detail<30:flags.append('low_detail_signal_review')
  score=None;box=None
  if a.shape[0]>=b.shape[0] and a.shape[1]>=b.shape[1] and float(b.std())>1:
   matched=cv2.matchTemplate(a,b,cv2.TM_CCOEFF_NORMED)
   _,score,_,loc=cv2.minMaxLoc(matched);x,y=loc;box=[x,y,x+training.width,y+training.height]
   if score<.9:flags.append('crop_alignment_uncertain')
  else:flags.append('direct_crop_geometry_not_applicable')
  results.append({'index':i,'split':r['split'],'label':r['label'],'group':r['group'],'original_path':r['original_same_name'],'training_path':r['manifest_path'],'original_size':list(original.size),'training_size':list(training.size),'laplacian_variance_at_300':detail,'direct_crop_correlation':score,'estimated_crop_box':box,'technical_flags':flags,'semantic_review':'pending','decision':'review_only_no_relabel','original_sha256':hashlib.sha256((ROOT/r['original_same_name']).read_bytes()).hexdigest(),'training_sha256':hashlib.sha256((ROOT/r['manifest_path']).read_bytes()).hexdigest()})
 # Contact sheets are analytical previews; keep originals unchanged.
 for start in range(0,48,12):
  sheet=Image.new('RGB',(1000,1620),'white');draw=ImageDraw.Draw(sheet)
  for k,r in enumerate(records[start:start+12]):
   x=(k%2)*500;y=(k//2)*270
   for n,path in enumerate([r['original_same_name'],r['manifest_path']]):
    im=load(path);im.thumbnail((238,238));sheet.paste(im,(x+n*248,y+25))
   draw.text((x+5,y+3),f"#{start+k:02d} {r['split']} label={r['label']} original | training",fill='black')
  sheet.save(OUT/f'contact_{start//12+1}.jpg',quality=93)
 (OUT/'technical_checks.json').write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf-8')
 print(json.dumps({'pairs':len(results),'flagged':sum(bool(r['technical_flags']) for r in results),'alignment_below_09':[r['index'] for r in results if r['direct_crop_correlation'] is not None and r['direct_crop_correlation']<.9],'low_detail':[r['index'] for r in results if 'low_detail_signal_review' in r['technical_flags']],'small':[r['index'] for r in results if 'small_input_review' in r['technical_flags']]},ensure_ascii=True))

if __name__=='__main__':main()
