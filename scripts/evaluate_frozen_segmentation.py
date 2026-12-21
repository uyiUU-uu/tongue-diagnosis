"""Independent segmentation test, using the frozen split and matched weights."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import torch
from PIL import Image
from torchvision import transforms
from src.segmentation.unet import unet
from src.segmentation.train_unet import dice_coeff,iou_coeff
from src.utils.training_manifest import read_manifest


def evaluate(manifest,weights,output):
    data,digest,_=read_manifest(manifest,ROOT)
    metadata=json.loads(Path(weights).with_name('training_metadata.json').read_text())
    if metadata['manifest_sha256']!=digest:
        raise ValueError('Segmentation checkpoint manifest differs')
    device=torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    model=unet().to(device)
    model.load_state_dict(torch.load(weights,map_location=device,weights_only=True))
    model.eval()
    size=metadata['img_size']
    normalize=transforms.Normalize([.485,.456,.406],[.229,.224,.225])
    rows=[]
    with torch.no_grad():
        for record in data['partitions']['test']:
            raw=(ROOT/record['path']).read_bytes()
            mask_raw=(ROOT/record['mask_path']).read_bytes()
            if hashlib.sha256(raw).hexdigest()!=record['sha256'] or hashlib.sha256(mask_raw).hexdigest()!=record['annotation_sha256']:
                raise ValueError('Data changed after manifest freeze')
            image=Image.open(io.BytesIO(raw)).convert('RGB').resize((size,size),Image.Resampling.BILINEAR)
            target=transforms.ToTensor()(Image.open(io.BytesIO(mask_raw)).convert('L').resize((size,size),Image.Resampling.NEAREST)).to(device)
            predicted=(model(normalize(transforms.ToTensor()(image)).unsqueeze(0).to(device))[0]>.5).float()
            rows.append({'path':record['path'],'dice':dice_coeff(predicted,target).item(),'iou':iou_coeff(predicted,target).item()})
    Path(output).write_text(json.dumps({'manifest_sha256':digest,'partition':'test',
        'count':len(rows),'mean_dice':sum(r['dice'] for r in rows)/len(rows),
        'mean_iou':sum(r['iou'] for r in rows)/len(rows),'per_image':rows},indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--manifest',required=True);p.add_argument('--weights',required=True);p.add_argument('--out',required=True)
    a=p.parse_args();evaluate(a.manifest,a.weights,a.out)
