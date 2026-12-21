"""Validation-only paired preprocessing audit; never trains or deploys a model."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def classification_audit(output,device):
    import numpy as np
    from PIL import Image,ImageOps
    import torch
    from torch.utils.data import Dataset,DataLoader
    from src.multitask.dataset import MultiTaskTongueDataset
    from src.multitask.model import create_multitask_model
    from src.multitask.test_eval import compute_metrics
    from src.multitask.prediction import TASK_THRESHOLDS,classes_from_probabilities
    from src.utils.transforms import get_predict_transform,get_multitask_predict_transform
    from src.utils.preprocess import preprocess_tongue_image
    from src.utils.training_manifest import check_checkpoint_manifest,load_training_checkpoint
    weights=ROOT/'weights/multitask/best_multitask_recovery_20261029_s7.pth'
    checkpoint=load_training_checkpoint(weights,map_location=device)
    ds=MultiTaskTongueDataset(project_root=str(ROOT),manifest_path='outputs/training_data_v3/classification.json',img_size=checkpoint['img_size'])
    check_checkpoint_manifest(checkpoint,ds.manifest_sha256,img_size=checkpoint['img_size'],backbone='b0')
    square=get_multitask_predict_transform(checkpoint['img_size'])
    center=get_predict_transform(img_size=checkpoint['img_size'])
    modes=['dataset_square','legacy_center','wb_square','clahe_square','wb_clahe_square','wb_clahe_center']
    class PairedViews(Dataset):
        def __len__(self):return len(ds.split_indices['val'])
        def __getitem__(self,index):
            original=ds.split_indices['val'][index]
            tensor,labels=ds[original]  # Includes frozen image-byte verification.
            path=ds.img_paths[ds.file_list[original]]
            with Image.open(path) as source:
                image=ImageOps.exif_transpose(source).convert('RGB')
            wb=preprocess_tongue_image(image,use_white_balance=True,use_clahe=False)
            clahe=preprocess_tongue_image(image,use_white_balance=False,use_clahe=True)
            enhanced=preprocess_tongue_image(image)
            views=torch.stack([tensor,center(image),square(wb),square(clahe),square(enhanced),center(enhanced)])
            return views,labels
    loader=DataLoader(PairedViews(),batch_size=8,shuffle=False,num_workers=0)
    model=create_multitask_model().to(device)
    model.load_state_dict(checkpoint['model_state_dict']);model.eval()
    probabilities={mode:{task:[] for task in ds.task_names} for mode in modes}
    targets={task:[] for task in ds.task_names}
    print('Paired classification audit:',len(loader.dataset),'validation images',flush=True)
    with torch.no_grad():
        for index,(views,labels) in enumerate(loader):
            b,n,c,h,w=views.shape
            images=views.reshape(b*n,c,h,w).to(device)
            original=model(images)
            flipped=model(torch.flip(images,dims=[3]))
            for task in ds.task_names:
                p=(original[task].softmax(-1)+flipped[task].softmax(-1))*.5
                p=p.reshape(b,n,-1).cpu()
                targets[task].extend(labels[task].tolist())
                for j,mode in enumerate(modes):probabilities[mode][task].extend(p[:,j].tolist())
            if (index+1)%20==0: print('Batches',index+1,'/',len(loader),flush=True)
    summary={'partition':'val','test_predictions_used':False,'checkpoint_epoch':checkpoint['epoch']+1,
        'weights_sha256':hashlib.sha256(weights.read_bytes()).hexdigest(),'manifest_sha256':ds.manifest_sha256,
        'thresholds':TASK_THRESHOLDS,'tta':True,
        'scope':'Paired classification crop-stage counterfactuals; segmentation, mask fading, YOLO and quality rejection are not included. Not end-to-end accuracy.',
        'modes':{}}
    data={}
    for mode in modes:
        summary['modes'][mode]={}
        for task in ds.task_names:
            labels=np.array(targets[task]);mask=labels>=0
            probs=torch.tensor(probabilities[mode][task])
            predicted=classes_from_probabilities(task,probs).numpy()
            stats=compute_metrics(predicted[mask],labels[mask],range(len(ds.reverse_indices[task])))
            stats['confusion_matrix']=stats['confusion_matrix'].tolist()
            stats['support']=int(mask.sum())
            summary['modes'][mode][task]=stats
            data[mode+'_'+task]=probs.numpy()
        summary['modes'][mode]['avg_macro_f1']=float(np.mean([summary['modes'][mode][t]['macro_f1'] for t in ds.task_names]))
    for task in ds.task_names:data['labels_'+task]=np.array(targets[task])
    data['validation_indices']=np.array(ds.split_indices['val'])
    np.savez_compressed(output/'paired_validation_predictions.npz',**data)
    (output/'classification_ablation.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print({m:summary['modes'][m]['avg_macro_f1'] for m in modes},flush=True)


def segmentation_audit(output,device):
    import numpy as np
    from PIL import Image
    import torch
    from src.segmentation.inference import TongueSegmenter
    from src.segmentation.train_unet import dice_coeff,iou_coeff
    manifest=json.loads((ROOT/'outputs/training_data_v3/segmentation.json').read_text())
    rows=manifest['partitions']['val']
    indices=np.linspace(0,len(rows)-1,6,dtype=int).tolist()
    weights=ROOT/'weights/segmentation/best_unet.pth'
    segmenter=TongueSegmenter(str(weights),device=torch.device(device))
    results=[]
    for index in indices:
        row=rows[index]
        for key,hash_key in [('path','sha256'),('mask_path','annotation_sha256')]:
            assert hashlib.sha256((ROOT/row[key]).read_bytes()).hexdigest()==row[hash_key]
        image=Image.open(ROOT/row['path']).convert('RGB')
        target=torch.tensor(np.array(Image.open(ROOT/row['mask_path']).convert('L'))/255,dtype=torch.float32)
        with torch.no_grad():
            p=segmenter.model(segmenter.transform(image).unsqueeze(0).to(device)).squeeze().cpu()
        before=Image.fromarray((p.sigmoid().numpy()*255).astype(np.uint8)).resize(image.size,Image.Resampling.BILINEAR)
        old=torch.tensor((np.array(before)>127).astype(np.float32))
        after=Image.fromarray(p.numpy().astype(np.float32)).resize(image.size,Image.Resampling.BILINEAR)
        new=torch.tensor((np.array(after)>.5).astype(np.float32))
        results.append({'path':row['path'],'old_dice':dice_coeff(old,target).item(),'new_dice':dice_coeff(new,target).item(),
            'old_iou':iou_coeff(old,target).item(),'new_iou':iou_coeff(new,target).item(),
            'old_foreground_ratio':old.mean().item(),'new_foreground_ratio':new.mean().item()})
    report={'partition':'val','selection_indices':indices,'sample_count':len(results),
        'weights_sha256':hashlib.sha256(weights.read_bytes()).hexdigest(),
        'scope':'Diagnostic only: old deployed weights have unknown training lineage and may have seen these images. No independent generalization claim; no API white balance or segmentation TTA.',
        'mean':{key:float(np.mean([r[key] for r in results])) for key in results[0] if key!='path'},'per_image':results}
    (output/'segmentation_diagnostic.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print('Segmentation diagnostic:',report['mean'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',default='outputs/inference_alignment_20261030')
    parser.add_argument('--device',default='cuda:0')
    args=parser.parse_args()
    out=ROOT/args.output;out.mkdir(parents=True,exist_ok=True)
    classification_audit(out,args.device)
    segmentation_audit(out,args.device)
