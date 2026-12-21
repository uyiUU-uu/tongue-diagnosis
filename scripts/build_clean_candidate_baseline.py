"""Apply scoped research holds to a new manifest and audit existing weights on val."""
import sys,json,hashlib,copy,argparse
from pathlib import Path
from collections import Counter
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
OUT=ROOT/'outputs/training_data_v4_candidate_20261030'
PARENT=ROOT/'outputs/training_data_v3/classification.json'
HOLDS=ROOT/'outputs/crack_pair_quality_20261030/next_version_hold_groups.json'
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def build():
 from src.utils.training_manifest import read_manifest
 parent,parent_hash,_=read_manifest(PARENT,ROOT)
 holds=json.loads(HOLDS.read_text(encoding='utf-8'));assert len(holds)==20
 index={h['group']:h for h in holds};assert len(index)==len(holds)
 data=copy.deepcopy(parent);changes=[]
 for split in ('train','val'):
  kept=[]
  for original in parent['partitions'][split]:
   row=copy.deepcopy(original);hold=index.get(row['group'])
   if hold:
    before=copy.deepcopy(row['labels'])
    if hold['task']=='all':row['labels']={}
    else:row['labels'].pop(hold['task'],None)
    changes.append({'split':split,'path':row['path'],'group':row['group'],'before_labels':before,'after_labels':row['labels'],'action':'drop_record' if not row['labels'] else 'mask_held_task','hold':hold})
   if row['labels']:kept.append(row)
  data['partitions'][split]=kept
 assert data['partitions']['test']==parent['partitions']['test']
 data['lineage']={'parent_manifest_sha256':parent_hash,'hold_rules_sha256':sha(HOLDS),'status':'candidate_not_trained_not_expert_certified','method':'all-task image holds drop records; crack-only holds remove crack supervision; retain source partition and all other labels; test unchanged'}
 OUT.mkdir(exist_ok=True)
 target=OUT/'classification.json';text=json.dumps(data,ensure_ascii=False,indent=2)+'\n'
 if target.exists():assert target.read_text(encoding='utf-8')==text,'Candidate already frozen differently'
 else:target.write_text(text,encoding='utf-8')
 read_manifest(target,ROOT)
 for split in ('train','val'):
  for row in data['partitions'][split]:
   h=index.get(row['group'])
   assert not h or (h['task']!='all' and h['task'] not in row['labels'])
 summary={'parent_sha256':parent_hash,'candidate_sha256':sha(target),'hold_rules_sha256':sha(HOLDS),'hold_groups':len(holds),'test_records_unchanged':True,'partitions':{}}
 for split in ('train','val','test'):
  before=parent['partitions'][split];after=data['partitions'][split]
  summary['partitions'][split]={'before_files':len(before),'after_files':len(after),'removed_files':len(before)-len(after),'label_counts':{task:dict(Counter(str(r['labels'][task]) for r in after if task in r['labels'])) for task in parent['class_names']}}
 summary['task_masks']=sum(c['action']=='mask_held_task' for c in changes)
 (OUT/'hold_application.json').write_text(json.dumps(changes,ensure_ascii=False,indent=2),encoding='utf-8')
 (OUT/'build_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
 print('Candidate built',json.dumps(summary),flush=True)
 return parent,data,summary

def evaluate(parent,candidate,build_summary):
 import torch,numpy as np
 from torch.utils.data import DataLoader,Subset
 from src.multitask.dataset import MultiTaskTongueDataset
 from src.multitask.model import create_multitask_model
 from src.multitask.prediction import classes_from_probabilities,TASK_THRESHOLDS
 from src.multitask.test_eval import compute_metrics
 from src.utils.training_manifest import load_training_checkpoint,check_checkpoint_manifest
 torch.set_num_threads(4);device='cuda:0' if torch.cuda.is_available() else 'cpu'
 weight=ROOT/'weights/multitask/best_multitask_recovery_20261029_s7.pth';digest=sha(weight)
 ckpt=load_training_checkpoint(weight,map_location=device)
 # Verify the checkpoint against its true training parent. This is evaluation,
 # never a claim that this older checkpoint was trained on the child manifest.
 check_checkpoint_manifest(ckpt,build_summary['parent_sha256'],img_size=ckpt['img_size'],backbone='b0')
 ds=MultiTaskTongueDataset(project_root=str(ROOT),manifest_path=str(PARENT),img_size=ckpt['img_size'])
 loader=DataLoader(Subset(ds,ds.split_indices['val']),batch_size=16,shuffle=False,num_workers=0)
 model=create_multitask_model().to(device);model.load_state_dict(ckpt['model_state_dict']);model.eval()
 probs={task:[] for task in parent['class_names']}
 with torch.inference_mode():
  for i,(images,_) in enumerate(loader):
   x=images.to(device);a=model(x);b=model(torch.flip(x,dims=[3]))
   for task in probs:probs[task].extend(((a[task].softmax(-1)+b[task].softmax(-1))*.5).cpu().tolist())
   if (i+1)%15==0:print('Val audit batches',i+1,'/',len(loader),flush=True)
 val=parent['partitions']['val'];child={r['path']:r for r in candidate['partitions']['val']}
 summary={'checkpoint_epoch':ckpt['epoch']+1,'weights_sha256':digest,'training_parent_manifest_sha256':build_summary['parent_sha256'],'evaluation_manifest_sha256':build_summary['candidate_sha256'],'partition':'val','test_predictions_used':False,'tta':True,'thresholds':TASK_THRESHOLDS,'checkpoint_trained_on_candidate':False,'scope':'same-pass old checkpoint evaluation on parent and filtered validation. Difference is evaluation cohort/labels, not model improvement. No training, threshold selection or deployment. Not independent test.','modes':{}}
 arrays={}
 for mode in ('parent_val','candidate_val'):
  summary['modes'][mode]={}
  for task,classes in parent['class_names'].items():
   target=np.array([(r['labels'].get(task,-1) if mode=='parent_val' else child.get(r['path'],{}).get('labels',{}).get(task,-1)) for r in val])
   p=torch.tensor(probs[task]);pred=classes_from_probabilities(task,p).numpy();mask=target>=0
   stats=compute_metrics(pred[mask],target[mask],range(len(classes)));stats['confusion_matrix']=stats['confusion_matrix'].tolist();stats['support']=int(mask.sum())
   if task in ('crack','indent'):
    tp,fn=stats['confusion_matrix'][0];fp,tn=stats['confusion_matrix'][1]
    stats.update({'tp':tp,'fn':fn,'fp':fp,'tn':tn})
   summary['modes'][mode][task]=stats
   arrays[mode+'_'+task+'_labels']=target
  summary['modes'][mode]['avg_macro_f1']=float(np.mean([summary['modes'][mode][t]['macro_f1'] for t in probs]))
 for task in probs:arrays[task+'_probabilities']=np.array(probs[task])
 arrays['parent_val_paths']=np.array([r['path'] for r in val]);np.savez_compressed(OUT/'validation_predictions.npz',**arrays)
 assert sha(PARENT)==build_summary['parent_sha256'] and sha(weight)==digest
 (OUT/'baseline_metrics.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
 print(json.dumps(summary),flush=True)

if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('--build-only',action='store_true');args=parser.parse_args()
 parent,candidate,summary=build()
 if not args.build_only:evaluate(parent,candidate,summary)
