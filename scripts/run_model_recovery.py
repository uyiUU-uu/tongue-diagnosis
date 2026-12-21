"""Train corrected models sequentially and evaluate frozen holdouts.

Original deployment weights and thresholds are never replaced. status.json and
per-stage logs describe actual completion; a planned command is not a result.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import traceback

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def run(output, epochs=80, detection_epochs=150, segmentation_epochs=50, full_run=False):
    output=Path(output).resolve()
    output.mkdir(parents=True,exist_ok=False)
    manifest=ROOT/'outputs/training_data_v3'
    state={'state':'running','completed':[], 'deployment_replaced':False}
    def save():
        temp=output/'status.tmp'
        temp.write_text(json.dumps(state,indent=2),encoding='utf-8')
        temp.replace(output/'status.json')
    def stage(name, arguments):
        state['current_stage']=name
        state['command']=[sys.executable,'-u',*arguments]
        save()
        with (output/(name+'.log')).open('w',encoding='utf-8') as log:
            subprocess.run(state['command'],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
        state['completed'].append(name)
        save()
    save()
    try:
        from src.utils.training_manifest import read_manifest
        for model in ('classification','segmentation','detection'):
            read_manifest(manifest/(model+'.json'),ROOT)
        candidates=[]
        for seed in (7,42,2024):
            tag=output.name+'_s'+str(seed)
            weights=ROOT/'weights/multitask'/('best_multitask_'+tag+'.pth')
            stage('classification_train_'+str(seed),['-m','src.multitask.train',
                '--manifest',str(manifest/'classification.json'),'--tag',tag,
                '--seed',str(seed),'--val-seed','42','--val-ratio','.15',
                '--epochs',str(epochs),'--batch-size','16','--num-workers','0',
                '--selection-metric','macro_f1','--deterministic'])
            calibration=output/('thresholds_'+str(seed)+'.json')
            stage('calibrate_'+str(seed),['scripts/calibrate_training_thresholds.py',
                '--manifest',str(manifest/'classification.json'),'--weights',str(weights),
                '--out',str(calibration)])
            report=output/('validation_'+str(seed)+'.json')
            stage('classification_val_'+str(seed),['-m','src.multitask.test_eval',
                '--manifest',str(manifest/'classification.json'),'--weights',str(weights),
                '--thresholds',str(calibration),'--split','val','--out',str(report)])
            metrics=json.loads(report.read_text())['tta']
            score=sum(row['macro_f1'] for row in metrics.values())/len(metrics)
            candidates.append({'seed':seed,'validation_macro_f1':score,
                               'weights':str(weights),'thresholds':str(calibration)})
            if not full_run:
                state['state']='baseline_complete_queue_paused'
                state['current_stage']=None
                state['next_action']='Review conflicting annotations and collect independent originals before full training'
                state['baseline_validation']=candidates[-1]
                save()
                return
        # Model/threshold selection is validation-only. Test is used once below.
        selected=max(candidates,key=lambda row:row['validation_macro_f1'])
        (output/'classification_selection.json').write_text(json.dumps({
            'candidates':candidates,'selected':selected,'selection_partition':'val'},indent=2))
        stage('classification_test',['-m','src.multitask.test_eval',
            '--manifest',str(manifest/'classification.json'),'--weights',selected['weights'],
            '--thresholds',selected['thresholds'],'--split','test',
            '--out',str(output/'classification_test.json')])
        stage('segmentation_train',['-m','src.segmentation.train_unet',
            '--manifest',str(manifest/'segmentation.json'),'--tag',output.name,
            '--epochs',str(segmentation_epochs),'--batch-size','8'])
        stage('segmentation_test',['scripts/evaluate_frozen_segmentation.py',
            '--manifest',str(manifest/'segmentation.json'),
            '--weights',str(ROOT/'weights/segmentation'/output.name/'best_unet.pth'),
            '--out',str(output/'segmentation_test.json')])
        stage('detection_train',['-m','src.detection.train',
            '--data',str(manifest/'detection.yaml'),'--name',output.name,
            '--epochs',str(detection_epochs),'--workers','0'])
        # Ultralytics chooses best.pt using validation metrics, never the test split.
        stage('detection_test',['scripts/evaluate_frozen_detection.py',
            '--data',str(manifest/'detection.yaml'),
            '--weights',str(ROOT/'runs/detect'/output.name/'weights/best.pt'),
            '--out',str(output/'detection_test.json')])
        state['state']='complete'
        state['current_stage']=None
        save()
    except Exception:
        state['state']='failed'
        state['error']=traceback.format_exc()
        save()
        raise


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',required=True)
    parser.add_argument('--epochs',type=int,default=80)
    parser.add_argument('--detection-epochs',type=int,default=150)
    parser.add_argument('--segmentation-epochs',type=int,default=50)
    parser.add_argument('--full-run',action='store_true',help='Explicitly enable all long training stages after data review')
    args=parser.parse_args()
    run(ROOT/args.output,args.epochs,args.detection_epochs,args.segmentation_epochs,args.full_run)
