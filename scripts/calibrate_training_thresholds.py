"""Calibrate on frozen validation data only; never edit deployment thresholds."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from src.multitask.dataset import MultiTaskTongueDataset
from src.multitask.model import create_multitask_model
from src.multitask.threshold_opt import collect_predictions, evaluate_threshold_binary
from src.multitask.test_eval import compute_metrics
from src.utils.training_manifest import check_checkpoint_manifest, load_training_checkpoint


def choose_threshold(probs, labels):
    candidates = []
    for threshold in np.linspace(.05,.95,91):
        stats = evaluate_threshold_binary(probs, labels, threshold=float(threshold))
        mask = labels >= 0
        predicted = np.where(probs[mask,0] > threshold,0,1)
        stats['macro_f1'] = float(compute_metrics(predicted,labels[mask],[0,1])['macro_f1'])
        candidates.append(stats)
    # Balanced F1 protects both classes instead of maximizing positive recall.
    return max(candidates, key=lambda row:(row['macro_f1'], row['precision'], -abs(row['threshold']-.5)))


def calibrate(manifest, weights, output, img_size=300):
    dataset = MultiTaskTongueDataset(project_root=str(ROOT), manifest_path=manifest, img_size=img_size)
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    checkpoint = load_training_checkpoint(weights,map_location=device)
    check_checkpoint_manifest(checkpoint,dataset.manifest_sha256,img_size=img_size,backbone='b0')
    model = create_multitask_model().to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    loader = DataLoader(Subset(dataset,dataset.split_indices['val']),batch_size=16,
                        num_workers=0,collate_fn=dataset.collate_fn)
    probs, labels = collect_predictions(model,loader,device,dataset.task_names,use_tta=True)
    selected = {task:choose_threshold(probs[task],labels[task]) for task in ('crack','indent')}
    result = {'manifest_sha256':dataset.manifest_sha256,
              'weights_sha256':hashlib.sha256(Path(weights).read_bytes()).hexdigest(),
              'partition':'val', 'tta':True, 'objective':'binary_macro_f1',
              'thresholds':{task:row['threshold'] for task,row in selected.items()},
              'validation_metrics':selected}
    Path(output).write_text(json.dumps(result,indent=2),encoding='utf-8')
    return result


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',required=True)
    parser.add_argument('--weights',required=True)
    parser.add_argument('--out',required=True)
    args=parser.parse_args()
    print(json.dumps(calibrate(args.manifest,args.weights,args.out),indent=2))
