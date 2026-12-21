"""Evaluate corrected YOLO weights on their matched test manifest."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.utils.training_manifest import read_manifest


def evaluate(data,weights,output):
    import yaml
    from ultralytics import YOLO
    manifest,digest,_=read_manifest(Path(data).with_name('detection.json'),ROOT)
    identity=json.loads(Path(weights).parent.parent.joinpath('data_manifest_identity.json').read_text())
    if identity['manifest_sha256']!=digest: raise ValueError('Detection manifest differs')
    config=yaml.safe_load(Path(data).read_text())
    rows=manifest['partitions']['test']
    if Path(config['test']).read_text().splitlines()!=[str(ROOT/r['path']) for r in rows]:
        raise ValueError('Test image list differs')
    for row in rows:
        for key,dkey in [('path','sha256'),('label_path','annotation_sha256')]:
            if hashlib.sha256((ROOT/row[key]).read_bytes()).hexdigest()!=row[dkey]:
                raise ValueError('Detection data changed after freeze')
    results=YOLO(weights).val(data=data,split='test',workers=0,plots=True,
                             project=str(Path(output).parent),name='detection_test_artifacts')
    Path(output).write_text(json.dumps({'manifest_sha256':digest,'partition':'test',
        'count':len(rows),'metrics':results.results_dict},indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--weights',required=True);p.add_argument('--out',required=True)
    a=p.parse_args();evaluate(a.data,a.weights,a.out)
