"""Regression checks for leakage, contradictory labels and frozen holdouts."""
import hashlib
import json
from pathlib import Path

from PIL import Image
import pytest

from scripts.prepare_training_data import prepare
from src.utils.training_manifest import read_manifest, check_checkpoint_manifest
from src.multitask.dataset import MultiTaskTongueDataset
from src.multitask.train import group_split


def image(path, shade):
    path.parent.mkdir(parents=True,exist_ok=True)
    Image.new('RGB',(12,12),(shade,30,60)).save(path)


def corpus(root):
    (root/'configs').mkdir()
    for task in ('color','coated','crack','indent'):
        (root/'configs'/f'{task}.json').write_text(json.dumps({'0':'positive','1':'negative'}))
    for i in range(40):
        name=f'source{i}.png'
        image(root/'data/tongue_indent_seg'/('positive' if i%2 else 'negative')/name,i+10)
        image(root/'datasets/tongue_detect/images/train'/name,i+10)
        labels=root/'datasets/tongue_detect/labels/train'
        labels.mkdir(parents=True,exist_ok=True)
        (labels/Path(name).with_suffix('.txt')).write_text('1 0.5 0.5 0.2 0.2')
        image(root/'data/segmentation/images'/name,i+10)
        image(root/'data/segmentation/masks'/name,255)


def test_content_and_source_disjoint_across_all_models(tmp_path):
    corpus(tmp_path)
    # Renamed identical image connects two distinct source names.
    image(tmp_path/'data/tongue_indent_seg/negative/renamed.png',10)
    image(tmp_path/'data/tongue_indent_seg/positive/source1__aug1.png',100)
    result=prepare(tmp_path,tmp_path/'out',workers=2)
    seen={}
    for model in ('classification','detection','segmentation'):
        data,digest,_=read_manifest(tmp_path/'out'/f'{model}.json',tmp_path)
        for split,rows in data['partitions'].items():
            for row in rows:
                for identity in (row['group'],row['pixel_sha256']):
                    assert seen.setdefault(identity,split)==split
                if split!='train': assert '__aug' not in row['path']
    ds=MultiTaskTongueDataset(project_root=str(tmp_path),manifest_path='out/classification.json',img_size=12)
    train,val=group_split(ds,.15,42,validation_dataset=ds.with_augmentation(False))
    assert len(train) and len(val) and ds.split_indices['test']
    path=Path(ds.img_paths[ds.file_list[0]])
    image(path,200)
    with pytest.raises(ValueError,match='changed'): ds[0]


def test_conflicting_same_name_is_excluded_without_changing_originals(tmp_path):
    corpus(tmp_path)
    path=tmp_path/'data/tongue_color_seg/positive/source1.png'
    image(path,200)
    before=hashlib.sha256(path.read_bytes()).hexdigest()
    result=prepare(tmp_path,tmp_path/'out',workers=2)
    assert result['conflicts']
    for model in result['models']:
        data,_,_=read_manifest(tmp_path/'out'/f'{model}.json',tmp_path)
        assert all('source1.png' not in row['path'] for rows in data['partitions'].values() for row in rows)
    assert hashlib.sha256(path.read_bytes()).hexdigest()==before


def test_checkpoint_manifest_identity_is_required():
    with pytest.raises(ValueError,match='retrain'): check_checkpoint_manifest({},'new')
    with pytest.raises(ValueError,match='img_size'):
        check_checkpoint_manifest({'manifest_sha256':'new','img_size':224},'new',img_size=300)


def test_numpy_metric_checkpoint_loads_without_unrestricted_pickle(tmp_path):
    import numpy as np
    import torch
    from src.utils.training_manifest import load_training_checkpoint
    path=tmp_path/'metric.pth'
    torch.save({'selection_score':np.float64(.7),'weight':torch.ones(2)},path)
    assert float(load_training_checkpoint(path)['selection_score'])==.7


def test_default_recovery_stops_after_one_validation_baseline(tmp_path,monkeypatch):
    import scripts.run_model_recovery as recovery
    manifest_dir=tmp_path/'outputs/training_data_v3'
    manifest_dir.mkdir(parents=True)
    for model in ('classification','segmentation','detection'):
        partitions={s:[{'group':s,'pixel_sha256':s}] for s in ('train','val','test')}
        (manifest_dir/(model+'.json')).write_text(json.dumps({'schema':'tongue-training-v2','partitions':partitions}))
    calls=[]
    def fake_run(command,**kwargs):
        calls.append(command)
        if 'src.multitask.test_eval' in command:
            Path(command[command.index('--out')+1]).write_text(json.dumps({'tta':{'indent':{'macro_f1':.7}}}))
    monkeypatch.setattr(recovery,'ROOT',tmp_path)
    monkeypatch.setattr(recovery.subprocess,'run',fake_run)
    recovery.run(tmp_path/'run')
    status=json.loads((tmp_path/'run/status.json').read_text())
    assert status['state']=='baseline_complete_queue_paused'
    assert len(calls)==3
    assert not any('test'==arg for call in calls for arg in call)
    assert not any('src.detection.train' in call or 'src.segmentation.train_unet' in call for call in calls)
