"""Training regressions run entirely under pytest's temporary directory."""
import json
from types import SimpleNamespace

import pytest
import torch
from PIL import Image
from torch.utils.data import Dataset

import src.multitask.train as training
from src.multitask.dataset import MultiTaskTongueDataset
from src.multitask.loss import MultiTaskLoss


def test_evaluate_counts_valid_zero_labels_among_missing_labels():
    class Model(torch.nn.Module):
        def forward(self, x):
            return {'indent': torch.tensor([[2., 0.]] * len(x))}
    batch = (torch.zeros(4, 3, 2, 2), {'indent': torch.tensor([0, -1, -1, -1])})
    assert training.evaluate(Model(), [batch], torch.device('cpu'), ['indent']) == {'indent': 1.0}


def test_validation_view_is_deterministic_and_preserves_group_split(tmp_path):
    (tmp_path / 'images' / 'normal').mkdir(parents=True)
    (tmp_path / 'classes.json').write_text(json.dumps({'0': 'normal'}))
    for i in range(10):
        for suffix in ('', '__aug1'):
            Image.new('RGB', (16, 16), (100, 80, 60)).save(tmp_path / 'images' / 'normal' / f'{i}{suffix}.png')
    dataset = MultiTaskTongueDataset(
        task_configs={'indent': {'data_dir': 'images', 'class_indices': 'classes.json'}},
        project_root=str(tmp_path), augment=True, img_size=16)
    train, val = training.group_split(dataset, .2, 42, validation_dataset=dataset.with_augmentation(False))
    assert train.dataset is not val.dataset
    assert train.dataset.augment and not val.dataset.augment
    assert torch.equal(val[0][0], val[0][0])
    keys = lambda subset: {training._source_key(subset.dataset.file_list[i]) for i in subset.indices}
    assert keys(train).isdisjoint(keys(val))


def test_mixup_missing_labels_select_corresponding_logits_on_each_side():
    logits = torch.tensor([[10., 0.], [0., 10.]], requires_grad=True)
    criterion = MultiTaskLoss(['indent'], use_uncertainty_weighting=False, label_smoothing=0.)
    loss, _ = training.masked_mixup_loss(criterion, {'indent': logits},
                                        {'indent': torch.tensor([0, -1])},
                                        {'indent': torch.tensor([-1, 1])}, .5)
    assert loss.item() < .001
    loss.backward()
    assert logits.grad is not None


@pytest.mark.parametrize('mixup,cutmix,seed', [(0., 0., 42), (.2, 0., 42), (0., 1., 0)])
def test_cpu_training_completes_and_saves_only_temporary_weights(tmp_path, monkeypatch, mixup, cutmix, seed):
    class TinyDataset(Dataset):
        def __init__(self, **kwargs):
            self.task_names = ['indent']
            self.task_configs = {'indent': {'class_indices': 'unused.json'}}
            self.reverse_indices = {'indent': {'positive': 0, 'negative': 1}}
            self.task_file_labels = {'indent': {f'{i}.png': i % 2 for i in range(10)}}
        def __len__(self): return 10
        def get_file_list(self): return list(self.task_file_labels['indent'])
        def __getitem__(self, i): return torch.ones(3, 2, 2) * (i + 1), {'indent': i % 2}
        def with_augmentation(self, augment): return TinyDataset()
        collate_fn = staticmethod(MultiTaskTongueDataset.collate_fn)
    class TinyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(12, 2)
        def forward(self, x, **kwargs): return {'indent': self.linear(x.flatten(1))}
    class Writer:
        def __init__(self, *args): pass
        def add_scalar(self, *args): pass
    model = TinyModel()
    before = model.linear.weight.detach().clone()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(training, '__file__', str(tmp_path / 'src' / 'multitask' / 'train.py'))
    monkeypatch.setattr(training, 'MultiTaskTongueDataset', TinyDataset)
    monkeypatch.setattr(training, 'create_multitask_model', lambda **kwargs: model)
    monkeypatch.setattr(training, 'SummaryWriter', Writer)
    args = SimpleNamespace(device='cpu', seed=seed, val_seed=42, deterministic=False,
                           img_size=2, color_focus_aug=False, val_ratio=.2, num_workers=0,
                           batch_size=4, backbone='b0', class_weighted_loss=False,
                           weak_class_boost='', tag='regression', focal_loss=False,
                           no_uncertainty_weighting=True, label_smoothing=0., focal_alpha=.25,
                           focal_gamma=2., color_contrast_loss=0., lr=.001, epochs=1,
                           patience=2, resume=False, mixup_alpha=mixup, cutmix_alpha=cutmix,
                           max_minutes=0.)
    training.train(args)
    assert not torch.equal(before, model.linear.weight)
    checkpoint = tmp_path / 'weights' / 'multitask' / 'multitask_resume_regression.pt'
    assert checkpoint.exists()
    saved = torch.load(checkpoint, weights_only=True)
    assert saved['val_seed'] == 42
    assert saved['loss_version'] == training.LOSS_VERSION
    assert saved['classifier_input_profile'] == 'segmented_rgb_square_v1'
    assert saved['training_config']['seed'] == seed
    # Resuming must reject objective changes before taking another optimizer step.
    unchanged = checkpoint.read_bytes()
    args.resume = True
    args.label_smoothing = .2
    with pytest.raises(ValueError, match='training configuration'):
        training.train(args)
    assert checkpoint.read_bytes() == unchanged


def test_multiseed_plan_fixes_holdout_and_uses_distinct_tagged_weights(tmp_path):
    from scripts.run_multiseed_comparison import build_plan
    plan = build_plan('comparison', [7, 42, 2024], output_dir=tmp_path)
    assert len({run['tag'] for run in plan['runs']}) == 3
    for run in plan['runs']:
        for key in ('train_command', 'evaluate_command'):
            command = run[key]
            assert command[command.index('--val-seed') + 1] == '42'
        assert 'best_multitask.pth' not in run['evaluate_command']


def test_multiseed_aggregate_reports_mean_std_and_class_metrics(tmp_path):
    from scripts.run_multiseed_comparison import build_plan, aggregate
    plan = build_plan('comparison', [7, 42, 2024], output_dir=tmp_path)
    for run, score in zip(plan['runs'], [.7, .8, .9]):
        metrics = {'accuracy': score, 'macro_f1': score, 'macro_precision': score,
                   'macro_recall': score, 'confusion_matrix': [[5, 0], [2, 3]],
                   'per_class': {'0': {'precision': score, 'recall': score, 'f1': score, 'support': 5}}}
        report = {'val_seed': 42, 'val_ratio': .2, 'training_seed': run['seed'],
                  'decision_rules': plan['decision_rules'], 'class_names': {'indent': {'0': 'indentation'}},
                  'standard': {'indent': metrics}, 'tta': {'indent': metrics}}
        from pathlib import Path
        Path(run['report']).write_text(json.dumps(report), encoding='utf-8')
    summary = aggregate(plan)
    assert summary['tta']['indent']['accuracy']['mean'] == pytest.approx(.8)
    assert summary['tta']['indent']['accuracy']['std'] == pytest.approx(.1)
    assert summary['tta']['indent']['per_class']['0']['support_per_run'] == 5
    assert summary['tta']['indent']['confusion_matrix_sum_over_runs'] == [[15, 0], [6, 9]]


def test_evaluation_reads_validation_seed_and_rejects_mismatched_split():
    from src.multitask.test_eval import resolve_validation_seed
    assert resolve_validation_seed({'seed': 7, 'val_seed': 42}) == 42
    assert resolve_validation_seed({'seed': 7}) == 7
    assert resolve_validation_seed({}) == 42
    with pytest.raises(ValueError, match='val-seed'):
        resolve_validation_seed({'seed': 7, 'val_seed': 42}, 7)
