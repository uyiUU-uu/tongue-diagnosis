"""Contract and optional-image regressions using actual result classes."""
import io
import threading
from types import SimpleNamespace

import pytest
import torch
from PIL import Image

from api.schemas.responses import ClassificationResult
from api.services.classification import classify
from api.services.diagnosis_engine import DiagnosisEngine
import api.services.inference_service as inference
from api.services.postprocess import fuse_with_detection, enhance_indent_prediction
from src.detection.predictor import (
    DetectionResult, DetectionBox, DetectionPredictor, DETECTION_CLASS_NAMES,
)
from src.multitask.test_eval import evaluate_model


def classification(task, raw, probability=.8):
    return ClassificationResult(name=task, name_raw=raw, probability=probability,
                                probs=[probability, 1 - probability])


def detection(*class_ids, bbox=(40, 40, 60, 60)):
    result = DetectionResult()
    result.enabled = True
    result.image_width = result.image_height = 100
    result.boxes = [DetectionBox(i, DETECTION_CLASS_NAMES[i], .95, *bbox)
                    for i in class_ids]
    return result


def test_real_detection_contract_fuses_positive_boxes():
    result = detection(0, 1)
    classes = {'crack': classification('crack', 'crack'),
               'indent': classification('indent', 'indentation')}
    fused = fuse_with_detection(classes, result)
    assert result.to_dict()['image_width'] == 100
    for task in classes:
        assert fused[task].probability == pytest.approx(.8 * 1.08)
        assert fused[task].conflict == ''


@pytest.mark.parametrize('bbox,factor', [((40, 40, 60, 60), .7), ((0, 0, 20, 20), 1.15)])
def test_real_bbox_spatial_enhancement(bbox, factor, monkeypatch):
    monkeypatch.setattr(inference.settings, 'indent_spatial_center_penalty', .7)
    result = enhance_indent_prediction(
        {'indent': classification('indent', 'indentation', .5)}, detection(1, bbox=bbox))
    assert result['indent'].probability == pytest.approx(.5 * factor)


def test_disabled_detector_does_not_create_false_conflicts():
    classes = {'crack': classification('crack', 'crack')}
    assert fuse_with_detection(classes, DetectionResult())['crack'].probability == .8
    assert classes['crack'].conflict == ''


def test_diagnosis_consumes_actual_detection_boxes():
    classes = {k: classification(k, v, .95) for k, v in
               [('color', 'red'), ('coated', 'white'), ('crack', 'normal'), ('indent', 'normal')]}
    base = DiagnosisEngine.generate(classes)
    detected = DiagnosisEngine.generate(classes, detection(2, 3))
    assert len(detected.warnings) == len(base.warnings) + 2


def test_detector_preserves_pil_rgb_and_dimensions():
    seen = {}
    def model(image, **kwargs):
        seen['image'], seen['device'] = image, kwargs['device']
        return []
    result = DetectionPredictor(model=model, device='cpu').predict(Image.new('RGB', (8, 6), (255, 0, 0)))
    assert isinstance(seen['image'], Image.Image)
    assert seen['image'].getpixel((0, 0)) == (255, 0, 0)
    assert seen['device'] == 'cpu'
    assert (result.to_dict()['image_width'], result.to_dict()['image_height']) == (8, 6)


class CountingModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = 0
        self.grad_modes = []

    def forward(self, tensor):
        self.calls += 1
        self.grad_modes.append(torch.is_grad_enabled())
        return {task: torch.tensor([[2., 1., 0.]]) if task in ('color', 'coated')
                else torch.tensor([[1., 2.]]) for task in ('color', 'coated', 'crack', 'indent')}


@pytest.mark.parametrize('generate_gradcam,include_images', [(False, False), (True, False), (False, True), (True, True)])
def test_optional_images_and_gradcam_skip_work(monkeypatch, generate_gradcam, include_images):
    model = CountingModel()
    slots = {'active': 0, 'cam': 0, 'encoded': 0}
    def acquire():
        slots['active'] += 1
        return True
    def release():
        slots['active'] -= 1
    mm = SimpleNamespace(multitask_model=model, detector=None, device=torch.device('cpu'),
                         gradcam_lock=threading.Lock(), acquire_inference_slot=acquire,
                         release_inference_slot=release)
    service = inference.InferenceService(mm)
    image = Image.new('RGB', (12, 12), (120, 120, 120))
    mask = Image.new('L', image.size, 255)
    monkeypatch.setattr(service, '_segment_with_validation',
                        lambda im: (image, image, mask, (image, (0, 0))))
    monkeypatch.setattr(service, '_mask_guided_enhance', lambda im, mask: im)
    monkeypatch.setattr(inference, 'preprocess_tongue_image', lambda im: im)
    monkeypatch.setattr(inference, 'assess_quality', lambda im: {'quality': 'good', 'is_blurry': False})
    monkeypatch.setattr(inference, 'detect_color_cast', lambda im: {'cast_ratio': 0, 'has_cast': False})
    service.transform = lambda im: torch.zeros(3, 8, 8)
    def cam(*args, **kwargs):
        slots['cam'] += 1
        return image
    def encode(*args):
        slots['encoded'] += 1
        return 'encoded'
    monkeypatch.setattr(service, '_generate_gradcam', cam)
    monkeypatch.setattr(inference, 'image_to_base64', encode)
    data = io.BytesIO()
    image.save(data, format='PNG')
    result = service.predict(data.getvalue(), generate_gradcam=generate_gradcam, include_images=include_images)
    assert model.calls == 2
    assert model.grad_modes == [False, False]
    assert slots['active'] == 0
    assert slots['cam'] == int(generate_gradcam)
    assert slots['encoded'] == (1 + int(generate_gradcam)) * int(include_images)
    assert ('gradcam' in result.images) == generate_gradcam
    assert result.segmented_image == ('encoded' if include_images else '')
    assert result.gradcam_image == ('encoded' if include_images and generate_gradcam else '')


def test_offline_tta_uses_same_probability_average_and_threshold():
    class TwoViews(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.calls = 0
        def forward(self, x):
            self.calls += 1
            # Averaging logits would cross crack's 0.58 threshold incorrectly.
            return {'crack': torch.tensor([[8., 6.]]) if self.calls % 2 else torch.tensor([[0., 1.]])}
    x = torch.zeros(1, 3, 2, 2)
    online = classify(TwoViews(), x, x)['crack']
    offline = evaluate_model(TwoViews(), [(x, {'crack': torch.tensor([1])})], torch.device('cpu'), ['crack'], use_tta=True)
    assert online.name_raw == 'normal'
    assert offline['crack']['preds'] == [1]


@pytest.mark.parametrize('module_name', ['src.multitask.threshold_opt', 'src.multitask.reeval_with_threshold'])
def test_threshold_tools_collect_same_tta_probabilities(module_name):
    import importlib
    module = importlib.import_module(module_name)
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.calls = 0
        def forward(self, x):
            self.calls += 1
            return {'crack': torch.tensor([[8., 6.]]) if self.calls == 1 else torch.tensor([[0., 1.]])}
    model = Model()
    batch = (torch.zeros(1, 3, 2, 2), {'crack': torch.tensor([1])})
    probabilities, labels = module.collect_predictions(model, [batch], torch.device('cpu'), ['crack'], use_tta=True)
    expected = (torch.softmax(torch.tensor([8., 6.]), 0) + torch.softmax(torch.tensor([0., 1.]), 0)) / 2
    assert probabilities['crack'][0] == pytest.approx(expected.numpy())
    assert labels['crack'].tolist() == [1]


def test_benchmark_rejects_historical_contract_and_different_image_sets(tmp_path):
    import json
    from scripts.bench_inference import compare, CONTRACT_VERSION
    old = tmp_path / 'before.json'
    new = tmp_path / 'after.json'
    old.write_text(json.dumps({'images': []}))
    new.write_text(json.dumps({'contract_version': CONTRACT_VERSION, 'images': []}))
    assert compare(old, new) is False
    old.write_text(json.dumps({'contract_version': CONTRACT_VERSION, 'images': [{'image': 'one.jpg'}]}))
    assert compare(old, new) is False
