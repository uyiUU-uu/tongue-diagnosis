"""Contracts for probability masks and preserving the whole classification crop."""
from types import SimpleNamespace
import json
import numpy as np
from PIL import Image
import pytest
import torch
from torchvision import transforms

from src.segmentation.inference import TongueSegmenter
from src.multitask.dataset import MultiTaskTongueDataset
from api.services.inference_service import InferenceService


def test_segmenter_thresholds_probabilities_once():
    probabilities = torch.tensor([[[[0., .01, .1, .5], [.5001, .7, .9, 1.]]]])
    segmenter = TongueSegmenter.__new__(TongueSegmenter)
    segmenter.device = torch.device('cpu')
    segmenter.transform = transforms.ToTensor()
    segmenter.model = lambda tensor: probabilities
    mask = segmenter.predict_mask(Image.new('RGB', (4, 2)))
    assert mask.tolist() == [[0, 0, 0, 0], [255, 255, 255, 255]]


@pytest.mark.parametrize('size', [(180,60), (60,180), (80,80)])
def test_live_and_dataset_transforms_preserve_same_whole_image(tmp_path,size):
    directory=tmp_path/'images/normal'
    directory.mkdir(parents=True)
    (tmp_path/'classes.json').write_text(json.dumps({'0':'normal'}))
    pixels=np.zeros((size[1],size[0],3),dtype=np.uint8)
    pixels[:,:size[0]//3,0]=255
    pixels[:,size[0]//3:2*size[0]//3,1]=255
    pixels[:,2*size[0]//3:,2]=255
    image=Image.fromarray(pixels)
    image.save(directory/'sample.png')
    dataset=MultiTaskTongueDataset(task_configs={'indent':{'data_dir':'images','class_indices':'classes.json'}},
                                 project_root=str(tmp_path),augment=False,img_size=64)
    service=InferenceService(SimpleNamespace(detector=None,device=torch.device('cpu'),classifier_img_size=64))
    expected,_=dataset[0]
    assert torch.equal(service.transform(image),expected)
    # Both outer thirds survive; center cropping a wide image loses them.
    assert expected[0,:,0].mean()>expected[1,:,0].mean()
    assert expected[2,:,-1].mean()>expected[1,:,-1].mean()


def test_recorded_crop_profile_does_not_add_untrained_photometry(monkeypatch):
    from src.utils.transforms import MULTITASK_INPUT_PROFILE
    import api.services.inference_service as inference
    service=InferenceService(SimpleNamespace(detector=None,device=torch.device('cpu'),
        classifier_img_size=64,classifier_input_profile=MULTITASK_INPUT_PROFILE))
    def unexpected(*args): raise AssertionError('Extra photometry was not trained')
    monkeypatch.setattr(inference,'preprocess_tongue_image',unexpected)
    monkeypatch.setattr(service,'_mask_guided_enhance',unexpected)
    image=Image.new('RGB',(120,40),(180,70,60))
    assert np.array_equal(service._prepare_classifier_crop(image,Image.new('L',image.size,255)),image)


def test_unknown_crop_profile_fails_instead_of_guessing():
    service=InferenceService(SimpleNamespace(detector=None,device=torch.device('cpu'),
        classifier_input_profile='unknown_future'))
    with pytest.raises(ValueError,match='Unsupported'):
        service._prepare_classifier_crop(Image.new('RGB',(8,8)),Image.new('L',(8,8)))
