"""Loss scaling must not depend on whether smoothing or class weights are used."""
import pytest
import torch
from src.multitask.loss import focal_loss


@pytest.mark.parametrize('smoothing',[0.,.05])
def test_alpha_scales_loss_in_both_smoothing_modes(smoothing):
    logits=torch.tensor([[.4,-.2]],requires_grad=True)
    target=torch.tensor([0])
    base=focal_loss(logits,target,alpha=1.,label_smoothing=smoothing)
    scaled=focal_loss(logits,target,alpha=.25,label_smoothing=smoothing)
    assert scaled.item()==pytest.approx(base.item()*.25)
    scaled.backward()
    assert torch.isfinite(logits.grad).all()


@pytest.mark.parametrize('smoothing',[0.,.05])
def test_target_class_weight_is_linear_not_inside_focal_probability(smoothing):
    logits=torch.zeros(1,2)
    target=torch.tensor([0])
    base=focal_loss(logits,target,label_smoothing=smoothing)
    weighted=focal_loss(logits,target,weight=torch.tensor([2.,1.]),label_smoothing=smoothing)
    assert weighted.item()==pytest.approx(2*base.item())
