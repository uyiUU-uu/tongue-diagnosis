"""Shared classifier decisions for online inference and offline evaluation."""
import torch

TASK_THRESHOLDS = {'indent': 0.37, 'crack': 0.58}


def probabilities_from_logits(logits, flipped_logits=None):
    """Average probabilities, rather than logits, for horizontal-flip TTA."""
    original = torch.softmax(logits, dim=-1)
    if flipped_logits is None:
        return original
    return (original + torch.softmax(flipped_logits, dim=-1)) / 2.0


def classes_from_probabilities(task_name, probabilities, *, use_thresholds=True):
    """Support both a single sample and batches; positive binary class is 0."""
    threshold = TASK_THRESHOLDS.get(task_name) if use_thresholds else None
    if threshold is not None and probabilities.shape[-1] == 2:
        return torch.where(probabilities[..., 0] > threshold, 0, 1)
    return probabilities.argmax(dim=-1)
