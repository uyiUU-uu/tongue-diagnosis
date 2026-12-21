"""Frozen, content-checked training partitions shared by all model families."""
import hashlib
import json
from pathlib import Path


def source_key(name):
    stem = Path(name).stem
    return None if stem.startswith('aug_') else stem.split('__aug')[0]


def load_training_checkpoint(path, map_location='cpu'):
    """Read tensor checkpoints, including NumPy float64 metrics from early runs."""
    import numpy as np
    import torch
    with torch.serialization.safe_globals([np._core.multiarray.scalar, np.dtype,
                                           np.dtypes.Float64DType]):
        return torch.load(path, map_location=map_location, weights_only=True)


def read_manifest(path, root):
    path = Path(path)
    if not path.is_absolute():
        path = Path(root) / path
    raw = path.read_bytes()
    data = json.loads(raw)
    if data.get('schema') != 'tongue-training-v2':
        raise ValueError('Unsupported training manifest')
    if set(data['partitions']) != {'train', 'val', 'test'}:
        raise ValueError('Manifest must contain train, val and test')
    seen = {}
    for split, records in data['partitions'].items():
        for record in records:
            for key in ('group', 'pixel_sha256'):
                identity = (key, record[key])
                if identity in seen and seen[identity] != split:
                    raise ValueError('Content/source leakage in manifest')
                seen[identity] = split
    return data, hashlib.sha256(raw).hexdigest(), path.resolve()


def check_checkpoint_manifest(checkpoint, digest, *, img_size=None, backbone=None):
    if checkpoint.get('manifest_sha256') != digest:
        raise ValueError('Checkpoint was not trained with this exact manifest; retrain first')
    for key, value in [('img_size', img_size), ('backbone', backbone)]:
        if value is not None and checkpoint.get(key) != value:
            raise ValueError('Checkpoint {} differs from evaluation settings'.format(key))
