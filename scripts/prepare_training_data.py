"""Audit originals without modifying them; freeze content/source-disjoint splits.

Writes manifests and YOLO image lists, never moves or relabels source files.
Byte hashes plus decoded RGB pixel hashes connect renamed copies. Source names
also connect offline augmentations across classification, detection and masks.
Patient identity is unavailable: these are image/source, not patient splits.
"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path
import random
import sys

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.utils.training_manifest import source_key


class Components:
    def __init__(self):
        self.parent = {}

    def find(self, key):
        self.parent.setdefault(key, key)
        if self.parent[key] != key:
            self.parent[key] = self.find(self.parent[key])
        return self.parent[key]

    def join(self, a, b):
        a, b = self.find(a), self.find(b)
        if a != b:
            self.parent[max(a, b)] = min(a, b)


def inspect_image(path):
    raw = path.read_bytes()
    with Image.open(io.BytesIO(raw)) as image:
        image = ImageOps.exif_transpose(image).convert('RGB')
        pixels = str(image.size).encode() + image.tobytes()
    return {'sha256': hashlib.sha256(raw).hexdigest(),
            'pixel_sha256': hashlib.sha256(pixels).hexdigest()}


def prepare(root, output, seed=42, val_ratio=.15, test_ratio=.15, workers=8):
    root, output = Path(root).resolve(), Path(output).resolve()
    if any((output/(model+'.json')).exists() for model in ('classification','detection','segmentation')):
        raise FileExistsError('Frozen manifests already exist; use a new output directory for a new dataset')
    if not 0 < val_ratio < 1 or not 0 < test_ratio < 1 or val_ratio + test_ratio >= 1:
        raise ValueError('Invalid partition ratios')
    records, paths = [], set()
    def add(model, path, **extra):
        paths.add(path)
        records.append({'model': model, 'path': path.relative_to(root).as_posix(), **extra})
    extensions = {'.jpg', '.jpeg', '.png'}
    for task in ('color', 'coated', 'crack', 'indent'):
        classes = json.loads((root / 'configs' / (task + '.json')).read_text())
        for label, name in classes.items():
            for path in sorted((root / 'data' / ('tongue_' + task + '_seg') / name).glob('*')):
                if path.suffix.lower() in extensions:
                    add('classification', path, task=task, label=int(label))
    for split in ('train', 'val', 'test'):
        for path in sorted((root / 'datasets/tongue_detect/images' / split).glob('*')):
            if path.suffix.lower() in extensions:
                label = root / 'datasets/tongue_detect/labels' / split / (path.stem + '.txt')
                if not label.is_file():
                    raise ValueError('Missing detection label: ' + str(label))
                text = label.read_text().strip()
                normalized = []
                for line in text.splitlines():
                    values = line.split()
                    if len(values) != 5 or values[0] not in {'0','1','2','3'}:
                        raise ValueError('Invalid box: ' + str(label))
                    xywh = [float(x) for x in values[1:]]
                    if not all(0 <= x <= 1 for x in xywh) or min(xywh[2:]) <= 0:
                        raise ValueError('Invalid box coordinates: ' + str(label))
                    normalized.append([int(values[0]), *xywh])
                add('detection', path, label_path=label.relative_to(root).as_posix(),
                    annotation=hashlib.sha256(json.dumps(sorted(normalized)).encode()).hexdigest())
    for path in sorted((root / 'data/segmentation/images').glob('*.png')):
        mask = root / 'data/segmentation/masks' / path.name
        if not mask.is_file():
            raise ValueError('Missing segmentation mask: ' + str(mask))
        add('segmentation', path, mask_path=mask.relative_to(root).as_posix(),
            annotation=inspect_image(mask)['pixel_sha256'])
    paths = sorted(paths)
    print('Hashing {} image files'.format(len(paths)), flush=True)
    info = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for index, (path, result) in enumerate(zip(paths, pool.map(inspect_image, paths)), 1):
            info[path.relative_to(root).as_posix()] = result
            if index % 2000 == 0:
                print('Hashed {}/{}'.format(index, len(paths)), flush=True)
    components, owners = Components(), {}
    for record in records:
        record.update(info[record['path']])
        record['source'] = source_key(record['path'])
        path = record['path']
        components.find(path)
        identities = [('pixels', record['pixel_sha256']), ('bytes', record['sha256'])]
        if record['source']:
            identities.append(('source', record['source']))
        for identity in identities:
            if identity in owners:
                components.join(path, owners[identity])
            else:
                owners[identity] = path
    conflicts, bad_groups = [], set()
    def conflict(reason, items):
        conflicts.append({'reason': reason, 'paths': sorted({r['path'] for r in items})})
        bad_groups.update(components.find(r['path']) for r in items)
    names = defaultdict(list)
    labels = defaultdict(list)
    annotations = defaultdict(list)
    for record in records:
        if record['model'] == 'classification':
            names[Path(record['path']).name].append(record)
            labels[(record['task'], record['pixel_sha256'])].append(record)
        else:
            annotations[(record['model'], record['pixel_sha256'])].append(record)
    for items in names.values():
        if len({r['pixel_sha256'] for r in items}) > 1:
            conflict('same classification filename has different images', items)
    for items in labels.values():
        if len({r['label'] for r in items}) > 1:
            conflict('identical image has contradictory class labels', items)
    for items in annotations.values():
        if len({r['annotation'] for r in items}) > 1:
            conflict('identical image has contradictory boxes/masks', items)
    group_ids = sorted({components.find(r['path']) for r in records} - bad_groups)
    random.Random(seed).shuffle(group_ids)
    n_test, n_val = max(1, int(len(group_ids)*test_ratio)), max(1, int(len(group_ids)*val_ratio))
    # Iterative multilabel stratification uses original-image label support only.
    # It does not optimize or inspect model predictions or held-out scores.
    features = defaultdict(set)
    for record in records:
        group = components.find(record['path'])
        if (group not in bad_groups and record['model'] == 'classification'
                and record['source'] is not None and '__aug' not in Path(record['path']).stem):
            features[group].add((record['task'],record['label']))
    capacity = {'test':n_test,'val':n_val,'train':len(group_ids)-n_test-n_val}
    feature_total = Counter(feature for group in group_ids for feature in features[group])
    needs = {s:{f:n*capacity[s]/len(group_ids) for f,n in feature_total.items()} for s in capacity}
    remaining = set(group_ids)
    rank = {g:i for i,g in enumerate(group_ids)}
    assignment = {}
    while remaining:
        frequency = Counter(f for g in remaining for f in features[g])
        rare = min(frequency,key=lambda f:(frequency[f],f)) if frequency else None
        batch = sorted((g for g in remaining if rare in features[g]),key=rank.get) if rare else sorted(remaining,key=rank.get)
        for group in batch:
            available = [s for s in capacity if capacity[s]>0]
            split = max(available,key=lambda s:(needs[s][rare],capacity[s])) if rare else max(available,key=capacity.get)
            assignment[group]=split
            capacity[split]-=1
            for feature in features[group]:
                needs[split][feature]-=1
            remaining.remove(group)
    models = {m: {'train': [], 'val': [], 'test': []}
              for m in ('classification', 'detection', 'segmentation')}
    merged = {}
    excluded = Counter()
    for record in records:
        group = components.find(record['path'])
        if group in bad_groups:
            excluded['conflicting_source_records'] += 1
            continue
        split = assignment[group]
        stem = Path(record['path']).stem
        if split != 'train' and (record['source'] is None or '__aug' in stem):
            excluded['holdout_offline_augmentations'] += 1
            continue
        key = (record['model'], record['pixel_sha256'])
        if key in merged:
            if record['model'] == 'classification':
                merged[key]['labels'][record['task']] = record['label']
            excluded['duplicate_records'] += 1
            continue
        item = {k:record[k] for k in ('path', 'sha256', 'pixel_sha256')}
        item['group'] = hashlib.sha256(group.encode()).hexdigest()
        if record['model'] == 'classification':
            item['labels'] = {record['task']:record['label']}
        else:
            field = 'label_path' if record['model'] == 'detection' else 'mask_path'
            item[field] = record[field]
            item['annotation_sha256'] = hashlib.sha256((root / record[field]).read_bytes()).hexdigest()
        merged[key] = item
        models[record['model']][split].append(item)
    output.mkdir(parents=True, exist_ok=True)
    summary = {'seed': seed, 'val_ratio': val_ratio, 'test_ratio': test_ratio,
               'group_count':len(group_ids), 'excluded':dict(excluded), 'conflicts':conflicts,
               'limitation':'Source/image-disjoint; patient identities and perceptual near-duplicates are not verified.',
               'models':{}}
    for model, partitions in models.items():
        if any(not rows for rows in partitions.values()):
            raise ValueError('Empty partition for ' + model)
        manifest = {'schema':'tongue-training-v2', 'model':model, 'seed':seed,
                    'val_ratio':val_ratio, 'test_ratio':test_ratio, 'partitions':partitions}
        if model == 'classification':
            manifest['class_names'] = {t:json.loads((root/'configs'/f'{t}.json').read_text())
                                       for t in ('color','coated','crack','indent')}
        raw = json.dumps(manifest, ensure_ascii=False, indent=2).encode('utf-8')
        (output / (model + '.json')).write_bytes(raw)
        summary['models'][model] = {'manifest_sha256':hashlib.sha256(raw).hexdigest(),
                                   'counts':{s:len(rows) for s,rows in partitions.items()}}
        if model == 'classification':
            summary['models'][model]['class_support'] = {
                s:{t:dict(Counter(str(row['labels'][t]) for row in rows if t in row['labels']))
                   for t in ('color','coated','crack','indent')} for s,rows in partitions.items()}
    for split, rows in models['detection'].items():
        (output / ('detection_' + split + '.txt')).write_text(
            ''.join(str(root/row['path'])+'\n' for row in rows), encoding='utf-8')
    (output / 'detection.yaml').write_text(
        '\n'.join(f'{s}: {json.dumps(str(output/("detection_"+s+".txt")))}' for s in ('train','val','test'))
        + '\nnames:\n  0: crack\n  1: indent\n  2: petechiae\n  3: abnormal_coating\n', encoding='utf-8')
    (output/'audit.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({m:v['counts'] for m,v in summary['models'].items()}), flush=True)
    print('Frozen manifests:', output, flush=True)
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', default='outputs/training_data_v3')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    prepare(ROOT, ROOT/args.output, args.seed, workers=args.workers)
