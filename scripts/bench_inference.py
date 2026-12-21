"""Repeated inference measurements; historical detection/RGB outputs need rebaselining."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
CONTRACT_VERSION = 2


def default_images():
    images = []
    directories = [PROJECT_ROOT / 'data' / 'tongue_color' / name for name in ('red', 'crimson', 'white')]
    directories.append(PROJECT_ROOT / 'datasets' / 'tongue_detect' / 'images' / 'train')
    for directory in directories:
        if directory.is_dir():
            candidates = sorted(p for p in directory.iterdir() if p.suffix.lower() in ('.jpg', '.jpeg', '.png'))
            if candidates:
                images.append(str(candidates[0]))
    return images


def latency_stats(samples):
    if not samples:
        return {}
    return {'samples_ms': [round(value, 3) for value in samples],
            'p50_ms': round(float(np.percentile(samples, 50)), 3),
            'p95_ms': round(float(np.percentile(samples, 95)), 3)}


def run_inference(svc, image_paths, *, repeats=5, warmup=1, generate_gradcam=False, include_images=False):
    import torch
    cuda = svc.mm.device.type == 'cuda'
    results = []
    for path in image_paths:
        image_bytes = Path(path).read_bytes()
        item = {'image': os.path.relpath(path, PROJECT_ROOT), 'status': 'ok'}
        timings = []
        try:
            for _ in range(warmup):
                svc.predict(image_bytes, generate_gradcam=generate_gradcam, include_images=include_images)
            if cuda:
                torch.cuda.synchronize(svc.mm.device)
                torch.cuda.reset_peak_memory_stats(svc.mm.device)
            for _ in range(repeats):
                if cuda:
                    torch.cuda.synchronize(svc.mm.device)
                start = time.perf_counter()
                result = svc.predict(image_bytes, generate_gradcam=generate_gradcam, include_images=include_images)
                if cuda:
                    torch.cuda.synchronize(svc.mm.device)
                timings.append((time.perf_counter() - start) * 1000)
            item.update({task: [value.name_raw, round(value.probability, 6)] for task, value in result.classifications.items()})
            item['rejected'] = result.diagnosis.rejected
            item['det_boxes'] = len(result.detection.get('boxes', []))
            item['image_kinds'] = sorted(result.images)
            if cuda:
                item['peak_allocated_mb'] = round(torch.cuda.max_memory_allocated(svc.mm.device) / 2**20, 3)
                item['peak_reserved_mb'] = round(torch.cuda.max_memory_reserved(svc.mm.device) / 2**20, 3)
        except Exception as exc:
            item.update(status='error', error_type=type(exc).__name__, error=str(exc))
        item.update(latency_stats(timings))
        results.append(item)
    return results


def compare(before_path, after_path):
    before = json.loads(Path(before_path).read_text(encoding='utf-8'))
    after = json.loads(Path(after_path).read_text(encoding='utf-8'))
    if before.get('contract_version') != CONTRACT_VERSION or after.get('contract_version') != CONTRACT_VERSION:
        print('Baseline uses different detection/RGB semantics; record a corrected baseline first.')
        return False
    if before.get('weights_sha256') != after.get('weights_sha256'):
        print('Model weights differ; comparison cannot establish performance-only output stability.')
        return False
    old = {item['image']: item for item in before['images']}
    new = {item['image']: item for item in after['images']}
    if old.keys() != new.keys():
        print('Image sets differ; comparison refused.')
        return False
    valid = True
    for name, previous in old.items():
        current = new[name]
        differences = []
        if previous.get('status') != 'ok' or current.get('status') != 'ok':
            differences.append('image did not complete both runs')
        else:
            for task in ('color', 'coated', 'crack', 'indent'):
                if previous[task][0] != current[task][0] or abs(previous[task][1] - current[task][1]) > 1e-4:
                    differences.append(task)
            for field in ('rejected', 'det_boxes'):
                if previous[field] != current[field]:
                    differences.append(field)
        valid = valid and not differences
        print('{} {} {}'.format('DIFF' if differences else 'OK', name, ', '.join(differences)))
        if 'p50_ms' in previous and 'p50_ms' in current:
            print('  P50 {:.1f} -> {:.1f} ms; P95 {:.1f} -> {:.1f} ms'.format(previous['p50_ms'], current['p50_ms'], previous['p95_ms'], current['p95_ms']))
    return valid


def weight_hashes():
    from api.config import settings
    hashes = {}
    for name, path in [('segmentation', settings.segmentation_weight), ('multitask', settings.multitask_weight), ('detection', settings.detection_weight)]:
        if path.exists():
            digest = hashlib.sha256()
            with path.open('rb') as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b''):
                    digest.update(chunk)
            hashes[name] = digest.hexdigest()
    return hashes


def main():
    parser = argparse.ArgumentParser(description='Inference latency and memory benchmark')
    parser.add_argument('--output')
    parser.add_argument('--compare')
    parser.add_argument('--image', action='append')
    parser.add_argument('--repeats', type=int, default=5)
    parser.add_argument('--warmup', type=int, default=1)
    parser.add_argument('--gradcam', action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument('--include-images', action=argparse.BooleanOptionalAction, default=False)
    args = parser.parse_args()
    if args.repeats < 1 or args.warmup < 0:
        parser.error('repeats must be positive and warmup must be nonnegative')
    if args.compare:
        if not args.output:
            parser.error('--compare requires --output with an existing result file')
        raise SystemExit(0 if compare(args.compare, args.output) else 1)
    from api.services.model_manager import ModelManager
    from api.services.inference_service import InferenceService
    svc = InferenceService(ModelManager())
    paths = args.image or default_images()
    if not paths:
        parser.error('No images found; specify --image')
    results = run_inference(svc, paths, repeats=args.repeats, warmup=args.warmup, generate_gradcam=args.gradcam, include_images=args.include_images)
    payload = {'contract_version': CONTRACT_VERSION, 'weights_sha256': weight_hashes(),
               'device': str(svc.mm.device), 'generate_gradcam': args.gradcam,
               'include_images': args.include_images, 'repeats': args.repeats,
               'warmup': args.warmup, 'images': results,
               'summary': latency_stats([t for item in results for t in item.get('samples_ms', [])]),
               'success_count': sum(item['status'] == 'ok' for item in results)}
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
        print('Saved:', output.resolve())
    print(json.dumps({'device': payload['device'], 'success_count': payload['success_count'], 'summary': payload['summary']}, ensure_ascii=False))
    if payload['success_count'] == 0:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
