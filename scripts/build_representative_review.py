"""Select a small source-disjoint review packet from existing validation errors.

This script performs no inference, training, relabeling, image modification or
test-set prediction. Original/segmented pairs are exact same-name path matches;
their historical preprocessing lineage has not been independently verified.
"""
import argparse
from collections import Counter
import csv
import hashlib
import html
import json
import math
import os
from pathlib import Path, PurePosixPath
from urllib.parse import quote


ROOT = Path(__file__).resolve().parents[1]
FALSE_POSITIVE = 'false_positive_relative_to_existing_label'
FALSE_NEGATIVE = 'false_negative_relative_to_existing_label'
KINDS = (FALSE_POSITIVE, FALSE_NEGATIVE)
THRESHOLD = .37


def select_cases(review_rows, manifest, per_kind=20):
    """Deterministically sample high-confidence and boundary errors by group.

The less abundant error kind is selected first. Half its quota comes from the
highest error confidence, the rest from nearest to the existing threshold.
Source groups are used at most once across the entire packet, even when a
group has several paths or appears in both error kinds.
"""
    if not 1 <= per_kind <= 20:
        raise ValueError('per_kind must be between 1 and 20 (packet maximum: 40)')
    if manifest.get('schema') != 'tongue-training-v2' or manifest.get('model') != 'classification':
        raise ValueError('Expected frozen classification manifest')
    partitions = manifest['partitions']
    validation = {row['path']: row for row in partitions['val']}
    forbidden_groups = {row['group'] for name in ('train', 'test') for row in partitions[name]}
    if {row['group'] for row in validation.values()} & forbidden_groups:
        raise ValueError('Validation source group also appears in train/test')
    candidates = {kind: [] for kind in KINDS}
    skipped = Counter()
    for source in review_rows:
        record = validation.get(source['path'])
        if record is None:
            skipped['not_in_validation'] += 1
            continue
        label = int(source['existing_label'])
        probability = float(source['indent_probability'])
        prediction = int(source['predicted_label'])
        kind = source['kind']
        if not math.isfinite(probability) or not 0 <= probability <= 1:
            raise ValueError('Invalid probability in validation review')
        if label != record['labels'].get('indent'):
            raise ValueError('Review label differs from the frozen validation label')
        expected_prediction = 0 if probability > THRESHOLD else 1
        expected_kind = (FALSE_POSITIVE if label == 1 and prediction == 0 else
                         FALSE_NEGATIVE if label == 0 and prediction == 1 else None)
        if prediction != expected_prediction or kind != expected_kind:
            raise ValueError('Review error does not match existing threshold/labels')
        row = {
            'source_case_id': source['case_id'],
            'partition': 'val',
            'group': record['group'],
            'segmented_path': source['path'],
            'existing_label': label,
            'predicted_label': prediction,
            'indent_probability': probability,
            'error_confidence': probability if kind == FALSE_POSITIVE else 1 - probability,
            'threshold_distance': abs(probability - THRESHOLD),
            'kind': kind,
            'decision': 'pending',
            'corrected_label': '',
            'reviewer': '',
            'notes': '',
        }
        candidates[kind].append(row)
    # Scarce kinds get first choice when source groups overlap across kinds.
    kind_order = sorted(KINDS, key=lambda kind: (len({r['group'] for r in candidates[kind]}), kind))
    selected, used_groups = [], set()
    for kind in kind_order:
        rows = candidates[kind]
        high = sorted(rows, key=lambda r: (-r['error_confidence'], r['segmented_path'], r['source_case_id']))
        boundary = sorted(rows, key=lambda r: (r['threshold_distance'], r['segmented_path'], r['source_case_id']))
        target_high = (per_kind + 1) // 2
        target_boundary = per_kind - target_high
        for ordered, quota, stratum in ((high, target_high, 'high_error_confidence'),
                                         (boundary, target_boundary, 'near_existing_threshold')):
            added = 0
            for candidate in ordered:
                if added >= quota:
                    break
                if candidate['group'] in used_groups:
                    continue
                selected.append({**candidate, 'selection_stratum': stratum})
                used_groups.add(candidate['group'])
                added += 1
        # A short stratum can borrow from remaining groups, never beyond quota.
        remaining = per_kind - sum(row['kind'] == kind for row in selected)
        for candidate in high:
            if remaining <= 0:
                break
            if candidate['group'] in used_groups:
                continue
            selected.append({**candidate, 'selection_stratum': 'remaining_unique_group'})
            used_groups.add(candidate['group'])
            remaining -= 1
    kind_rank = {kind: index for index, kind in enumerate(KINDS)}
    selected.sort(key=lambda r: (kind_rank[r['kind']], r['selection_stratum'], -r['error_confidence'], r['segmented_path']))
    for index, row in enumerate(selected, 1):
        row['review_id'] = f'R{index:03}'
    summary = {
        'eligible_error_counts': {kind: len(rows) for kind, rows in candidates.items()},
        'eligible_unique_groups': {kind: len({r['group'] for r in rows}) for kind, rows in candidates.items()},
        'selected_counts': dict(Counter(row['kind'] for row in selected)),
        'selected_strata': dict(Counter(row['kind'] + ':' + row['selection_stratum'] for row in selected)),
        'selected_unique_groups': len(used_groups),
        'skipped_rows': dict(skipped),
        'per_kind_target': per_kind,
    }
    return selected, summary


def project_file(root, relative):
    parts = PurePosixPath(relative).parts
    if not parts or PurePosixPath(relative).is_absolute() or '..' in parts or '\\' in relative:
        raise ValueError('Expected a safe project-relative path')
    root = root.resolve()
    result = (root / Path(*parts)).resolve()
    if not result.is_relative_to(root):
        raise ValueError('Path leaves project directory')
    return result


def original_counterpart(root, segmented_path):
    """Only remove _seg from this exact task directory; do not guess aliases."""
    parts = list(PurePosixPath(segmented_path).parts)
    if len(parts) != 4 or parts[0] != 'data' or not parts[1].startswith('tongue_') or not parts[1].endswith('_seg'):
        return ''
    parts[1] = parts[1][:-4]
    relative = PurePosixPath(*parts).as_posix()
    return relative if project_file(root, relative).is_file() else ''


def image_panel(root, output, relative, title):
    if not relative:
        return '<figure><figcaption>' + title + '</figcaption><p class="missing">未找到同任务、同类别目录下的同名原图。未推断其他文件名或来源。</p></figure>'
    file = project_file(root, relative)
    url = quote(Path(os.path.relpath(file, output)).as_posix(), safe='/')
    escaped_path = html.escape(relative)
    return (f'<figure><figcaption>{title}</figcaption><a href="{url}" target="_blank" rel="noopener">'
            f'<img loading="lazy" src="{url}" alt="{escaped_path}"></a><small>{escaped_path}</small></figure>')


def write_html(root, output, rows, summary):
    cards = []
    for row in rows:
        kind = '相对现有标签：误报（正常被预测为齿痕）' if row['kind'] == FALSE_POSITIVE else '相对现有标签：漏报（齿痕被预测为正常）'
        stratum = {'high_error_confidence': '高错分置信', 'near_existing_threshold': '接近原有阈值',
                   'remaining_unique_group': '补充独立源图组'}[row['selection_stratum']]
        cards.append(
            f'<article id="{row["review_id"]}"><h2>{row["review_id"]} · {kind}</h2>'
            f'<p>{stratum} · 齿痕概率 {row["indent_probability"]:.4f} · 错分置信 {row["error_confidence"]:.4f}'
            f' · 距阈值 {row["threshold_distance"]:.4f} · 状态：<strong>pending</strong></p>'
            '<div class="pair">' + image_panel(root, output, row['original_path'], '同名原图（来源链未独立核实）')
            + image_panel(root, output, row['segmented_path'], '训练/验证使用的分割图')
            + '</div><p class="guide">仅记录可见工程现象：是否缺舌缘、背景占比、色彩差异、模糊或方向问题。'
            '判断标签对错须另行专业复核；不要依据模型概率改标签。</p></article>')
    output.joinpath('index.html').write_text('''<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>齿痕代表性复核子集 · 第18轮基线</title>
<style>body{font:16px/1.6 system-ui,sans-serif;color:#17252a;background:#f4f6f8;margin:24px auto;padding:0 20px;max-width:1400px}
article,.notice{padding:20px;background:white;border-radius:12px;margin:22px 0}.notice{border-left:5px solid #c47f00}
.pair{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:20px}figure{margin:0;min-width:0}
figcaption{font-weight:600;margin:0 0 10px}img{width:100%;height:360px;object-fit:contain;background:#eceff1}
small{display:block;overflow-wrap:anywhere;color:#465660}.missing{padding:30px;background:#fff4d8}.guide{color:#465660}
a{color:#086a89}h1{font-size:28px}h2{font-size:20px}@media(max-width:760px){.pair{grid-template-columns:1fr}img{height:300px}}</style>
</head><body><h1>齿痕代表性复核子集 · 第18轮基线</h1>
<div class="notice"><strong>仅现有验证集错分复核，不是测试集或临床确认。</strong>
<p>输入为第18轮最佳分类权重、原有阈值0.37、TTA生成的现有错分列表。误报和漏报均相对现有标签。
不重新推理、不训练、不改图、不改标签；所有判断维持pending。
图片按同任务、同类别、同文件名配对，文件名匹配不证明历史分割来源正确。
此处有意同时选择高错分置信和阈值附近样本，不能用子集比例估计模型性能。</p></div>
<p><a href="review_subset.csv">下载待复核表</a> · <a href="review_subset.json">查看来源与抽样记录</a></p>'''
        + f'<p>已选 {len(rows)} 例 / {summary["selected_unique_groups"]} 个独立源图组。'
        + f'找到同名原图 {summary["original_pairs_found"]} 例，缺失 {summary["original_pairs_missing"]} 例。</p>'
        + ''.join(cards) + '</body></html>', encoding='utf-8')


def build(root, review_csv, manifest_path, output, per_kind=20):
    root, output = Path(root).resolve(), Path(output).resolve()
    review_csv, manifest_path = Path(review_csv), Path(manifest_path)
    metadata_path = review_csv.with_name('validation_diagnostic.json')
    metadata = json.loads(metadata_path.read_text(encoding='utf-8'))
    raw_manifest = manifest_path.read_bytes()
    manifest = json.loads(raw_manifest)
    digest = hashlib.sha256(raw_manifest).hexdigest()
    if (metadata.get('checkpoint_epoch') != 18 or metadata.get('partition') != 'val'
            or metadata.get('test_predictions_used') is not False
            or metadata.get('manifest_sha256') != digest):
        raise ValueError('Review metadata must identify the matched epoch18 validation-only snapshot')
    with review_csv.open(encoding='utf-8-sig', newline='') as stream:
        source_rows = list(csv.DictReader(stream))
    selected, summary = select_cases(source_rows, manifest, per_kind)
    for row in selected:
        if not project_file(root, row['segmented_path']).is_file():
            raise FileNotFoundError(row['segmented_path'])
        row['original_path'] = original_counterpart(root, row['segmented_path'])
        row['original_found'] = bool(row['original_path'])
    summary['original_pairs_found'] = sum(row['original_found'] for row in selected)
    summary['original_pairs_missing'] = len(selected) - summary['original_pairs_found']
    output.mkdir(parents=True, exist_ok=False)
    payload = {
        'schema': 'representative-review-v1',
        'checkpoint_epoch': 18,
        'weight_snapshot_sha256': metadata['weight_snapshot_sha256'],
        'manifest_sha256': digest,
        'review_csv_sha256': hashlib.sha256(review_csv.read_bytes()).hexdigest(),
        'source_review_csv': str(review_csv.resolve()),
        'source_manifest': str(manifest_path.resolve()),
        'partition': 'val',
        'original_threshold': THRESHOLD,
        'inference_performed': False,
        'test_predictions_used': False,
        'labels_corrected': 0,
        'sampling': 'source_group_deduplication; rare_error_kind_first; half_high_error_confidence_half_threshold_boundary',
        'limitations': ['Errors are relative to existing unreviewed labels, not clinical confirmation.',
                        'Matched original image names are not independently verified preprocessing lineage.',
                        'Deliberately selected cases cannot estimate dataset error rates.'],
        'summary': summary,
        'cases': selected,
    }
    output.joinpath('review_subset.json').write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
    columns = ['review_id', 'source_case_id', 'partition', 'group', 'kind', 'selection_stratum',
               'existing_label', 'predicted_label', 'indent_probability', 'error_confidence', 'threshold_distance',
               'segmented_path', 'original_path', 'original_found', 'decision', 'corrected_label', 'reviewer', 'notes']
    with output.joinpath('review_subset.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(selected)
    write_html(root, output, selected, summary)
    print(json.dumps({'output': str(output), **summary}, ensure_ascii=False, indent=2), flush=True)
    return payload


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--review-csv', default='outputs/data_review_baseline18_20261029/indent_review.csv')
    parser.add_argument('--manifest', default='outputs/training_data_v3/classification.json')
    parser.add_argument('--output', default='outputs/inference_alignment_20261030/review_subset')
    parser.add_argument('--per-kind', type=int, default=20)
    args = parser.parse_args()
    build(ROOT, ROOT / args.review_csv, ROOT / args.manifest, ROOT / args.output, args.per_kind)
