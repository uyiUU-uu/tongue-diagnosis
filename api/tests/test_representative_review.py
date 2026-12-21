"""Representative packet sampling is deterministic and validation-only."""
import json
from pathlib import Path

import pytest

from scripts.build_representative_review import (
    FALSE_NEGATIVE, FALSE_POSITIVE, original_counterpart, select_cases,
)


def corpus(per_kind=30):
    validation, reviews = [], []
    for kind, label in [(FALSE_POSITIVE, 1), (FALSE_NEGATIVE, 0)]:
        prefix = 'fp' if label else 'fn'
        for index in range(per_kind):
            path = f'data/tongue_indent_seg/{"normal" if label else "indentation"}/{prefix}{index}.jpg'
            probability = .38 + index * .019 if label else .36 - index * .009
            group = f'{prefix}-group-{index}'
            validation.append({'path': path, 'group': group, 'labels': {'indent': label}})
            reviews.append({'case_id': f'{prefix}{index}', 'path': path, 'existing_label': str(label),
                            'predicted_label': str(1 - label), 'indent_probability': str(probability), 'kind': kind})
    return {'schema': 'tongue-training-v2', 'model': 'classification',
            'partitions': {'train': [], 'val': validation, 'test': []}}, reviews


def test_selects_balanced_strata_without_loading_or_selecting_test_rows():
    manifest, rows = corpus()
    test = {'path': 'data/tongue_indent_seg/normal/test.jpg', 'group': 'test-group', 'labels': {'indent': 1}}
    manifest['partitions']['test'].append(test)
    rows.append({'path': test['path']})  # No predictions or labels supplied/consumed for the test row.
    selected, summary = select_cases(rows, manifest)
    assert len(selected) == 40
    assert summary['selected_counts'] == {FALSE_POSITIVE: 20, FALSE_NEGATIVE: 20}
    assert summary['skipped_rows'] == {'not_in_validation': 1}
    assert set(summary['selected_strata'].values()) == {10}
    assert len({row['group'] for row in selected}) == 40
    assert all(row['partition'] == 'val' and row['decision'] == 'pending' for row in selected)
    assert test['path'] not in {row['segmented_path'] for row in selected}
    # Both extremes are retained, including the cases nearest the old threshold.
    fp = [row for row in selected if row['kind'] == FALSE_POSITIVE]
    assert min(row['indent_probability'] for row in fp) == .38
    assert max(row['indent_probability'] for row in fp) == .38 + 29 * .019


def test_input_order_does_not_change_selection_and_fn_confidence_is_complement():
    manifest, rows = corpus()
    first, _ = select_cases(rows, manifest)
    second, _ = select_cases(list(reversed(rows)), manifest)
    assert first == second
    for row in first:
        if row['kind'] == FALSE_NEGATIVE:
            assert row['error_confidence'] == pytest.approx(1 - row['indent_probability'])


def test_source_groups_are_deduplicated_across_files_and_error_kinds():
    manifest, rows = corpus(8)
    manifest['partitions']['val'][0]['group'] = 'shared'
    manifest['partitions']['val'][8]['group'] = 'shared'
    duplicate = dict(manifest['partitions']['val'][1], path='data/tongue_indent_seg/normal/alias.jpg')
    manifest['partitions']['val'].append(duplicate)
    rows.append(dict(rows[1], case_id='alias', path=duplicate['path']))
    selected, _ = select_cases(rows, manifest, per_kind=8)
    assert len({row['group'] for row in selected}) == len(selected) == 15
    assert sum(row['group'] == 'shared' for row in selected) == 1


def test_malformed_cross_partition_group_fails_closed():
    manifest, rows = corpus()
    manifest['partitions']['test'].append({'path': 'test.jpg', 'group': manifest['partitions']['val'][0]['group']})
    with pytest.raises(ValueError, match='also appears'):
        select_cases(rows, manifest)


def test_original_match_requires_exact_task_class_and_filename(tmp_path):
    exact = tmp_path / 'data/tongue_indent/normal/same.jpg'
    exact.parent.mkdir(parents=True)
    exact.write_bytes(b'original')
    other = tmp_path / 'data/tongue_color/red/missing.jpg'
    other.parent.mkdir(parents=True)
    other.write_bytes(b'other task original')
    assert original_counterpart(tmp_path, 'data/tongue_indent_seg/normal/same.jpg') == 'data/tongue_indent/normal/same.jpg'
    assert original_counterpart(tmp_path, 'data/tongue_indent_seg/normal/missing.jpg') == ''


def test_existing_label_mismatch_and_oversized_packet_are_rejected():
    manifest, rows = corpus()
    manifest['partitions']['val'][0]['labels']['indent'] = 0
    with pytest.raises(ValueError, match='label differs'):
        select_cases(rows, manifest)
    with pytest.raises(ValueError, match='between 1 and 20'):
        select_cases(rows, manifest, per_kind=21)
