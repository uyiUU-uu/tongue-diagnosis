"""Describe objective annotation differences; never adjudicate semantic labels."""
import argparse
from collections import Counter
import csv
import html
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.build_data_review import write_csv, page
from scripts.prepare_training_data import inspect_image
from src.utils.training_manifest import source_key


def boxes_for(image):
    path=ROOT/image.replace('/images/','/labels/')
    return sorted(tuple(map(float,line.split())) for line in path.with_suffix('.txt').read_text().splitlines() if line.strip())


def classify_boxes(annotations):
    if not annotations or all(rows==annotations[0] for rows in annotations):
        return 'format_or_order_only',3
    if any(not rows for rows in annotations):
        return 'empty_vs_nonempty',1
    if len({tuple(sorted({int(b[0]) for b in rows})) for rows in annotations})>1:
        return 'different_class_sets',1
    if len({len(rows) for rows in annotations})>1:
        return 'different_box_counts',1
    rounded=[tuple(tuple(round(value,6) for value in box) for box in rows) for rows in annotations]
    if len(set(rounded))==1:
        return 'coordinates_differ_below_1e-6',3
    return 'different_box_coordinates',2


def triage(output):
    output=Path(output).resolve()
    audit=json.loads((ROOT/'outputs/training_data_v3/audit.json').read_text(encoding='utf-8'))
    rows=[]
    for i,conflict in enumerate(audit['conflicts'],1):
        paths=conflict['paths']
        if conflict['reason']=='same classification filename has different images':
            category,priority='same_filename_different_pixels',1
        elif conflict['reason']=='identical image has contradictory class labels':
            category,priority='contradictory_class_labels',1
        elif all('/tongue_detect/images/' in p for p in paths):
            category,priority=classify_boxes([boxes_for(p) for p in paths])
        else:
            category,priority='different_segmentation_masks',2
        rows.append({'case_id':f'C{i:04}','priority':priority,'objective_difference':category,
                     'review_link':f'conflicts_{(i-1)//30+1:03}.html#C{i:04}',
                     'paths_json':json.dumps(paths,ensure_ascii=False),'decision':'pending',
                     'corrected_label':'','reviewer':'','notes':''})
    rows.sort(key=lambda r:(r['priority'],r['objective_difference'],r['case_id']))
    write_csv(output/'conflict_triage.csv',rows,['case_id','priority','objective_difference','review_link',
              'paths_json','decision','corrected_label','reviewer','notes'])
    summary={'conflict_records':len(rows),'by_difference':dict(Counter(r['objective_difference'] for r in rows)),
             'by_priority':dict(Counter(str(r['priority']) for r in rows)),
             'automatic_relabels':0,'training_groups_released':0}
    (output/'conflict_triage_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    body='<p>按客观差异排序，所有条目仍为 pending。优先级1先看类别、空标注或数量冲突；2看几何边界；3看格式或微小数值差异。优先级不代表正确答案。没有复核人员时不自动放回训练集。</p><p><a href="index.html">返回目录</a> · <a href="conflict_triage.csv">导出复核表</a></p>'
    for row in rows:
        body+=f'<p>P{row["priority"]} · <a href="{row["review_link"]}">{row["case_id"]}</a> · {html.escape(row["objective_difference"])}</p>'
    (output/'conflict_triage.html').write_text(page('标注冲突复核顺序',body),encoding='utf-8')
    used_pixels=set();used_bytes=set();used_sources=set()
    for model in ('classification','segmentation','detection'):
        manifest=json.loads((ROOT/f'outputs/training_data_v3/{model}.json').read_text())
        for records in manifest['partitions'].values():
            for r in records:
                used_pixels.add(r['pixel_sha256']);used_bytes.add(r['sha256'])
                if source_key(r['path']):used_sources.add(source_key(r['path']))
    inventory=[]
    for path in sorted((ROOT/'data/test').glob('*')):
        if path.suffix.lower() not in {'.jpg','.jpeg','.png'}:continue
        info=inspect_image(path)
        content_overlap=info['sha256'] in used_bytes or info['pixel_sha256'] in used_pixels
        source_overlap=any(path.stem==s or path.stem.endswith('_'+s) for s in used_sources)
        inventory.append({'path':path.relative_to(ROOT).as_posix(),'existing_content_overlap':content_overlap,
            'filename_source_overlap':source_overlap,'subject_identity_verified':False,
            'four_task_labels_verified':False,'eligible_for_independent_test':False,
            'decision':'do_not_add_until_provenance_and_labels_verified'})
    write_csv(output/'local_candidate_inventory.csv',inventory,
        ['path','existing_content_overlap','filename_source_overlap','subject_identity_verified',
         'four_task_labels_verified','eligible_for_independent_test','decision'])
    summary['local_candidates_checked']=len(inventory)
    summary['verified_new_independent_images']=0
    (output/'conflict_triage_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    index=(output/'index.html').read_text(encoding='utf-8')
    index=index.replace('<nav>','<nav><a href="conflict_triage.html">按差异排序复核</a><a href="local_candidate_inventory.csv">本地原图候选核查</a>')
    (output/'index.html').write_text(index,encoding='utf-8')
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',required=True)
    args=parser.parse_args();triage(ROOT/args.output)
