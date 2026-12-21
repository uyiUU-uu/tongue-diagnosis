"""Build a local review pack. Never infer corrected labels or inspect test predictions."""
import argparse
from collections import Counter
import csv
import hashlib
import html
import json
import os
from pathlib import Path
import shutil
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def write_csv(path,rows,columns):
    with path.open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=columns)
        writer.writeheader()
        writer.writerows({key:row.get(key,'') for key in columns} for row in rows)


def page(title,body):
    return ('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>'+title+
        '</title><style>body{font:16px system-ui;background:#f4f6f8;color:#17252a;margin:30px;max-width:1450px}'
        'article{background:white;padding:18px;margin:20px 0;border-radius:10px}.images{display:flex;flex-wrap:wrap;gap:16px}'
        'figure{margin:0;width:280px;overflow-wrap:anywhere}img{width:280px;max-height:280px;object-fit:contain;background:#eee}'
        '.photo{position:relative}.photo img{display:block;width:100%;max-height:none}.photo svg{position:absolute;inset:0;width:100%;height:100%}'
        'a{color:#075e83}small{color:#555}nav a{margin-right:16px}</style><h1>'+title+'</h1>'+body+'</html>')


def visual(output,relative):
    path=ROOT/relative
    url=Path(os.path.relpath(path,output)).as_posix()
    image='<div class="photo"><img loading="lazy" src="'+html.escape(url,quote=True)+'">'
    if '/tongue_detect/images/' in relative:
        label=ROOT/relative.replace('/images/','/labels/')
        label=label.with_suffix('.txt')
        colors=['#ff5252','#00e5ff','#ffeb3b','#69f0ae']
        boxes=[]
        if label.exists():
            for line in label.read_text().splitlines():
                values=line.split()
                if len(values)!=5:continue
                c=int(values[0]);x,y,w,h=map(float,values[1:])
                boxes.append(f'<rect x="{x-w/2}" y="{y-h/2}" width="{w}" height="{h}" fill="none" stroke="{colors[c]}" stroke-width=".006"/><text x="{x-w/2}" y="{y-h/2+.025}" fill="{colors[c]}" font-size=".035">{c}</text>')
        image+='<svg viewBox="0 0 1 1" preserveAspectRatio="none">'+''.join(boxes)+'</svg>'
    image+='</div><figcaption><small>'+html.escape(relative)+'</small></figcaption>'
    if relative.startswith('data/segmentation/images/'):
        mask=relative.replace('/images/','/masks/')
        image+='<p>对应掩码</p><img loading="lazy" src="'+html.escape(Path(os.path.relpath(ROOT/mask,output)).as_posix(),quote=True)+'">'
    return '<figure>'+image+'</figure>'


def build(output,weights=None,device='cpu'):
    output=Path(output).resolve()
    output.mkdir(parents=True,exist_ok=False)
    audit=json.loads((ROOT/'outputs/training_data_v3/audit.json').read_text(encoding='utf-8'))
    conflicts=audit['conflicts']
    conflict_rows=[]
    reason_names={
        'same classification filename has different images':'同名异图',
        'identical image has contradictory class labels':'相同图片分类标签冲突',
        'identical image has contradictory boxes/masks':'相同图片框或掩码冲突'}
    for index,conflict in enumerate(conflicts,1):
        conflict_rows.append({'case_id':f'C{index:04}','reason':conflict['reason'],
            'paths_json':json.dumps(conflict['paths'],ensure_ascii=False),
            'decision':'pending','corrected_label':'','reviewer':'','notes':''})
    write_csv(output/'conflicts.csv',conflict_rows,
              ['case_id','reason','paths_json','decision','corrected_label','reviewer','notes'])
    links=[]
    # Small pages keep thousands of originals from loading at once.
    for start in range(0,len(conflicts),30):
        filename=f'conflicts_{start//30+1:03}.html'
        body='<p><a href="index.html">返回目录</a> · 仅供复核；pending 不等于标签已修正。框颜色按类别：0裂纹、1齿痕、2瘀点、3异常苔色。</p>'
        for i,conflict in enumerate(conflicts[start:start+30],start+1):
            body+=f'<article id="C{i:04}"><h2>C{i:04} '+reason_names[conflict['reason']]+'</h2><div class="images">'
            body+=''.join(visual(output,p) for p in conflict['paths'])+'</div></article>'
        (output/filename).write_text(page('标注冲突对照',body),encoding='utf-8')
        links.append(f'<li><a href="{filename}">C{start+1:04}–C{min(start+30,len(conflicts)):04}</a></li>')
    manifest=json.loads((ROOT/'outputs/training_data_v3/classification.json').read_text())
    support=[]
    for split,rows in manifest['partitions'].items():
        for task,classes in manifest['class_names'].items():
            for label,name in classes.items():
                subset=[r for r in rows if r['labels'].get(task)==int(label)]
                originals=[r for r in subset if '__aug' not in Path(r['path']).stem and not Path(r['path']).stem.startswith('aug_')]
                support.append({'split':split,'task':task,'class':name,'total_images':len(subset),
                                'original_images':len(originals),'original_source_groups':len({r['group'] for r in originals})})
    write_csv(output/'class_support.csv',support,
              ['split','task','class','total_images','original_images','original_source_groups'])
    body='<p>原始文件未改动。所有冲突样本继续排除；需要知识复核后才可形成新标签版本。没有复核人员时保留 pending。</p>'
    body+='<nav><a href="conflicts.csv">冲突复核表</a><a href="class_support.csv">独立原图数量</a><a href="acquisition_plan.md">补采计划</a></nav>'
    body+='<p>冲突记录数：'+str(len(conflicts))+'。以下页面可对照原图、框和掩码。</p><ul>'+''.join(links)+'</ul>'
    (output/'index.html').write_text(page('数据质量复核包',body),encoding='utf-8')
    (output/'acquisition_plan.md').write_text('''# 待办与补采要求

当前没有专业复核人员或新增原图。此复核包不自动猜标签；冲突源图组继续排除。

1. 优先复核同图异分类标签、分类同名异图，以及齿痕的正常样本误报。
2. 框和掩码差异可能源于缺标、边界或转换差异，不自动合并框、不选多数标签。
3. 补采优先级：white舌色、无苔、容易误判为齿痕的正常样本。图像增强不能增加独立原图数量。
4. 新采集需具备使用授权，记录匿名受试者ID、采集批次、设备、光照、原图ID、标注人、复核人；
   同一受试者全部图片只进入一个集合。不要把姓名等直接身份信息写入本复核包。
5. 每个少数类别先争取验证、测试各至少50位独立受试者（规划起点，不是效果充分性保证）；
   训练数据还需覆盖设备、光照及程度差异，规模根据学习曲线与标注一致性再确定。
6. 所有补采与人工纠正写入新数据版本；本轮冻结测试集不用于误差筛选和调参。

conflicts.csv 的 decision 默认 pending；可人工填 keep / exclude / relabel，
但脚本不会自动应用该表。relabel 必须同时写 corrected_label、reviewer 和 notes。
尚未复核完成、尚未补齐原图，不恢复后续三种子、分割、检测长训练队列。
''',encoding='utf-8')
    print('Review materials:',output,flush=True)
    if weights:
        analyse_validation(output,weights,device)


def analyse_validation(output,weights,device='cpu'):
    import numpy as np
    import torch
    from torch.utils.data import DataLoader,Subset
    from src.multitask.dataset import MultiTaskTongueDataset
    from src.multitask.model import create_multitask_model
    from src.multitask.threshold_opt import collect_predictions,evaluate_threshold_binary
    from src.utils.training_manifest import check_checkpoint_manifest, load_training_checkpoint
    # Snapshot allows training to atomically replace its best checkpoint safely.
    snapshot=output/'baseline_snapshot.pth'
    snapshot.write_bytes(Path(weights).read_bytes())
    checkpoint=load_training_checkpoint(snapshot,map_location='cpu')
    dataset=MultiTaskTongueDataset(project_root=str(ROOT),manifest_path='outputs/training_data_v3/classification.json')
    check_checkpoint_manifest(checkpoint,dataset.manifest_sha256,img_size=224 if checkpoint.get('img_size')==224 else 300,backbone='b0')
    dataset.img_size=checkpoint['img_size'];dataset._build_transforms()
    model=create_multitask_model();model.load_state_dict(checkpoint['model_state_dict'])
    model=model.to(torch.device(device))
    torch.set_num_threads(4)
    indices=dataset.split_indices['val']
    loader=DataLoader(Subset(dataset,indices),batch_size=16,num_workers=0,collate_fn=dataset.collate_fn)
    print('Analysing validation only on '+device+'; test predictions remain unused',flush=True)
    probs,labels=collect_predictions(model,loader,torch.device(device),dataset.task_names,use_tta=True)
    cases=[]
    for j,index in enumerate(indices):
        truth=int(labels['indent'][j])
        if truth<0:continue
        probability=float(probs['indent'][j,0])
        predicted=0 if probability>.37 else 1
        if predicted!=truth:
            cases.append({'case_id':f'I{len(cases)+1:04}','path':dataset.file_list[index],
                'existing_label':truth,'predicted_label':predicted,'indent_probability':probability,
                'kind':'false_positive_relative_to_existing_label' if truth==1 else 'false_negative_relative_to_existing_label',
                'decision':'pending','corrected_label':'','reviewer':'','notes':''})
    cases.sort(key=lambda r:-r['indent_probability'])
    write_csv(output/'indent_review.csv',cases,['case_id','path','existing_label','predicted_label',
        'indent_probability','kind','decision','corrected_label','reviewer','notes'])
    summary={'partition':'val','test_predictions_used':False,'weight_snapshot_sha256':hashlib.sha256(snapshot.read_bytes()).hexdigest(),
        'checkpoint_epoch':checkpoint['epoch']+1,'manifest_sha256':dataset.manifest_sha256,
        'scope':'classification component on existing segmented images; errors are relative to existing labels, not clinically confirmed',
        'indent_metrics':{str(t):evaluate_threshold_binary(probs['indent'],labels['indent'],threshold=t) for t in (.37,.5)},
        'case_counts':dict(Counter(r['kind'] for r in cases))}
    (output/'validation_diagnostic.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    body='<p><a href="index.html">返回目录</a> · 仅验证集；阈值0.37。错分依据现有标签，不代表已确认标注错误或临床诊断错误。现有标签0=齿痕，1=正常。</p>'
    for row in cases:
        body+='<article><h2>'+row['case_id']+' · '+('正常被预测齿痕' if row['existing_label']==1 else '齿痕被预测正常')+'</h2>'
        body+=f'<p>齿痕概率 {row["indent_probability"]:.3f}；复核状态 pending</p>'+visual(output,row['path'])+'</article>'
    (output/'indent_errors.html').write_text(page('齿痕验证集错分复核',body),encoding='utf-8')
    index=(output/'index.html').read_text(encoding='utf-8')
    index=index.replace('<nav>','<nav><a href="indent_errors.html">齿痕错分图片</a><a href="indent_review.csv">齿痕复核表</a>')
    (output/'index.html').write_text(index,encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',required=True)
    parser.add_argument('--weights')
    parser.add_argument('--device',default='cpu')
    args=parser.parse_args()
    build(ROOT/args.output,args.weights,args.device)
