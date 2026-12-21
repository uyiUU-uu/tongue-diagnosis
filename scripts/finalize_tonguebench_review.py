"""Publish research-only triage decisions; preserve original assets and labels."""
from pathlib import Path
import json, sqlite3, html
from collections import Counter
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/tonguebench_quality_20261030'

def main():
    summary=json.loads((OUT/'summary.json').read_text(encoding='utf-8'))
    scan=json.loads((OUT/'scan.json').read_text(encoding='utf-8'))['rows']
    groups=json.loads((OUT/'groups.json').read_text(encoding='utf-8'))
    diffs=json.loads((OUT/'group_label_differences.json').read_text(encoding='utf-8'))
    candidates=json.loads((OUT/'review_candidates.json').read_text(encoding='utf-8'))
    by_name={r['name']:r for r in scan}
    conflict_groups={r['group'] for r in diffs}
    member_groups={n:g for g,names in groups.items() for n in names}
    assert len(member_groups)==2694 and sum(map(len,groups.values()))==2694
    conn=sqlite3.connect(ROOT/'local_data/research_datasets.sqlite')
    decisions=[]
    for row in scan:
        group=member_groups[row['name']]
        previous=conn.execute("SELECT status FROM samples WHERE source_id='tonguebench' AND archive_member=?",(row['member'],)).fetchone()[0]
        reasons=['semantic_scope_pending','patient_identity_unverified','cross_dataset_near_duplicates_not_exhaustively_checked']
        status='quarantine'
        if previous=='excluded_duplicate':status=previous;reasons.append('exact_duplicate_copy')
        if group in conflict_groups:
            reasons.append('candidate_similarity_group_has_different_labels')
            if status=='quarantine':status='quarantine_label_difference'
        if row['existing_pixel_matches']:
            reasons.append('exact_pixels_match_frozen_dataset')
            status='excluded_existing_overlap'
        if row['quality_flags']:reasons.extend(row['quality_flags'])
        conn.execute("UPDATE samples SET status=?,reason=? WHERE source_id='tonguebench' AND archive_member=?",(status,';'.join(reasons),row['member']))
        decisions.append({'name':row['name'],'group':group,'status':status,'reasons':reasons,'training_eligible':False})
    conn.execute("CREATE VIEW IF NOT EXISTS training_eligible_samples AS SELECT * FROM samples WHERE status='accepted'")
    conn.commit()
    assert conn.execute("SELECT COUNT(*) FROM training_eligible_samples WHERE source_id='tonguebench'").fetchone()[0]==0
    assert conn.execute('PRAGMA integrity_check').fetchone()[0]=='ok'
    assert conn.execute("SELECT COUNT(*) FROM review_candidates WHERE source_id='tonguebench'").fetchone()[0]==len(candidates)
    conn.close()
    (OUT/'isolation_decisions.json').write_text(json.dumps(decisions,ensure_ascii=False,indent=2),encoding='utf-8')
    page=['<meta charset="utf-8"><h1>相似组与标签差异待审</h1><p>相似不是同人或同图的医学确认，标签保持不变；本页仅展示前30项。</p>']
    for diff in diffs[:30]:
        page.append('<h2>'+html.escape(diff['group']+' '+diff['task'])+'</h2>')
        for name in diff['members'][:8]:
            column='齿痕舌' if diff['task']=='indent' else '裂纹舌'
            page.append('<figure style="display:inline-block"><img width="200" src="thumbnails/'+html.escape(name)+'"><figcaption>'+html.escape(name)+' 来源标签='+str(by_name[name]['source'][column])+'</figcaption></figure>')
    (OUT/'group_review.html').write_text(''.join(page),encoding='utf-8')
    report=f'''# TongueBench 前三步处理结果

已完成图像近重复候选分组、标签定义核对，以及固定基线的外部照片模型分歧筛选。所有原图与来源标签保留，训练准入仍为0。

## 去重与分组

- 扫描图片：{summary['images']}；保守图像相似组：{summary['groups']}。
- 相似边：{summary['similarity_edges']}，详见similarity_edges.json；包含确切像素相同与待确认近重复两种证据。
- 与冻结清单已有图片的确切像素重合：{summary['existing_pixel_match_images']}张。只读取既有清单摘要，没有测试集预测。
- 有标签差异的“组×任务”：{summary['group_label_differences']}，这些是待审差异，不直接认定为标注错误。
- 图像筛查提示：{json.dumps(summary['quality_screen_flags'],ensure_ascii=False)}。低细节/低对比仅为复核信号，不自动删除或改医学标签。
- 研究库隔离状态：{json.dumps(dict(Counter(r['status'] for r in decisions)),ensure_ascii=False)}。

已补齐与现有清单一致的EXIF方向+RGB+尺寸像素摘要。近重复使用全图、镜像、中心90%视图的64位差分哈希，两视图距离≤4时保守归组；不能穷尽任意裁剪或大幅变形，也不能确认受试者身份。来源缺少已验证患者映射，不能宣称分组后患者级独立。尚未完整扫描所有本地图像的变换近重复，因此没有开放训练。

## 标签定义

编码映射核对通过；概念对应为齿痕/裂纹。细微程度及中线纹理等边界规范在项目中缺少正式人工标准，语义一致性保留待审。细节见label_definition_review.md。来源定义提示不等同完整人工标注手册。

## 模型筛选

固定第18轮基线，权重SHA256：{summary['weights_sha256']}。外部图像整图缩放，水平翻转概率TTA；齿痕阈值0.37，裂纹0.58，未调参。没有重新运行分割和完整API，输入包含口唇与背景，存在与训练分割图的域差异。因此结果只用于分歧排序，不能当作临床错误率。

分歧数量（按照片计，含重复及相似照片，不代表独立患者）：{json.dumps(summary['disagreements'],ensure_ascii=False)}。

重点选取{summary['selected_review_images']}张：齿痕来源阴性但模型阳性、裂纹来源阳性但模型阴性，各最多24个不同相似组。按离阈值距离排序，并保留全部分歧记录；所有状态pending_review。优先级来自模型排序，不证明来源或模型谁正确。

打开index.html查看重点照片，group_review.html查看相似组标签差异。完整记录分别为review_candidates.json、groups.json、isolation_decisions.json。研究数据库保存分组、原标签和待审记录；无删除原图、无自动改标、无启动训练、无修改部署权重或冻结划分。
'''
    (OUT/'REPORT.md').write_text(report,encoding='utf-8')
    print(json.dumps({'summary':summary,'isolation_states':dict(Counter(r['status'] for r in decisions))},ensure_ascii=True))

if __name__=='__main__':main()
