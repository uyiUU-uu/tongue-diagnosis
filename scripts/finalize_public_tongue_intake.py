"""Attach source annotations to quarantine; no training admission."""
import json
import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/public_dataset_intake_20261030'

def main():
    summary = json.loads((OUT/'intake_summary.json').read_text(encoding='utf-8'))
    labels = json.loads((OUT/'source_annotations.json').read_text(encoding='utf-8'))
    metadata = json.loads((OUT/'metadata_rows.json').read_text(encoding='utf-8'))
    conn = sqlite3.connect(ROOT/'local_data/research_datasets.sqlite')
    conn.execute('''CREATE TABLE IF NOT EXISTS annotations(
      source_id TEXT, archive_member TEXT, task TEXT, source_label INTEGER,
      mapped_candidate_label INTEGER, provenance TEXT, status TEXT,
      PRIMARY KEY(source_id,archive_member,task))''')
    assets = {Path(r[0]).name:(r[0],r[1],r[2],r[3]) for r in conn.execute("SELECT archive_member,sha256,width,height FROM samples WHERE source_id='tonguebench'")}
    mismatches = []
    for record in metadata:
        actual = assets.get(record['file_name'])
        if not actual or (actual[1],actual[2],actual[3]) != (record['sha256'],int(record['width_px']),int(record['height_px'])):
            mismatches.append(record['file_name'])
    counts = {}
    for task,column in [('indent','齿痕舌'),('crack','裂纹舌')]:
        counts[task] = {'source_positive':0,'source_negative':0}
        for row in labels:
            name = row['image_name']
            if name not in assets:
                continue
            value = row['source_labels'][column]
            counts[task]['source_positive' if value else 'source_negative'] += 1
            conn.execute('INSERT OR REPLACE INTO annotations VALUES(?,?,?,?,?,?,?)', ('tonguebench',assets[name][0],task,value,1-value,'author_reported_consensus;released_workbook','pending_semantic_and_independence_review'))
    conn.commit()
    duplicate_rows = conn.execute("SELECT archive_member FROM samples WHERE source_id='tonguebench' AND duplicate_of != '[]'").fetchall()
    for (member,) in duplicate_rows:
        conn.execute("UPDATE samples SET status='excluded_duplicate' WHERE source_id='tonguebench' AND archive_member=?", (member,))
        conn.execute("UPDATE annotations SET status='excluded_duplicate' WHERE source_id='tonguebench' AND archive_member=?", (member,))
    conn.commit()
    assert conn.execute('PRAGMA integrity_check').fetchone()[0] == 'ok'
    summary.update({'target_labels':counts,'metadata_mismatches':mismatches,'excluded_duplicate_rows':len(duplicate_rows),'stored_target_annotations':conn.execute('SELECT COUNT(*) FROM annotations').fetchone()[0]})
    conn.close()
    (OUT/'intake_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    report = f'''# 公开数据第一批入库核验结果

已下载并核验[公开TongueBench数据包](https://zenodo.org/records/20701289)，存入独立研究候选库，没有加入业务用户记录或训练清单。

| 检查 | 结果 |
|---|---:|
| 压缩包MD5 | 与发布登记一致 |
| 可解码图片 | {summary['readable_images']} |
| 解码错误 | {len(summary['image_errors'])} |
| 发布元信息的文件哈希/尺寸不匹配 | {len(mismatches)} |
| 齿痕来源阳性 / 阴性 | {counts['indent']['source_positive']} / {counts['indent']['source_negative']} |
| 裂纹来源阳性 / 阴性 | {counts['crack']['source_positive']} / {counts['crack']['source_negative']} |
| 保存的目标标签记录 | {summary['stored_target_annotations']} |
| 已排除完全重复副本 | {len(duplicate_rows)} |
| 当前准入训练 | 0 |

实际包内存在完整2694行标签工作簿，纠正前一阶段“完整标签是否开放待核实”的状态。GitHub的gold_standard.xlsx只有单张示例，不能替代此工作簿。

保留来源0/1标签，并保存候选映射（本项目阳性为0），未宣称已经由本项目专家复核。此数据能补分类正负样本候选；包中没有局部齿痕/裂纹框或病灶掩码，齿痕定位缺口仍存在。标签行数和二值域通过检查，不等于已证明医学标签全对。

照片以原始压缩包成员位置登记，不重复解压复制。研究库：`local_data/research_datasets.sqlite`，与业务库分开。

当前扫描的重复结果及其口径见intake_summary.json。仍需完成变换近重复、受试者来源分组和标签定义核对；不能把2694张当2694名独立患者。原始数据包、标签表和说明均保留，未启用自动改标。

其他来源：TonguExpert已保存README和字段说明，人工标签/预测标签分开登记，局部人工标注释放及许可待确认；SciDB已保存公开页面，未找到公开页面直接文件清单，文件获取与用途条件待核实；TongueDx需要申请；飞桨143147缺文件及标注溯源。均已登记来源状态，未替用户联系作者、申请账号或绕过访问限制。

后续顺序：完成近重复分组和来源定义核对，再筛选能补齿痕误报/裂纹漏报的样本；有条件后形成新版清单并做固定配置小实验。独立test、长训练和部署权重未改动。
'''
    (OUT/'REPORT.md').write_text(report,encoding='utf-8')
    print(json.dumps({'images':summary['readable_images'],'metadata_mismatches':len(mismatches),'counts':counts,'annotations':summary['stored_target_annotations'],'duplicates':len(summary['exact_duplicates'])},ensure_ascii=True))

if __name__ == '__main__':
    main()
